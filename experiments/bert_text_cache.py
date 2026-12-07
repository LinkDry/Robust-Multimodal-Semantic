"""Build or attach frozen BERT-small text vectors to the author MOSEI splits."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.mosei_pilot import FeatureUnpickler


SPLITS = ('train', 'dev', 'test')
MODEL = 'google/bert_uncased_L-4_H-512_A-8'
REVISION = '606e4d55252882ac25ba1f1d1a182075830f5a90'


def token_mean(hidden, attention, special):
    visible = (attention.bool() & ~special.bool()).unsqueeze(-1)
    count = visible.sum(dim=1)
    pooled = (hidden.float() * visible).sum(dim=1) / count.clamp_min(1)
    return torch.where(count > 0, pooled, hidden[:, 0].float())


def replace_text(splits, provenance, cache_path):
    new_splits = {}
    with np.load(cache_path, allow_pickle=False) as cache:
        if cache['sha256'].tolist() != [provenance['sha256'][split] for split in SPLITS]:
            raise ValueError('BERT cache checksum mismatch')
        cached = {split: cache[split].astype(np.float32) for split in SPLITS}
        mean = cached['train'].mean(axis=0)
        scale = cached['train'].std(axis=0).clip(min=1e-5)
        width = cached['train'].shape[1]
        for split in SPLITS:
            arrays, labels, videos = splits[split]
            values = cached[split]
            if values.shape != (len(labels), width) or not np.array_equal(cache[split+'_videos'], videos):
                raise ValueError(f'BERT cache row-order mismatch: {split}')
            if not np.isfinite(values).all():
                raise ValueError(f'Non-finite cache: {split}')
            text = torch.from_numpy(((values - mean) / scale).clip(-12, 12)).to(labels.device)
            new_splits[split] = ((text, *arrays[1:]), labels, videos)
        metadata = dict(provenance, text_features={'model': MODEL, 'revision': str(cache['revision']),
                                                   'hidden_size': width, 'normalization': 'train z-score'})
    return new_splits, metadata


@torch.inference_mode()
def build(args):
    from transformers import BertModel, BertTokenizerFast

    torch.set_num_threads(4)
    use_cuda = args.device == 'cuda'
    tokenizer = BertTokenizerFast.from_pretrained(args.model, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError('Expected fast WordPiece tokenizer')
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    model = BertModel.from_pretrained(args.model, local_files_only=True, weights_only=True,
                                      dtype=torch.float16 if use_cuda else torch.float32).to(args.device).eval()
    state = {'revision': REVISION}
    metadata = {'model': MODEL, 'revision': REVISION, 'batch': args.batch,
                'limit_wordpieces': args.max_length, 'inference_dtype': str(model.dtype),
                'parameters': sum(param.numel() for param in model.parameters()), 'splits': {}}
    hashes = []
    extraction_started = time.perf_counter()
    for split in SPLITS:
        path = args.data / f'{split}.pkl'
        with path.open('rb') as stream:
            hashes.append(hashlib.file_digest(stream, 'sha256').hexdigest())
            stream.seek(0)
            rows = FeatureUnpickler(stream).load()
        texts = [' '.join(row[0][3]) for row in rows]
        state[split+'_videos'] = np.asarray([row[2].rsplit('[', 1)[0] for row in rows])
        del rows
        lengths = tokenizer(texts, truncation=False, add_special_tokens=True, return_length=True)['length']
        order = np.argsort(lengths, kind='stable')
        values = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
        started = time.perf_counter()
        for offset in range(0, len(texts), args.batch):
            selected = order[offset:offset+args.batch]
            token_batch = tokenizer([texts[index] for index in selected], padding=True, truncation=True,
                                    max_length=args.max_length, return_special_tokens_mask=True, return_tensors='pt')
            token_batch = {name: value.to(args.device) for name, value in token_batch.items()}
            special = token_batch.pop('special_tokens_mask')
            out = model(**token_batch).last_hidden_state
            values[selected] = token_mean(out, token_batch['attention_mask'], special).half().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'Non-finite BERT cache: {split}')
        state[split] = values
        metadata['splits'][split] = {'rows': len(values), 'seconds_encode': time.perf_counter() - started,
                                     'truncated': int(np.count_nonzero(np.asarray(lengths) > args.max_length))}
        print(split, metadata['splits'][split], flush=True)
    state['sha256'] = hashes
    metadata['extraction_seconds'] = time.perf_counter() - extraction_started
    if use_cuda:
        metadata.update(gpu=torch.cuda.get_device_name(), peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez(stream, **state)
    metadata['cache_bytes'] = args.output.stat().st_size
    with (args.output.with_suffix('.json')).open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=96)
    build(parser.parse_args())

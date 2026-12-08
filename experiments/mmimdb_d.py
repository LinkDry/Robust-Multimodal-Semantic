"""Frozen MM-IMDb modality diagnosis and matched two-link AWGN experiment."""

import argparse
import ast
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.bert_text_cache import REVISION as BERT_REVISION, token_mean


SPLITS = ('train', 'dev', 'test')
METHODS = ('mask', 'single', 'symmetric', 'joint')
OUTAGES = ('none', 'image', 'text')
SNRS = (-6, 0, 6, 12)
SEEDS = (11, 29, 47)
USES = 8
NON_TARGET_GENRES = {'Adult', 'News', 'Reality-TV', 'Talk-Show'}


def signature(text, labels):
    return ' '.join(text.casefold().split()), tuple(sorted(labels))


def references(root):
    import pyarrow.parquet as pq

    split_ids = json.loads((root / 'official-splits').read_text(encoding='utf-8'))
    registry = {}
    labels = set()
    seen = set()
    for split in SPLITS:
        rows = pq.read_table(root / ('ref-' + split)).to_pylist()
        ids = [row['image_ids'] for row in rows]
        if ids != split_ids[split] or seen.intersection(ids) or len(ids) != len(set(ids)):
            raise ValueError(f'Unexpected or overlapping reference split: {split}')
        seen.update(ids)
        for row in rows:
            genre_field = row['category']
            genres = set(ast.literal_eval(genre_field) if isinstance(genre_field, str) else genre_field) - NON_TARGET_GENRES
            labels.update(genres)
            key = signature(row['desc'], genres)
            registry.setdefault(key, []).append((split, row['image_ids']))
    return registry, tuple(sorted(labels))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@torch.inference_mode()
def cache_features(args):
    import pyarrow.parquet as pq
    from PIL import Image, ImageOps
    from transformers import BertModel, BertTokenizerFast, ViTForImageClassification, ViTImageProcessor

    registry, genres = references(args.root)
    candidates = [get for get in sorted((args.root / 'raw').glob('*.parquet')) if not args.shard or get.name == args.shard]
    if not candidates:
        raise FileNotFoundError('No verified parquet shards under raw/')
    mapping = {label: index for index, label in enumerate(genres)}
    torch.cuda.reset_peak_memory_stats()
    vision_model, loading = ViTForImageClassification.from_pretrained(
        args.vision, local_files_only=True, weights_only=True, dtype=torch.float16, output_loading_info=True)
    if loading['missing_keys'] or loading['unexpected_keys'] or loading['mismatched_keys']:
        raise ValueError(f'Incorrect vision checkpoint weights: {loading}')
    encoder = vision_model.to('cuda').eval().vit
    processor = ViTImageProcessor.from_pretrained(args.vision, local_files_only=True)
    tokenizer = BertTokenizerFast.from_pretrained(args.text, local_files_only=True)
    text_encoder = BertModel.from_pretrained(args.text, local_files_only=True, weights_only=True,
                                             dtype=torch.float16).to('cuda').eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in candidates:
        target = args.output / (path.stem + '.npz')
        if target.exists():
            continue
        unmatched = ambiguous = broken_image = 0
        seen = set()
        all_image, all_text, all_labels, all_ids, all_splits = [], [], [], [], []
        started = time.perf_counter()
        for batch in pq.ParquetFile(path).iter_batches(batch_size=args.batch, columns=['image', 'text', 'labels']):
            images, texts, marks = [], [], []
            for row in batch.to_pylist():
                if not row['text'] or not row['labels'] or not row['image'] or not row['image'].get('bytes'):
                    unmatched += 1
                    continue
                info = registry.get(signature(row['text'], row['labels']))
                if not info:
                    unmatched += 1
                    continue
                if len(info) != 1 or info[0][1] in seen:
                    ambiguous += 1
                    continue
                try:
                    with Image.open(BytesIO(row['image']['bytes'])) as im:
                        images.append(ImageOps.exif_transpose(im).convert('RGB'))
                except (OSError, ValueError):
                    broken_image += 1
                    continue
                seen.add(info[0][1])
                texts.append(row['text'])
                marks.append((info[0], row['labels']))
            if not marks:
                continue
            pixels = processor(images, return_tensors='pt')['pixel_values'].to('cuda', dtype=torch.float16)
            encoded = encoder(pixel_values=pixels).last_hidden_state
            all_image.append(encoded[:, 0].cpu().numpy())
            words = tokenizer(texts, padding=True, truncation=True, max_length=256,
                              return_special_tokens_mask=True, return_tensors='pt').to('cuda')
            special = words.pop('special_tokens_mask')
            hidden = text_encoder(**words).last_hidden_state
            all_text.append(token_mean(hidden, words['attention_mask'], special).half().cpu().numpy())
            labels = np.zeros((len(marks), len(mapping)), dtype=bool)
            for index, ((split, movie_id), names) in enumerate(marks):
                all_ids.append(movie_id)
                all_splits.append(split)
                labels[index, [mapping[name] for name in names]] = True
            all_labels.append(labels)
        if not all_ids:
            raise ValueError(f'No aligned plot/genre/image rows: {path}')
        metadata = dict(source_sha256=digest(path), seconds=time.perf_counter()-started, rows=len(all_ids),
                        unmatched=unmatched, ambiguous=ambiguous, broken_image=broken_image,
                        load_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                        reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20,
                        vision_revision=(args.vision/'revision.txt').read_text().strip(), bert_revision=BERT_REVISION)
        with target.with_suffix('.partial').open('wb') as stream:
            np.savez(stream, image=np.concatenate(all_image), text=np.concatenate(all_text),
                     labels=np.concatenate(all_labels), movie_id=all_ids, split=all_splits, genres=genres,
                     metadata=json.dumps(metadata))
        target.with_suffix('.partial').replace(target)
        print(path.name, metadata, flush=True)


def f1(pred, ref):
    true = np.count_nonzero(pred & ref, axis=0)
    denom = np.count_nonzero(pred, axis=0) + np.count_nonzero(ref, axis=0)
    return np.array([np.mean(2 * true / np.maximum(denom, 1)), 2 * true.sum() / max(denom.sum(), 1)])


def normalize(values, energy):
    scale = values.norm(dim=-1, keepdim=True)
    fallback = (torch.arange(values.shape[-1], device=values.device) == 0).to(values.dtype)
    return torch.where(scale > 1e-8, values / scale.clamp_min(1e-8), fallback) * energy**.5


def mlp(in_width, width, out_width):
    return nn.Sequential(nn.Linear(in_width, width), nn.LayerNorm(width), nn.GELU(), nn.Linear(width, out_width))


class Codec(nn.Module):
    def __init__(self, dims, classes, method):
        super().__init__()
        self.method = method
        self.extra = dict(mask=(0, 0), single=(2, 0), symmetric=(2, 2), joint=(2, 2), targeted=(2, 2))[method]
        self.image_stem, self.text_stem = (mlp(dim, 128, 96) for dim in dims)
        self.local = nn.ModuleList(nn.Linear(96, 2 * (USES-add)) for add in self.extra)
        if method == 'joint':
            self.evidence = mlp(192, 36, 4)
        elif method == 'targeted':
            self.evidence = nn.ModuleList(mlp(192, 18, 4) for _ in range(2))
        elif method == 'symmetric':
            self.evidence = nn.ModuleList(mlp(96, 36, 4) for _ in range(2))
        elif method == 'single':
            self.evidence = mlp(96, 36, 4)
        self.decoder = mlp(4*USES+2, 128, classes)

    def transmit(self, image, text):
        hidden = self.image_stem(image), self.text_stem(text)
        if self.method == 'joint':
            shared = self.evidence(torch.cat(hidden, dim=-1))
            extra = (shared, shared)
        elif self.method == 'targeted':
            multimodal = torch.cat(hidden, dim=-1)
            extra = tuple(head(multimodal) for head in self.evidence)
        elif self.method == 'symmetric':
            extra = (self.evidence[0](hidden[1]), self.evidence[1](hidden[0]))
        elif self.method == 'single':
            extra = (self.evidence(hidden[1]), None)
        else:
            extra = (None, None)
        signals = []
        for link, added in enumerate(self.extra):
            value = normalize(self.local[link](hidden[link]), USES-added)
            if added:
                value = torch.cat((value, normalize(extra[link], added)), dim=-1)
            signals.append(value)
        return torch.stack(signals, dim=1)

    def receive(self, received, mask):
        visible = torch.where(mask.unsqueeze(-1), received, 0.)
        return self.decoder(torch.cat((visible.flatten(1), mask.to(visible.dtype)), dim=1))


def data_from_cache(path, device, partial):
    shards = sorted(path.glob('*.npz'))
    if not shards or (len(shards) != 4 and not partial):
        raise ValueError('Need four caches, or explicitly use --partial')
    merged = {}
    manifest = []
    genres = None
    for shard in shards:
        with np.load(shard, allow_pickle=False) as archive:
            if genres is not None and not np.array_equal(archive['genres'], genres):
                raise ValueError('Cache genres mismatch')
            genres = archive['genres']
            for field in ('image', 'text', 'labels', 'movie_id', 'split'):
                merged.setdefault(field, []).append(archive[field])
            manifest.append(json.loads(str(archive['metadata'])))
    merged = {key: np.concatenate(value) for key, value in merged.items()}
    if len(set(merged['movie_id'])) != len(merged['movie_id']):
        raise ValueError('Duplicate movie IDs across caches')
    labels = merged['labels']
    split_idx = {split: np.flatnonzero(merged['split'] == split) for split in SPLITS}
    if any(not len(rows) for rows in split_idx.values()):
        raise ValueError('Cache does not cover train/dev/test')
    arrays = []
    for key in ('image', 'text'):
        values = merged[key].astype(np.float32)
        train = values[split_idx['train']]
        arrays.append(((values-train.mean(0))/train.std(0).clip(min=1e-5)).clip(-12,12))
    items = {split: (tuple(torch.from_numpy(x[idx]).to(device) for x in arrays),
                     torch.from_numpy(labels[idx]).to(device), merged['movie_id'][idx]) for split, idx in split_idx.items()}
    return items, dict(cache=manifest, counts={split: len(rows) for split, rows in split_idx.items()}, genres=genres.tolist())


def add_noise(signal, snr, noise):
    amplitude = (0.5 * 10. ** (-snr/10)).sqrt()
    return signal + amplitude[:, None, None] * noise


def masks(codes):
    return codes[:, None] != torch.arange(1, 3, device=codes.device)


def thresholds(logits, labels):
    dev = logits.cpu().numpy().reshape(-1, labels.shape[-2], labels.shape[-1])
    ref = labels.cpu().numpy()
    candidates = np.linspace(-1.5, 1.5, 31)
    return float(max(candidates, key=lambda val: np.mean([f1(item >= val, ref).mean() for item in dev])))


@torch.no_grad()
def sweep(model, features, seed, draws):
    signal = model.transmit(*features)
    device = signal.device
    generator = torch.Generator(device=device).manual_seed(seed)
    results = torch.empty((3, len(SNRS), draws, len(signal), model.decoder[-1].out_features))
    for draw in range(draws):
        noise = torch.randn(signal.shape, device=device, generator=generator)
        for si, snr in enumerate(SNRS):
            noisy = add_noise(signal, torch.full((len(signal),), snr, device=device), noise)
            for area in range(3):
                code = torch.full((len(signal),), area, device=device)
                results[area, si, draw] = model.receive(noisy, masks(code)).cpu()
    return results, (signal.square().sum(-1)-USES).abs().max().item()


def fit(items, method, seed, args):
    torch.manual_seed(seed)
    train, labels, _ = items['train']
    dev, dev_labels, _ = items['dev']
    device = labels.device
    widths = tuple(x.shape[1] for x in train)
    classes = labels.shape[1]
    link = method in METHODS
    selected = {'image': [0], 'text': [1], 'both': [0, 1]}.get(method, [])
    model = (Codec(widths, classes, method) if link else mlp(sum(widths[idx] for idx in selected), 128, classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    rates = labels.float().mean(0).clamp(min=.005)
    weights = ((1-rates)/rates).sqrt().clamp(1,6)
    rng = torch.Generator(device=device).manual_seed(seed + 2490)
    best = float('inf')
    for epoch in range(args.epochs):
        model.train()
        for ix in torch.randperm(len(labels), generator=rng, device=device).split(args.batch):
            inputs = tuple(item[ix] for item in train)
            if link:
                emitted = model.transmit(*inputs)
                snr = torch.empty(len(ix), device=device).uniform_(-6., 12., generator=rng)
                noise = torch.randn(emitted.shape, device=device, generator=rng)
                code = torch.randint(3, (len(ix),), generator=rng, device=device)
                prediction = model.receive(add_noise(emitted, snr, noise), masks(code))
            else:
                prediction = model(torch.cat([inputs[idx] for idx in selected], dim=1))
            loss = F.binary_cross_entropy_with_logits(prediction, labels[ix].float(), pos_weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = sweep(model, dev, 812, 1)[0] if link else model(torch.cat([dev[idx] for idx in selected], dim=1)).cpu()
            expanded = dev_labels.cpu().float().expand_as(logits)
            check = F.binary_cross_entropy_with_logits(logits, expanded, pos_weight=weights.cpu()).item()
            if check < best:
                best = check
                best_epoch = epoch+1
                best_weights = {key: value.clone() for key, value in model.state_dict().items()}
                best_logits = logits
    model.load_state_dict(best_weights)
    cut = thresholds(best_logits, dev_labels)
    test, _, _ = items['test']
    if link:
        logits, error = sweep(model, test, 963, args.noise_draws)
    else:
        with torch.no_grad():
            logits = model(torch.cat([test[idx] for idx in selected], dim=1)).cpu()
        error = None
    return logits.numpy() >= cut, dict(seed=seed, method=method, dev_loss=best, epoch=best_epoch,
                                        threshold=cut, max_per_link_energy_error=error,
                                        params=sum(x.numel() for x in model.parameters()))


def score_rows(prediction, labels, method):
    if prediction.ndim == 2:
        return [dict(method=method, **dict(zip(('macro','micro'),f1(prediction, labels))))]
    return [dict(method=method, outage=outage, snr=snr,
                 **dict(zip(('macro','micro'), np.mean([f1(value, labels) for value in prediction[oi,si]],axis=0))))
            for oi,outage in enumerate(OUTAGES) for si,snr in enumerate(SNRS)]


def run(args):
    torch.set_num_threads(4)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    items, metadata = data_from_cache(args.cache, 'cuda', args.partial)
    labels = items['test'][1].cpu().numpy()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, config, archives = [], [], {}
    methods = ('image','text','both') if args.phase=='health' else METHODS
    print(metadata['counts'], 'test majority label prevalence', labels.mean(0).max(), flush=True)
    for seed in args.seeds:
        for method in methods:
            predicted, details = fit(items, method, seed, args)
            config.append(details)
            rows.extend(dict(seed=seed, **row) for row in score_rows(predicted, labels, method))
            archives[f'{seed}_{method}'] = predicted
            print(seed, method, details, round(time.perf_counter()-started,1), flush=True)
    with (args.output/'metrics.csv').open('w', encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output/'predictions.npz', labels=labels, movies=items['test'][2], **archives)
    metadata.update(runs=config, seconds=time.perf_counter()-started,
                    tx_symbols=16 if args.phase=='link' else None, tx_energy=16 if args.phase=='link' else None,
                    peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, noise_draws=args.noise_draws)
    (args.output/'summary.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest='action',required=True)
    cache=actions.add_parser('cache')
    for name in ('root','vision','text','output'):
        cache.add_argument('--'+name,type=Path,required=True)
    cache.add_argument('--batch',type=int,default=48)
    cache.add_argument('--shard')
    eval_parser=actions.add_parser('run')
    eval_parser.add_argument('--cache',type=Path,required=True)
    eval_parser.add_argument('--output',type=Path,required=True)
    eval_parser.add_argument('--phase',choices=('health','link'),required=True)
    eval_parser.add_argument('--epochs',type=int,default=16)
    eval_parser.add_argument('--batch',type=int,default=256)
    eval_parser.add_argument('--noise-draws',type=int,default=3)
    eval_parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    eval_parser.add_argument('--partial',action='store_true')
    args=parser.parse_args()
    (cache_features if args.action=='cache' else run)(args)

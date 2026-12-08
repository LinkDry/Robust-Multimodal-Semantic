"""UPMC Food-101 paired frozen-feature check with automatic two-link pilot."""

import argparse
from collections import Counter
import csv
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import time
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from experiments.bert_text_cache import REVISION, token_mean
from experiments.mmimdb_d import Codec, METHODS, OUTAGES, SEEDS, SNRS, USES, add_noise, masks, mlp, sweep
from experiments.mosei_pilot import cluster_ci


CLIP_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
SPLITS = ('train', 'val', 'test')


def title_words(text):
    return ' '.join(re.findall(r'[a-z0-9]+', html.unescape(text).casefold()))


def title_has_label(text, label):
    return f' {title_words(label)} ' in f' {title_words(text)} '


def title_redactor(labels):
    phrases = sorted({title_words(label) for label in labels}, key=lambda phrase: (-len(phrase), phrase))
    pattern = re.compile(r'\b(?:' + '|'.join(map(re.escape, phrases)) + r')\b')
    return lambda text: ' '.join(pattern.sub(' ', title_words(text)).split())


def decode_entry(block, begin, row):
    filename, offset, compressed, size, crc, method, *_ = row
    local = offset - begin
    if local < 0 or len(block) < local + 30:
        raise ValueError(f'Missing ZIP header: {filename}')
    sig, _, flags, stored_method, _, _, _, _, _, name_len, extra_len = struct.unpack_from('<4s5H3I2H', block, local)
    actual = block[local+30:local+30+name_len].decode('utf8' if flags & 0x800 else 'cp437')
    if sig != b'PK\x03\x04' or actual != filename or stored_method != method or flags & 1:
        raise ValueError(f'ZIP member mismatch: {filename}')
    start = local + 30 + name_len + extra_len
    payload = block[start:start+compressed]
    if len(payload) != compressed or method not in (0, 8):
        raise ValueError(f'Invalid ZIP member payload: {filename}')
    image = zlib.decompress(payload, -15) if method == 8 else payload
    if len(image) != size or zlib.crc32(image) != crc:
        raise ValueError(f'Image CRC mismatch: {filename}')
    return image


def health_gate(image, text, joint, gain_interval, max_gap=.10):
    return bool(abs(image - text) <= max_gap and joint - max(image, text) >= .02 and gain_interval[0] > 0)


def paired_link_contrasts(correct, identities, reference='joint', baselines=('single', 'symmetric')):
    contrasts = {}
    for baseline in baselines:
        difference = correct[reference].astype(float) - correct[baseline]
        groups = {outage: difference[:, index:index+1] for index, outage in enumerate(OUTAGES)}
        groups['average_erasure'] = difference[:, 1:]
        contrasts[baseline] = {
            name: dict(delta=float(group.mean()),
                       ci95=cluster_ci(group.mean(axis=(0, 1, 2, 3)), identities, seed=71243, draws=2000),
                       seed_deltas=group.mean(axis=(1, 2, 3, 4)).tolist())
            for name, group in groups.items()
        }
    return contrasts


@torch.inference_mode()
def build_cache(args):
    from PIL import Image, ImageOps
    from torchvision import transforms
    from transformers import BertModel, BertTokenizerFast

    torch.set_num_threads(4)
    root = args.root
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    titles = json.loads((root/'text.json').read_text(encoding='utf8'))
    categories = json.loads((root/'class_idx.json').read_text(encoding='utf8'))
    for name, expected in manifest['meta_hashes'].items():
        assert hashlib.sha256((root/f'{name}.json').read_bytes()).hexdigest() == expected
    blocks = manifest['blocks']
    assert len(blocks) == 202
    with args.clip.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest() != CLIP_SHA:
            raise ValueError('CLIP checkpoint SHA-256 mismatch')
    torch.cuda.reset_peak_memory_stats()
    clip = torch.jit.load(str(args.clip), map_location='cuda').eval()
    preprocess = transforms.Compose((transforms.Resize(224,interpolation=transforms.InterpolationMode.BICUBIC),
                                    transforms.CenterCrop(224), transforms.ToTensor(),
                                    transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))))
    tokenizer = BertTokenizerFast.from_pretrained(args.bert,local_files_only=True)
    bert, report = BertModel.from_pretrained(args.bert,local_files_only=True,weights_only=True,
                                           dtype=torch.float16,output_loading_info=True)
    if report['missing_keys'] or report['mismatched_keys']:
        raise ValueError(f'BERT weights mismatch: {report}')
    bert = bert.to('cuda').eval()
    redact = title_redactor(categories)
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    for record in blocks:
        out = args.output/(Path(record['name']).stem+'.npz')
        if out.exists():
            continue
        data_path = root/'blocks'/record['name']
        wait_start = time.perf_counter()
        while not data_path.is_file():
            if time.perf_counter()-wait_start > 240:
                raise TimeoutError(f'No downloaded data: {data_path}')
            time.sleep(2)
        blob = data_path.read_bytes()
        assert len(blob)==record['end']-record['begin']+1
        pictures, file_ids, texts, matches, targets, splits, hashes = [],[],[],[],[],[],[]
        for row in record['rows']:
            filename, *_, split, target = row
            identity = Path(filename).name
            assert Path(filename).parent.name == record['label'] and categories[record['label']]==target
            content = decode_entry(blob, record['begin'], row)
            try:
                with Image.open(BytesIO(content)) as picture:
                    pictures.append(preprocess(ImageOps.exif_transpose(picture).convert('RGB')))
            except (OSError, ValueError):
                print('Undecodable image:', identity, flush=True)
                continue
            title = html.unescape(titles[identity])
            matches.append(title_has_label(title,record['label']))
            file_ids.append(identity)
            texts.append(title)
            targets.append(target)
            splits.append(split)
            hashes.append(hashlib.sha256(content).hexdigest())

        def encode_text(samples):
            arrays=[]
            for offset in range(0,len(samples),args.batch):
                words = tokenizer(samples[offset:offset+args.batch],padding=True,truncation=True,max_length=96,
                                  return_special_tokens_mask=True,return_tensors='pt').to('cuda')
                special = words.pop('special_tokens_mask')
                hidden = bert(**words).last_hidden_state
                arrays.append(token_mean(hidden,words['attention_mask'],special).half().cpu().numpy())
            return np.concatenate(arrays)

        vision = np.concatenate([clip.encode_image(batch.to('cuda',dtype=torch.float16)).half().cpu().numpy()
                                 for batch in torch.stack(pictures).split(args.batch)])
        np.savez(out,image=vision,text=encode_text(texts),redacted=encode_text(list(map(redact,texts))),
                 ids=file_ids,labels=targets,splits=splits,label_in_title=matches,image_hashes=hashes)
        if len(list(args.output.glob('*.npz'))) % 30 == 0:
            print('Cached',len(list(args.output.glob('*.npz'))),'of',len(blocks),flush=True)
    info=dict(cache_seconds_including_block_wait=time.perf_counter()-start,clip_sha256=CLIP_SHA,
              bert_revision=REVISION,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
              peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,batch=args.batch)
    (args.output/'cache.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info,flush=True)


def load_features(cache, target_text):
    fields=('image',target_text,'ids','labels','splits','label_in_title','image_hashes')
    shards = sorted(cache.glob('*.npz'))
    if len(shards)!=202:
        raise ValueError('Require all 202 selected blocks')
    parts={field:[] for field in fields}
    for path in shards:
        with np.load(path,allow_pickle=False) as data:
            for field in fields:
                parts[field].append(data[field])
    data={name:np.concatenate(items) for name,items in parts.items()}
    assert len(np.unique(data['ids']))==len(data['ids'])
    hashes = data['image_hashes']
    overlap = (set(hashes[data['splits']=='train']) & set(hashes[data['splits']!='train'])) | (set(hashes[data['splits']=='val']) & set(hashes[data['splits']=='test']))
    keep = ~np.isin(hashes, list(overlap))
    train = keep & (data['splits']=='train')
    normalized=[]
    for view in ('image',target_text):
        values = data[view].astype(np.float32)
        assert np.isfinite(values).all()
        normalized.append(((values-values[train].mean(0))/values[train].std(0).clip(min=1e-5)).clip(-12,12))
    result={}
    for split in SPLITS:
        mask = keep & (data['splits']==split)
        assert len(np.unique(data['labels'][mask]))==101
        result[split]=(tuple(torch.from_numpy(arr[mask]).to('cuda') for arr in normalized),
                       torch.from_numpy(data['labels'][mask]).to('cuda'),data['ids'][mask])
    audit=dict(counts={split:len(result[split][1]) for split in SPLITS},cross_split_duplicate_hashes=len(overlap),
               dropped_duplicate_rows=int((~keep).sum()), title_contains_test=float(data['label_in_title'][keep & (data['splits']=='test')].mean()))
    return result,audit


def outage_losses(model, noisy, targets):
    losses = []
    for outage in range(len(OUTAGES)):
        condition = torch.full_like(targets, outage)
        losses.append(F.cross_entropy(model.receive(noisy, masks(condition)), targets))
    return torch.stack(losses)


def fit(splits, method, seed, swap=False):
    torch.manual_seed(seed)
    train, target, _ = splits['train']
    validation, validation_target, _ = splits['val']
    test, _, _ = splits['test']
    if swap:
        train,validation,test=train[::-1],validation[::-1],test[::-1]
    is_link=method in (*METHODS, 'targeted', 'joint_matched')
    all_losses = method in ('targeted', 'joint_matched')
    use = {'image':(0,), 'text':(1,), 'joint_clean':(0,1)}.get(method,())
    dims = tuple(array.shape[-1] for array in train)
    codec_method = 'joint' if method == 'joint_matched' else method
    model = (Codec(dims,101,codec_method) if is_link else mlp(sum(dims[index] for index in use),128,101)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    rng=torch.Generator(device='cuda').manual_seed(seed+2490)
    minimum=float('inf')
    for epoch in range(16):
        model.train()
        for idx in torch.randperm(len(target),device='cuda',generator=rng).split(256):
            features=tuple(array[idx] for array in train)
            if is_link:
                waveform=model.transmit(*features)
                snr=torch.empty(len(idx),device='cuda').uniform_(-6.,12.,generator=rng)
                noise=torch.randn(waveform.shape,device='cuda',generator=rng)
                codes=torch.randint(3,(len(idx),),device='cuda',generator=rng)
                noisy = add_noise(waveform, snr, noise)
                if all_losses:
                    loss = outage_losses(model, noisy, target[idx]).mean()
                else:
                    loss = F.cross_entropy(model.receive(noisy, masks(codes)), target[idx])
            else:
                logits=model(torch.cat([features[index] for index in use],dim=1))
                loss = F.cross_entropy(logits, target[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            preds=sweep(model,validation,812,1)[0] if is_link else model(torch.cat([validation[index] for index in use],1)).cpu()
            dev_labels=validation_target.cpu().expand(preds.shape[:-1]).reshape(-1)
            loss=F.cross_entropy(preds.reshape(-1,101),dev_labels).item()
            if loss<minimum:
                minimum=loss;best={key:value.clone() for key,value in model.state_dict().items()};best_epoch=epoch+1
                dev_acc=float((preds.argmax(-1).flatten()==dev_labels).float().mean())
    model.load_state_dict(best)
    with torch.no_grad():
        if is_link:
            logits,energy_error=sweep(model,test,963,3)
            if swap:
                logits=logits[[0,2,1]]
        else:
            energy_error=None
            logits=model(torch.cat([test[index] for index in use],dim=1)).cpu()
    return logits.argmax(-1).numpy(),dict(seed=seed, method=method, epoch=best_epoch, dev_acc=dev_acc,
                                        energy_error=energy_error, parameters=sum(param.numel() for param in model.parameters()),
                                        loss_schedule='joint_all_outages' if all_losses else 'original')


def experiment(args):
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=True,exist_ok=False)
    splits,audit=load_features(args.cache,'redacted' if args.redacted else 'text')
    labels=splits['test'][1].cpu().numpy()
    identities=splits['test'][2]
    results={}; records=[]
    for method in ('image','text','joint_clean'):
        measurements=[]
        for seed in SEEDS:
            predicted,info=fit(splits,method,seed)
            measurements.append(predicted==labels); records.append(dict(info,test_top1=float((predicted==labels).mean())))
        results[method]=np.stack(measurements)
    scores={key:float(array.mean()) for key,array in results.items()}
    best_test=max(('image','text'),key=scores.get)
    gain=(results['joint_clean'].astype(float)-results[best_test]).mean(0)
    interval=cluster_ci(gain,identities,seed=71222,draws=2000)
    max_gap = args.max_gap_pp / 100
    passed=(not args.redacted) and health_gate(scores['image'],scores['text'],scores['joint_clean'],interval,max_gap)
    audit.update(scores=scores,health_details=records,fusion_gain=float(gain.mean()),fusion_ci=interval,
                 passed=passed,redacted=args.redacted,gate=dict(max_gap=max_gap,min_gain=.02,require_ci_lower_positive=True))
    np.savez_compressed(args.output/'health.npz',labels=labels,ids=identities,**results)
    audit.update(peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    (args.output/'health.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    if not passed:
        print('D not triggered',flush=True)
        return

    strongest=max(('image','text'),key=lambda name:np.mean([row['dev_acc'] for row in records if row['method']==name]))
    methods = (*METHODS, 'targeted', 'joint_matched') if args.targeted else METHODS
    rows, correct, fits=[],{},[]
    for method in methods:
        measurements=[]
        for seed in SEEDS:
            predictions, config=fit(splits,method,seed,swap=method=='single' and strongest=='image')
            fits.append(config)
            measurements.append(predictions==labels)
        correct[method]=np.stack(measurements)
        print(f'Finished {method} ({len(SEEDS)} seeds)', flush=True)
        for area,outage in enumerate(OUTAGES):
            for snr_index,snr in enumerate(SNRS):
                rows.append(dict(method=method,outage=outage,snr=snr,top1=float(correct[method][:,area,snr_index].mean())))
    with (args.output/'link.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    np.savez_compressed(args.output/'link.npz',labels=labels,ids=identities,**correct)
    contrasts = paired_link_contrasts(correct, identities)
    aggregates={method:{outage:float(array[:,idx].mean()) for idx,outage in enumerate(OUTAGES)} for method,array in correct.items()}
    for method in methods:
        aggregates[method]['average_erasure']=float(correct[method][:,1:].mean())
    summary=dict(used_complex_symbols=2*USES,total_energy=2*USES,strongest_dev=strongest,fits=fits,results=aggregates,
                 seeds=SEEDS,snrs=SNRS,outages=OUTAGES,noise_draws=3,bootstrap_draws=2000,
                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,paired_contrasts=contrasts,
                 joint_minus_symmetric_erasure=contrasts['symmetric']['average_erasure']['delta'],
                 pair_ci95=contrasts['symmetric']['average_erasure']['ci95'])
    if args.targeted:
        summary['targeted_contrasts'] = paired_link_contrasts(
            correct, identities, reference='targeted', baselines=(*METHODS, 'joint_matched'))
    (args.output/'link.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action',required=True)
    cache=commands.add_parser('cache')
    for name in ('root','clip','bert','output'):
        cache.add_argument('--'+name,type=Path,required=True)
    cache.add_argument('--batch',type=int,default=48)
    run=commands.add_parser('run')
    for name in ('cache','output'):
        run.add_argument('--'+name,type=Path,required=True)
    run.add_argument('--redacted',action='store_true')
    run.add_argument('--max-gap-pp',type=float,default=10.,help='Maximum single-modality gap in percentage points')
    run.add_argument('--targeted', action='store_true', help='Also compare two directional heads and a matched-loss shared head')
    options=parser.parse_args()
    if options.action == 'run' and not 0 <= options.max_gap_pp <= 100:
        parser.error('--max-gap-pp must be in [0, 100]')
    (build_cache if options.action=='cache' else experiment)(options)

"""Lock the complete UPMC evaluation membership against frozen pilot train/dev."""

import argparse
from collections import Counter
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import struct
import time

import numpy as np
import torch

from experiments.bert_text_cache import REVISION, token_mean
from experiments.upmc_food101 import CLIP_SHA, decode_entry, title_has_label, title_words


ARCHIVE_REVISION = 'a417bd8f3056ff3d49a207eae3956d7fc3abe350'
ARCHIVE_TEST_COUNT = 22716
BERT_SHA = 'a8c37082c47a788354dffd42a26fd83f81bde8bb3010b68b30b4d9506e3b7c28'


class RangeFiles:
    def __init__(self, root, chunk, stop):
        self.root = root
        self.chunk = chunk
        self.stop = stop
        self.current_start = None
        self.current = b''

    def read(self, offset, length):
        if min(offset, length) < 0 or offset+length > self.stop:
            raise ValueError('Offset outside verified archive ranges')
        output = bytearray()
        while length:
            offset_start = offset//self.chunk*self.chunk
            if offset_start != self.current_start:
                data = (self.root/f'{offset_start:012}.bin').read_bytes()
                if len(data) != min(self.chunk, self.stop-offset_start):
                    raise ValueError(f'Wrong segment byte count: {offset_start}')
                self.current_start, self.current = offset_start, data
            inside = offset-self.current_start
            count = min(length, len(self.current)-inside)
            output.extend(self.current[inside:inside+count])
            offset += count
            length -= count
        return bytes(output)

    def member(self, row):
        offset = row[1]
        header = self.read(offset, 30)
        name_length, extra_length = struct.unpack_from('<2H', header, 26)
        payload = self.read(offset+30, name_length+extra_length+row[2])
        return decode_entry(header+payload, offset, row)


def duplicate_mask(identities, file_hashes, pixel_hashes, reference_file, reference_pixel, excluded):
    return np.asarray([identity in excluded or file_hash in reference_file or pixel_hash in reference_pixel
                       for identity, file_hash, pixel_hash in zip(identities, file_hashes, pixel_hashes, strict=True)])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def frozen_reference(cache):
    fields = ('ids', 'image_hashes', 'splits', 'labels', 'image', 'text')
    paths = sorted(cache.glob('*.npz'))
    if len(paths) != 202:
        raise ValueError('Incomplete frozen training/validation cache')
    buckets = {field: [] for field in fields}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            for field in fields:
                buckets[field].append(archive[field])
    values = {field: np.concatenate(parts) for field, parts in buckets.items()}
    ids = values['ids']
    if len(set(ids)) != len(ids):
        raise ValueError('Repeated image ID in frozen cache')
    hashes, splits = values['image_hashes'], values['splits']
    shared = (set(hashes[splits=='train']) & set(hashes[splits!='train'])) | (set(hashes[splits=='val']) & set(hashes[splits=='test']))
    keep = ~np.isin(hashes, list(shared))
    counts = {split: int((keep & (splits==split)).sum()) for split in ('train','val','test')}
    if counts != {'train':7244,'val':1201,'test':3214}:
        raise ValueError(f'Frozen split differs from registered protocol: {counts}')
    return values, keep


def lock_signature(values, keep):
    sources = keep & (values['splits']!='test')
    digest = hashlib.sha256()
    for field in ('ids', 'image_hashes', 'splits', 'labels', 'image', 'text'):
        digest.update(np.ascontiguousarray(values[field][sources]).tobytes())
    return digest.hexdigest()


def decode_image(payload):
    from PIL import Image, ImageOps

    with Image.open(BytesIO(payload)) as source:
        data = ImageOps.exif_transpose(source).convert('RGB')
    pixel = hashlib.sha256()
    pixel.update(struct.pack('<II', *data.size))
    pixel.update(data.tobytes())
    return data, pixel.hexdigest()


def reference_pixels(root, manifest, cache, keep):
    aligned = {identity:(split, image_hash) for identity, split, image_hash in
               zip(cache['ids'][keep],cache['splits'][keep],cache['image_hashes'][keep],strict=True) if split!='test'}
    result = {'train': set(), 'val': set()}
    checked = set()
    for block in manifest['blocks']:
        if block['split']!='train':
            continue
        content = (root/'blocks'/block['name']).read_bytes()
        for row in block['rows']:
            identity = PurePosixPath(row[0]).name
            if identity not in aligned:
                continue
            split, expected = aligned[identity]
            raw = decode_entry(content, block['begin'], row)
            if sha(raw) != expected or row[-2] != split:
                raise ValueError('Frozen cache source differs from audited image')
            _, pixel = decode_image(raw)
            result[split].add(pixel)
            checked.add(identity)
    if checked != set(aligned):
        raise ValueError('Incomplete train/validation image audit')
    return result


@torch.inference_mode()
def freeze(args):
    from PIL import UnidentifiedImageError
    from torchvision import transforms
    from transformers import BertModel, BertTokenizerFast

    started = time.perf_counter()
    torch.set_num_threads(4)
    root = args.root
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf8'))
    for field, expected in manifest['meta_hashes'].items():
        if digest(root/f'{field}.json')!=expected:
            raise ValueError(f'Metadata digest changed: {field}')
    titles = json.loads((root/'text.json').read_text(encoding='utf8'))
    labels = json.loads((root/'class_idx.json').read_text(encoding='utf8'))
    membership = json.loads((root/'split.json').read_text(encoding='utf8'))
    test_ids = set(membership['test'])
    expected_ids = len(test_ids)==len(membership['test'])==ARCHIVE_TEST_COUNT
    if not expected_ids or test_ids.intersection(set(membership['train']) | set(membership['val'])):
        raise ValueError('Invalid complete test membership')
    wanted = [row for row in json.loads((root/'zip-index.json').read_text(encoding='utf8'))
              if row[0].startswith('UPMC-Food-101/images/test/') and not row[0].endswith('/')]
    wanted.sort(key=lambda row: row[1])
    if len(wanted)!=ARCHIVE_TEST_COUNT or {PurePosixPath(row[0]).name for row in wanted}!=test_ids:
        raise ValueError('ZIP index does not match full reference membership')
    ranges = root/'full-test-ranges'
    range_info = json.loads((ranges/'done.json').read_text(encoding='utf8'))
    if range_info['revision']!=manifest['archive_revision'] or range_info['revision']!=ARCHIVE_REVISION:
        raise ValueError('Archive revision mismatch')
    reader = RangeFiles(ranges, range_info['chunk'], range_info['stop'])
    cache, keep = frozen_reference(args.frozen_cache)
    # Keep the earlier exclusions even though the corresponding pilot source rows were also removed.
    previous = set(cache['ids'][~keep & (cache['splits']=='test')])
    reference_role = keep & (cache['splits']!='test')
    reference_file = set(cache['image_hashes'][reference_role])
    reference_titles = {title_words(titles[identity]) for identity in cache['ids'][reference_role]}
    print('Verifying frozen train/validation image bytes and decoded pixels',flush=True)
    pixels = reference_pixels(root, manifest, cache, keep)
    if pixels['train'] & pixels['val']:
        raise ValueError('Decoded image repeats cross train/validation; require separate resolution')
    reference_pixel = pixels['train'] | pixels['val']
    if digest(args.clip)!=CLIP_SHA or digest(args.bert/'pytorch_model.bin')!=BERT_SHA:
        raise ValueError('Frozen encoder digest mismatch')
    frozen_test_files = dict(zip(cache['ids'][cache['splits']=='test'],cache['image_hashes'][cache['splits']=='test'],strict=True))
    torch.cuda.reset_peak_memory_stats()
    clip = torch.jit.load(str(args.clip), map_location='cuda').eval()
    transform = transforms.Compose((transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                                    transforms.CenterCrop(224), transforms.ToTensor(),
                                    transforms.Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))))
    tokenizer = BertTokenizerFast.from_pretrained(args.bert, local_files_only=True)
    bert, report = BertModel.from_pretrained(args.bert, local_files_only=True, weights_only=True,
                                           dtype=torch.float16, output_loading_info=True)
    if report['missing_keys'] or report['mismatched_keys']:
        raise ValueError('Frozen BERT checkpoint did not load')
    bert = bert.to('cuda').eval()
    ids, classes, hashes, pixel_hashes, title_matches, title_overlap = [], [], [], [], [], []
    all_visual, all_text, pictures, texts = [], [], [], []
    counts = Counter()
    bad = []

    def batch():
        words = tokenizer(texts,padding=True,truncation=True,max_length=96,
                          return_special_tokens_mask=True,return_tensors='pt').to('cuda')
        special = words.pop('special_tokens_mask')
        hidden = bert(**words).last_hidden_state
        all_text.append(token_mean(hidden,words['attention_mask'],special).half().cpu().numpy())
        all_visual.append(clip.encode_image(torch.stack(pictures).to('cuda',dtype=torch.float16)).half().cpu().numpy())
        pictures.clear()
        texts.clear()

    for index, row in enumerate(wanted,1):
        path = PurePosixPath(row[0])
        identity, category = path.name, path.parent.name
        if path.stem.rsplit('_',1)[0]!=category or not titles.get(identity) or category not in labels:
            raise ValueError(f'Invalid image/title/category metadata: {path}')
        raw = reader.member(row)
        file_hash = sha(raw)
        counts['validated_zip_crc'] += 1
        if identity in frozen_test_files and frozen_test_files[identity]!=file_hash:
            raise ValueError('Previously cached test image differs from the complete archive')
        try:
            image, pixel = decode_image(raw)
        except (UnidentifiedImageError, OSError, ValueError):
            counts['bad_image'] += 1
            bad.append(identity)
            continue
        frozen_reject, byte_hit, pixel_hit = identity in previous, file_hash in reference_file, pixel in reference_pixel
        counts['previous_excluded'] += frozen_reject
        counts['matches_retained_train_val_bytes'] += byte_hit
        counts['matches_retained_train_val_pixels'] += pixel_hit
        counts['pixel_only_matches_retained_train_val'] += pixel_hit and not byte_hit
        if frozen_reject or byte_hit or pixel_hit:
            counts['test_excluded_union'] += 1
            bad.append(identity)
            continue
        ids.append(identity)
        classes.append(labels[category])
        hashes.append(file_hash)
        pixel_hashes.append(pixel)
        title = html.unescape(titles[identity])
        title_matches.append(title_has_label(title, category))
        title_overlap.append(title_words(titles[identity]) in reference_titles)
        pictures.append(transform(image))
        texts.append(title)
        if len(pictures)==args.batch:
            batch()
        if index%3000==0:
            print(f'Full test: {index}/{ARCHIVE_TEST_COUNT} checked, {len(ids)} retained',flush=True)
    if pictures:
        batch()
    counts['retained'] = len(ids)
    if counts['previous_excluded']!=18 or len(set(ids))!=len(ids) or set(ids)|set(bad)!=test_ids:
        raise ValueError('Final test membership reconciliation failed')
    if len(ids)+counts['test_excluded_union']+counts['bad_image']!=ARCHIVE_TEST_COUNT:
        raise ValueError('Final test exclusions do not reconcile')
    if set(hashes)&reference_file or set(pixel_hashes)&reference_pixel:
        raise ValueError('Cross-split exact image repeat after filtering')
    identities = np.asarray(ids)
    features = np.concatenate(all_visual),np.concatenate(all_text)
    if any(not np.isfinite(array).all() for array in features):
        raise ValueError('Non-finite embedding')
    audit = dict(counts=dict(train=7244,val=1201,test=len(ids)),nominal_test=ARCHIVE_TEST_COUNT,filter=dict(counts),
                 archive_revision=ARCHIVE_REVISION,archive_full_sha256_not_recomputed=True,
                 test_zip_bytes=range_info['stop'],source_metadata_sha256=manifest['meta_hashes'],
                 frozen_train_val_sha256=lock_signature(cache,keep),lock_test_ids_sha256=sha('\n'.join(ids).encode()),
                 within_test_equal_pixel_groups=sum(n>1 for n in Counter(pixel_hashes).values()),
                 within_test_equal_pixel_rows=sum(n for n in Counter(pixel_hashes).values() if n>1),
                 retained_test_title_matches_train_or_val_rows=sum(title_overlap),title_contains_test=float(np.mean(title_matches)),
                 all_classes=len(set(classes)),clip_sha256=CLIP_SHA,bert_revision=REVISION,bert_sha256=BERT_SHA,
                 seconds=time.perf_counter()-started,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    actual = out/'features.npz'
    with actual.with_suffix('.partial').open('wb') as stream:
        np.savez(stream,image=features[0],text=features[1],ids=identities,labels=classes,
                 file_hashes=hashes,pixel_hashes=pixel_hashes,filter_summary=json.dumps(audit))
    actual.with_suffix('.partial').replace(actual)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit,ensure_ascii=False),flush=True)


def load_full_splits(cache, full_test):
    values, keep = frozen_reference(cache)
    train = keep & (values['splits']=='train')
    with np.load(full_test,allow_pickle=False) as archive:
        audit = json.loads(str(archive['filter_summary']))
        test = {field: archive[field] for field in ('image','text','ids','labels','pixel_hashes','file_hashes')}
    if lock_signature(values,keep)!=audit['frozen_train_val_sha256'] or sha('\n'.join(test['ids']).encode())!=audit['lock_test_ids_sha256']:
        raise ValueError('Frozen input provenance differs from full-test cache')
    references = set(values['ids'][keep & (values['splits']!='test')])
    if len(set(test['ids']))!=audit['counts']['test'] or references.intersection(test['ids']):
        raise ValueError('Train/dev/test ID consistency check failed')
    masks = {split: keep & (values['splits']==split) for split in ('train','val')}
    arrays = {split:[] for split in ('train','val','test')}
    for field in ('image','text'):
        features = values[field].astype(np.float32)
        mean = features[train].mean(0)
        scale = features[train].std(0).clip(min=1e-5)
        for split, selected in masks.items():
            arrays[split].append(torch.from_numpy(((features[selected]-mean)/scale).clip(-12,12)).cuda())
        arrays['test'].append(torch.from_numpy(((test[field].astype(np.float32)-mean)/scale).clip(-12,12)).cuda())
    result = {split:(tuple(arrays[split]),torch.from_numpy(values['labels'][mask]).cuda(),values['ids'][mask])
              for split,mask in masks.items()}
    result['test'] = (tuple(arrays['test']),torch.from_numpy(test['labels']).cuda(),test['ids'])
    return result,audit


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','frozen-cache','clip','bert','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--batch',type=int,default=64)
    freeze(parser.parse_args())

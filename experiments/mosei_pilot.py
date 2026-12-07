"""Matched-conditions CMU-MOSEI AWGN falsification pilot."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import re
import time

import numpy as np
import torch
from torch import nn


MODALITIES = ('text', 'vision', 'audio')
USES = 8
WIDTH = 2 * USES
SNRS = (-6, 0, 6, 12)
VARIANTS = ('full', 'mask', 'fill', 'gate', 'fill_aug')


class FeatureUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        raise pickle.UnpicklingError(f'Unexpected global: {module}.{name}')


def load_splits(root, limit, device):
    files = {split: root / f'{split}.pkl' for split in ('train', 'dev', 'test')}
    digests = {}
    raw = {}
    for split, path in files.items():
        with path.open('rb') as stream:
            digests[split] = hashlib.file_digest(stream, 'sha256').hexdigest()
            stream.seek(0)
            raw[split] = FeatureUnpickler(stream).load()
    ids = {split: [row[2] for row in rows] for split, rows in raw.items()}
    for names in ids.values():
        if len(set(names)) != len(names) or not all(re.fullmatch(r'.+\[\d+\]', name) for name in names):
            raise ValueError('Unexpected or duplicate clip IDs')
    video_sets = [set(name.rsplit('[', 1)[0] for name in names) for names in ids.values()]
    video_overlap = sum(len(left & right) for index, left in enumerate(video_sets) for right in video_sets[index + 1:])
    if video_overlap:
        raise ValueError(f'Non-disjoint video splits: {video_overlap}')
    rng = np.random.default_rng(428)
    if limit:
        raw = {split: [rows[index] for index in sorted(rng.choice(len(rows), min(len(rows), limit), replace=False))]
               for split, rows in raw.items()}
    count = Counter(word for row in raw['train'] for word in set(row[0][3]))
    ordered = sorted(count, key=lambda word: (-count[word], word))
    vocab = {word: index for index, word in enumerate(ordered[:2048])}
    idf = np.array([np.log((1 + len(raw['train'])) / (1 + count[word])) + 1 for word in vocab], dtype=np.float32)
    features = {}
    for split, rows in raw.items():
        texts = np.zeros((len(rows), len(vocab)), np.float32)
        for index, row in enumerate(rows):
            for word, occurrences in Counter(row[0][3]).items():
                if word in vocab:
                    texts[index, vocab[word]] = 1 + np.log(occurrences)
        texts *= idf
        texts /= np.maximum(np.linalg.norm(texts, axis=1, keepdims=True), 1e-6)
        vision, audio = [np.stack([np.where(np.isfinite(row[0][index]), row[0][index], 0).mean(axis=0)
                                  for row in rows]).astype(np.float32) for index in (1, 2)]
        targets = np.asarray([np.asarray(row[1]).item() for row in rows], dtype=np.float32)
        if not np.isfinite(targets).all() or abs(targets).max() > 3.001:
            raise ValueError('Unexpected sentiment labels')
        videos = np.asarray([row[2].rsplit('[', 1)[0] for row in rows])
        features[split] = ((texts, vision, audio), targets, videos)
    means = [arr.mean(axis=0) for arr in features['train'][0][1:]]
    scales = [arr.std(axis=0).clip(min=1e-5) for arr in features['train'][0][1:]]
    splits = {}
    for split, ((texts, vision, audio), targets, videos) in features.items():
        arrays = [texts * 16, ((vision - means[0]) / scales[0]).clip(-12, 12),
                  ((audio - means[1]) / scales[1]).clip(-12, 12)]
        splits[split] = (tuple(torch.tensor(arr, device=device) for arr in arrays),
                         torch.tensor(targets, device=device), videos)
    return splits, {'sha256': digests, 'video_overlap': video_overlap,
                    'original_counts': {split: len(names) for split, names in ids.items()},
                    'used_counts': {split: len(rows) for split, rows in raw.items()},
                    'video_counts': {split: len(set(item[2])) for split, item in splits.items()}}


def power_norm(latent):
    return latent / (2 * latent.square().mean(dim=-1, keepdim=True)).clamp_min(1e-12).sqrt()


def link(latent, snr_db, noise, pilot_noise):
    noise_var = torch.pow(10., -snr_db / 10)
    received = latent + noise * (noise_var / 2).sqrt().unsqueeze(-1)
    pilot_var = pilot_noise.square().mean(dim=-1) * noise_var
    return received, 1 / (1 + pilot_var)


def symbol_counts(mask, location):
    if location not in ('source', 'erasure'):
        raise ValueError('Unknown outage location')
    count = mask.sum(-1) if location == 'source' else torch.full_like(mask.sum(-1), mask.shape[-1])
    return count * (2 * USES)


class Codec(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, WIDTH)) for dim in dims)

    def forward(self, arrays):
        return power_norm(torch.stack([encoder(arr) for encoder, arr in zip(self.encoders, arrays)], dim=1))


class Completer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * (WIDTH + 1), 96), nn.GELU(), nn.Linear(96, 3 * WIDTH))

    def forward(self, received, mask):
        visible = torch.where(mask.unsqueeze(-1), received, 0.)
        return self.net(torch.cat((visible.flatten(1), mask.float()), 1)).reshape_as(received)


def task_input(received, mask, gain, variant, completer=None):
    visible = torch.where(mask.unsqueeze(-1), received, 0.)
    if variant == 'gate':
        visible = visible * gain.unsqueeze(-1)
    if variant in ('fill', 'fill_aug', 'insert'):
        visible = torch.where(mask.unsqueeze(-1), visible, completer(visible, mask))
    return torch.cat((visible.flatten(1), mask.float()), 1)


def head():
    return nn.Sequential(nn.Linear(3 * (WIDTH + 1), 64), nn.GELU(), nn.Linear(64, 1), nn.Flatten(0))


def conditions(size, device, generator, full=False):
    mask_codes = torch.tensor([3, 5, 6, 1, 2, 4, 7, 7], device=device)
    picked = mask_codes[torch.randint(len(mask_codes), (size,), device=device, generator=generator)]
    mask = ((picked[:, None] >> torch.arange(3, device=device)) & 1).bool()
    if full:
        mask = torch.ones_like(mask)
    snr = torch.randint(-6, 19, (size, 3), device=device, generator=generator).float()
    noise = torch.randn((size, 3, WIDTH), device=device, generator=generator)
    pilots = torch.randn(noise.shape, device=device, generator=generator)
    return mask, snr, noise, pilots


def batches(length, batch_size, device, rng):
    return torch.randperm(length, device=device, generator=rng).split(batch_size)


def train_models(splits, args, seed):
    train, labels, _ = splits['train']
    dev, dev_labels, _ = splits['dev']
    device = labels.device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1440)
    codec, bootstrap_head = Codec([arr.shape[1] for arr in train]).to(device), head().to(device)
    optimizer = torch.optim.AdamW(list(codec.parameters()) + list(bootstrap_head.parameters()), lr=.002)
    best = float('inf')
    dev_condition = conditions(len(dev_labels), device, torch.Generator(device=device).manual_seed(442))
    for _ in range(args.epochs):
        for indices in batches(len(labels), args.batch, device, rng):
            latent = codec([arr[indices] for arr in train])
            mask, snr, noise, pilots = conditions(len(indices), device, rng)
            rx, gain = link(latent, snr, noise, pilots)
            loss = nn.functional.smooth_l1_loss(bootstrap_head(task_input(rx, mask, gain, 'mask')), labels[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            mask, snr, noise, pilots = dev_condition
            rx, gain = link(codec(dev), snr, noise, pilots)
            score = nn.functional.l1_loss(bootstrap_head(task_input(rx, mask, gain, 'mask')), dev_labels).item()
            if score < best:
                best = score
                best_codec = {key: val.clone() for key, val in codec.state_dict().items()}
    codec.load_state_dict(best_codec)
    with torch.no_grad():
        train_latent, dev_latent = codec(train), codec(dev)
    completers = {}
    for kind in ('fill', 'fill_aug'):
        torch.manual_seed(seed + 10)
        rng = torch.Generator(device=device).manual_seed(seed + 529)
        model = Completer().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        for _ in range(args.epochs):
            for indices in batches(len(labels), args.batch, device, rng):
                latent = train_latent[indices]
                mask, snr, noise, pilots = conditions(len(indices), device, rng)
                visible = latent if kind == 'fill' else link(latent, snr, noise, pilots)[0]
                error = (model(visible, mask) - latent).square().mean(-1)
                loss = (error * ~mask).sum() / (~mask).sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        completers[kind] = model.eval().requires_grad_(False)
    heads = {}
    for kind in VARIANTS:
        torch.manual_seed(seed + 20)
        rng = torch.Generator(device=device).manual_seed(seed + 613)
        model = head().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
        best = float('inf')
        for _ in range(args.epochs):
            for indices in batches(len(labels), args.batch, device, rng):
                mask, snr, noise, pilots = conditions(len(indices), device, rng, full=kind == 'full')
                rx, gain = link(train_latent[indices], snr, noise, pilots)
                features = task_input(rx, mask, gain, kind, completers.get(kind))
                loss = nn.functional.smooth_l1_loss(model(features), labels[indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                mask, snr, noise, pilots = dev_condition
                if kind == 'full':
                    mask = torch.ones_like(mask)
                rx, gain = link(dev_latent, snr, noise, pilots)
                score = nn.functional.l1_loss(model(task_input(rx, mask, gain, kind, completers.get(kind))), dev_labels).item()
                if score < best:
                    best = score
                    best_head = {key: val.clone() for key, val in model.state_dict().items()}
        model.load_state_dict(best_head)
        heads[kind] = model.eval().requires_grad_(False)
    return codec.eval(), completers, heads


def metrics(predicted, targets):
    valid = targets != 0
    return {'acc2': (np.signbit(predicted[valid]) == np.signbit(targets[valid])).mean().item(),
            'mae': np.abs(predicted - targets).mean().item()}


def cluster_ci(differences, groups, seed, draws):
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(set(groups)))
    totals = np.bincount(inverse, weights=differences, minlength=len(counts))
    rng = np.random.default_rng(seed)
    selected = rng.integers(0, len(counts), size=(draws, len(counts)))
    scores = totals[selected].sum(1) / counts[selected].sum(1)
    return np.quantile(scores, [.025, .975]).tolist()


def cases():
    for family in ('asymmetric', 'dual_low', 'only_one'):
        for kept in ((0, 1), (0, 2), (1, 2)) if family != 'only_one' else ((0,), (1,), (2,)):
            targets = [(index,) for index in kept] if family == 'asymmetric' else [kept]
            for degraded in targets:
                for snr in SNRS:
                    yield family, kept, degraded, snr


@torch.no_grad()
def evaluate_models(test, models):
    arrays, labels, _ = test
    codec, completers, heads = models
    latent = codec(arrays)
    device = latent.device
    _, _, noise, pilots = conditions(len(labels), device, torch.Generator(device=device).manual_seed(3656))
    predictions = {}
    for case in cases():
        _, kept, degraded, snr = case
        mask = torch.zeros_like(labels[:, None].expand(-1, 3), dtype=torch.bool)
        mask[:, kept] = True
        db = torch.full((len(labels), 3), 12., device=device)
        db[:, degraded] = snr
        rx, gain = link(latent, db, noise, pilots)
        full_mask = torch.ones_like(mask)
        scores = {kind: heads[kind](task_input(rx, full_mask if kind == 'full' else mask, gain, kind,
                                               completers.get(kind))).cpu().numpy() for kind in VARIANTS}
        scores['insert'] = heads['mask'](task_input(rx, mask, gain, 'insert', completers['fill'])).cpu().numpy()
        for kind, model in completers.items():
            scores[kind + '_mse'] = (model(rx, mask) - latent).square()[~mask].mean().item()
            scores[kind + '_clean_mse'] = (model(latent, mask) - latent).square()[~mask].mean().item()
        predictions[case] = scores
    return predictions


def save_results(output, config, results, labels, videos, draws):
    rows = []
    predictions = {}
    for seed, cases_by_seed in results.items():
        for (family, kept, degraded, snr), scores in cases_by_seed.items():
            group = '+'.join(MODALITIES[index] for index in kept)
            degraded_names = '+'.join(MODALITIES[index] for index in degraded)
            for kind in (*VARIANTS, 'insert'):
                prediction = scores[kind]
                predictions[f'{seed}_{family}_{group}_{degraded_names}_{snr}_{kind}'] = prediction
                source = 2 * USES * (3 if kind == 'full' else len(kept))
                rows.append(dict(seed=seed, family=family, kept=group, degraded=degraded_names, snr=snr, method=kind,
                                 **metrics(prediction, labels), source_uses=source, erasure_uses=6 * USES,
                                 observed_uses=source, fill_mse=scores.get(kind + '_mse'),
                                 fill_clean_mse=scores.get(kind + '_clean_mse')))
    with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / 'predictions.npz', **predictions, labels=labels, videos=videos)
    valid = labels != 0
    summaries = []
    for family in ('asymmetric', 'dual_low', 'only_one'):
        for snr in SNRS:
            chosen = [(seed, case, scores) for seed, runs in results.items() for case, scores in runs.items()
                      if case[0] == family and case[-1] == snr]
            row = {'family': family, 'snr': snr}
            target_sign = np.signbit(labels[valid])
            for kind in (*VARIANTS, 'insert'):
                correct = np.stack([np.signbit(scores[kind][valid]) == target_sign for _, _, scores in chosen])
                errors = np.stack([abs(scores[kind] - labels) for _, _, scores in chosen])
                row[kind] = {'acc2': correct.mean().item(), 'mae': errors.mean().item()}
                grouped_acc = [np.mean([metrics(scores[kind], labels)['acc2'] for _, condition, scores in chosen
                                       if condition == case]) for case in dict.fromkeys(case for _, case, _ in chosen)]
                row[kind]['worst_case_acc2'] = float(min(grouped_acc))
                if kind != 'mask':
                    baseline_correct = np.stack([np.signbit(scores['mask'][valid]) == target_sign for _, _, scores in chosen])
                    baseline_errors = np.stack([abs(scores['mask'] - labels) for _, _, scores in chosen])
                    acc_delta = (correct.astype(float) - baseline_correct).mean(0)
                    mae_delta = (errors - baseline_errors).mean(0)
                    row[kind].update(acc_delta=float(acc_delta.mean()), mae_delta=float(mae_delta.mean()),
                                     acc_ci=cluster_ci(acc_delta, videos[valid], 928, draws),
                                     mae_ci=cluster_ci(mae_delta, videos, 994, draws),
                                     seed_acc_deltas=[float((correct.astype(float) - baseline_correct)[
                                         [index for index, entry in enumerate(chosen) if entry[0] == seed]].mean())
                                         for seed in results])
                if kind in ('fill', 'fill_aug'):
                    row[kind].update(fill_mse=float(np.mean([scores[kind + '_mse'] for _, _, scores in chosen])),
                                     fill_clean_mse=float(np.mean([scores[kind + '_clean_mse'] for _, _, scores in chosen])))
            summaries.append(row)
    (output / 'summary.json').write_text(json.dumps({'config': config, 'groups': summaries}, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--draws', type=int, default=2000)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.draws) <= 0 or args.limit < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('epochs/batch/draws must be positive; seeds must be unique')
    torch.set_num_threads(4)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    splits, provenance = load_splits(args.data, args.limit, args.device)
    print(provenance, flush=True)
    config = dict(provenance, epochs=args.epochs, batch=args.batch, seeds=args.seeds, device=args.device,
                  torch=torch.__version__, data_uses=USES, pilot_uses=USES, draws=args.draws)
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    results = {}
    for seed in args.seeds:
        models = train_models(splits, args, seed)
        results[seed] = evaluate_models(splits['test'], models)
        print(f'Seed {seed} evaluated {len(results[seed])} scenarios at {time.perf_counter() - started:.1f}s', flush=True)
    _, labels, videos = splits['test']
    if args.device == 'cuda':
        config.update(cuda_device=torch.cuda.get_device_name(), peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    config['runtime_seconds_before_summary'] = time.perf_counter() - started
    save_results(args.output, config, results, labels.cpu().numpy(), videos, args.draws)
    print(f'Completed: {args.output}', flush=True)


if __name__ == '__main__':
    main()

"""Run the locked UPMC Food-101 AWGN and Rayleigh experiment grid."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import food101_rayleigh as rayleigh
from experiments.food101_pareto import AllocationCodec, audit_signal, nondominated
from experiments.mmimdb_d import Codec, OUTAGES, SEEDS, SNRS, USES, add_noise, masks, mlp, sweep
from experiments.upmc_food101 import outage_losses


CHANNELS = ('AWGN', 'Rayleigh')
BOOT_DRAWS = 2000
BOOT_SEED = 71243
VALIDATION_NOISE_SEED = 812
TEST_NOISE_SEED = 963
TEST_DRAWS = 3
EPOCHS = 16
SUMMARY_COLUMNS = ('channel', 'ratio', 'method', 'none', 'image', 'text', 'average_erasure', 'worst_erasure')
METRICS_COLUMNS = ('channel', 'ratio', 'method', 'outage', 'snr', 'top1')
FIT_COLUMNS = ('channel', 'ratio', 'method', 'seed', 'outage_loss', 'epoch', 'dev_loss', 'parameters',
               'tested_samples', 'total_complex_symbols', 'target_total_energy', 'local_complex_symbols',
               'extra_complex_symbols', 'link_extra_fraction', 'total_extra_fraction', 'total_energy_max_error',
               'link_energy_max_error', 'segment_energy_max_error')
CI_COLUMNS = ('comparison', 'channel', 'ratio', 'method', 'baseline_ratio', 'baseline', 'outage',
              'delta_pp', 'ci95_low_pp', 'ci95_high_pp', 'bootstrap_draws', 'unit')
AREAS = (*OUTAGES, 'average_erasure', 'worst_erasure')


@dataclass(frozen=True)
class Point:
    channel: str
    method: str
    extra: int

    @property
    def ratio(self):
        return f'{USES - self.extra}+{self.extra}'

    @property
    def key(self):
        return f'{self.channel.lower()}_{USES - self.extra}_{self.extra}_{self.method}'

    def columns(self):
        return dict(channel=self.channel, ratio=self.ratio, method=self.method)


def experiment_grid():
    grid = []
    for channel in CHANNELS:
        grid.append(Point(channel, 'mask', 0))
        for extra in ((1, 2, 3, 4) if channel == 'AWGN' else (2, 4)):
            methods = ['single', 'symmetric', 'targeted']
            if extra in (2, 4):
                methods.append('joint')
                if channel == 'AWGN':
                    methods.append('joint_matched')
            grid.extend(Point(channel, method, extra) for method in methods)
    return tuple(grid)


class SharedAllocationCodec(Codec):
    def __init__(self, dims, classes, extra):
        nn.Module.__init__(self)
        self.method = 'joint'
        self.extra = (extra, extra)
        self.image_stem, self.text_stem = (mlp(dim, 128, 96) for dim in dims)
        self.local = nn.ModuleList(nn.Linear(96, 2 * (USES - extra)) for _ in self.extra)
        self.evidence = mlp(192, 36, 2 * extra)
        self.decoder = mlp(4 * USES + 2, 128, classes)


def build_codec(dims, classes, method, extra):
    if method in ('joint', 'joint_matched'):
        if extra == 2:
            return Codec(dims, classes, 'joint')
        if extra == 4:
            return SharedAllocationCodec(dims, classes, extra)
        raise ValueError(f'Unexpected shared summary ratio: {extra}')
    return AllocationCodec(dims, classes, method, extra)


def apply_channel(signal, snr, generator, channel):
    if channel == 'AWGN':
        noise = torch.randn(signal.shape, device=signal.device, dtype=signal.dtype, generator=generator)
        return add_noise(signal, snr, noise)
    if channel == 'Rayleigh':
        return rayleigh.flat_fading(signal, snr, *rayleigh.draw(signal, generator))
    raise ValueError(f'Unexpected channel: {channel}')


@torch.no_grad()
def predict(model, features, channel, seed, draws, batch_size=8192):
    """Keep the original draw order/shapes; stream receiver argmax, not test logits."""
    signal = model.transmit(*features)
    audit = audit_signal(signal, model.extra)
    device = signal.device
    generator = torch.Generator(device=device).manual_seed(seed)
    result = np.empty((len(OUTAGES), len(SNRS), draws, len(signal)), dtype=np.uint8)
    for trial in range(draws):
        if channel == 'AWGN':
            noise = torch.randn(signal.shape, device=device, dtype=signal.dtype, generator=generator)
        elif channel == 'Rayleigh':
            noise, fading = rayleigh.draw(signal, generator)
        else:
            raise ValueError(f'Unexpected channel: {channel}')
        for snr_index, snr in enumerate(SNRS):
            levels = torch.full((len(signal),), snr, device=device)
            noisy = (add_noise(signal, levels, noise) if channel == 'AWGN'
                     else rayleigh.flat_fading(signal, levels, noise, fading))
            for offset in range(0, len(signal), batch_size):
                batch = noisy[offset:offset + batch_size]
                for area in range(len(OUTAGES)):
                    present = masks(torch.full((len(batch),), area, device=device))
                    prediction = model.receive(batch, present).argmax(-1).to(torch.uint8).cpu().numpy()
                    result[area, snr_index, trial, offset:offset + len(batch)] = prediction
    return result, audit


def fit(splits, point, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    train, train_labels, _ = splits['train']
    validation, validation_labels, _ = splits['val']
    test, _, _ = splits['test']
    device = train_labels.device
    matched = point.method in ('targeted', 'joint_matched')
    model = build_codec(tuple(array.shape[-1] for array in train), 101, point.method, point.extra).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    generator = torch.Generator(device=device).manual_seed(seed + 2490)
    dev_sweep = sweep if point.channel == 'AWGN' else rayleigh.sweep
    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(train_labels), device=device, generator=generator).split(256):
            signal = model.transmit(*(array[indices] for array in train))
            snr = torch.empty(len(indices), device=device).uniform_(-6., 12., generator=generator)
            if point.channel == 'AWGN':
                noisy = apply_channel(signal, snr, generator, point.channel)
                codes = torch.randint(len(OUTAGES), (len(indices),), device=device, generator=generator)
            else:
                noise, fading = rayleigh.draw(signal, generator)
                codes = torch.randint(len(OUTAGES), (len(indices),), device=device, generator=generator)
                noisy = rayleigh.flat_fading(signal, snr, noise, fading)
            targets = train_labels[indices]
            loss = (outage_losses(model, noisy, targets).mean() if matched else
                    F.cross_entropy(model.receive(noisy, masks(codes)), targets))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits, _ = dev_sweep(model, validation, VALIDATION_NOISE_SEED, 1)
            labels = validation_labels.cpu().expand(logits.shape[:-1]).reshape(-1)
            loss = F.cross_entropy(logits.reshape(-1, 101), labels).item()
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch + 1
            best = {name: value.clone() for name, value in model.state_dict().items()}
    if not np.isfinite(best_loss):
        raise ValueError(f'No finite validation loss for {point}, seed {seed}')
    model.load_state_dict(best)
    predicted, energy = predict(model, test, point.channel, TEST_NOISE_SEED, TEST_DRAWS)
    return predicted, dict(point.columns(), seed=seed, outage_loss='all_three_mean' if matched else 'one_uniformly_sampled',
                           epoch=best_epoch, dev_loss=best_loss, parameters=sum(param.numel() for param in model.parameters()),
                           **energy)


def validate_splits(splits):
    counts, identities = {}, []
    for name in ('train', 'val', 'test'):
        features, labels, ids = splits[name]
        if len(features) != 2 or labels.ndim != 1 or not len(labels) or len(ids) != len(labels):
            raise ValueError(f'Mismatched split dimensions: {name}')
        if any(feature.ndim != 2 or len(feature) != len(labels) or feature.device != labels.device for feature in features):
            raise ValueError(f'Mismatched feature dimensions/devices: {name}')
        if not all(torch.isfinite(feature).all().item() for feature in features):
            raise ValueError(f'Non-finite cached features: {name}')
        if labels.dtype != torch.long or (labels.min().item(), labels.max().item()) != (0, 100):
            if labels.dtype != torch.long or labels.min().item() < 0 or labels.max().item() > 100:
                raise ValueError(f'Invalid class labels: {name}')
        identities.extend(str(identity) for identity in ids)
        counts[name] = len(labels)
    if len(identities) != len(set(identities)):
        raise ValueError('Found duplicate IDs within or across splits')
    return counts


def area_scores(scores):
    return np.concatenate((scores, scores[..., 1:].mean(axis=-1, keepdims=True),
                           scores[..., 1:].min(axis=-1, keepdims=True)), axis=-1)


def bootstrap_areas(per_sample, clusters, draws, chunk=64):
    """Sample image clusters together across models, seeds, SNRs, and outage scenarios."""
    _, inverse = np.unique(clusters, return_inverse=True)
    counts = np.bincount(inverse)
    values = per_sample.reshape(len(inverse), -1)
    totals = np.zeros((len(counts), values.shape[1]), dtype=np.float64)
    np.add.at(totals, inverse, values)
    rng = np.random.default_rng(BOOT_SEED)
    sampled = np.empty((draws, values.shape[1]), dtype=np.float64)
    for start in range(0, draws, chunk):
        last = min(start + chunk, draws)
        indices = rng.integers(len(counts), size=(last - start, len(counts)), dtype=np.int32)
        weights = np.stack([np.bincount(row, minlength=len(counts)) for row in indices]).astype(np.float64)
        sampled[start:last] = (weights @ totals) / (weights @ counts)[:, None]
    return area_scores(sampled.reshape(draws, *per_sample.shape[1:]))


def comparison_plan(points):
    for point in points:
        if point.method == 'targeted':
            for name in ('single', 'symmetric', 'joint', 'mask'):
                baseline = Point(point.channel, name, 0 if name == 'mask' else point.extra)
                if baseline in points:
                    yield 'same_ratio' if name != 'mask' else 'mask_anchor', point, baseline
        if point.method in ('single', 'symmetric'):
            baseline = Point(point.channel, 'mask', 0)
            if baseline in points:
                yield 'repetition_vs_mask', point, baseline
        if point.channel == 'AWGN' and point.extra in (2, 4) and point.method in ('joint_matched', 'targeted'):
            baseline = Point('AWGN', 'joint' if point.method == 'joint_matched' else 'joint_matched', point.extra)
            if baseline in points:
                yield 'ablation', point, baseline
    selected = Point('AWGN', 'targeted', 4)
    if selected in points:
        for baseline in points:
            if baseline.channel == 'AWGN' and baseline != selected:
                yield 'selected_4+4_vs_grid', selected, baseline


def measurements(predictions, labels, clusters=None, draws=BOOT_DRAWS):
    points = tuple(predictions)
    clusters = np.arange(len(labels)) if clusters is None else np.asarray(clusters)
    if clusters.shape != labels.shape:
        raise ValueError('Require exactly one bootstrap cluster per test label')
    metrics, sample_parts = [], []
    shape = (len(SEEDS), len(OUTAGES), len(SNRS), TEST_DRAWS, len(labels))
    for point in points:
        if predictions[point].shape != shape:
            raise ValueError(f'Prediction shape differs from protocol: {point}')
        correct = predictions[point] == labels
        sample_parts.append(correct.mean(axis=(0, 2, 3)).T)
        cells = correct.mean(axis=(0, 3, 4))
        metrics.extend(dict(point.columns(), outage=outage, snr=snr, top1=float(cells[area, index]))
                       for area, outage in enumerate(OUTAGES) for index, snr in enumerate(SNRS))
    samples = np.stack(sample_parts, axis=1)
    point_scores = area_scores(samples.mean(axis=0))
    summary = [dict(point.columns(), **dict(zip(AREAS, map(float, point_scores[index]), strict=True)))
               for index, point in enumerate(points)]
    plan = list(comparison_plan(points))
    if not plan:
        return summary, metrics, []
    indexed = {point: index for index, point in enumerate(points)}
    bootstrap = bootstrap_areas(samples, clusters, draws)
    intervals = []
    for comparison, point, baseline in plan:
        current, reference = indexed[point], indexed[baseline]
        delta = 100 * (point_scores[current] - point_scores[reference])
        bounds = 100 * np.quantile(bootstrap[:, current] - bootstrap[:, reference], [.025, .975], axis=0)
        for area, name in enumerate(AREAS):
            intervals.append(dict(comparison=comparison, **point.columns(), baseline_ratio=baseline.ratio,
                                  baseline=baseline.method, outage=name, delta_pp=float(delta[area]),
                                  ci95_low_pp=float(bounds[0, area]), ci95_high_pp=float(bounds[1, area]),
                                  bootstrap_draws=draws, unit='decoded_image_pixel_hash'))
    return summary, metrics, intervals


def atomic_csv(path, columns, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_tables(output, predictions, labels, clusters, draws):
    summary, metrics, intervals = measurements(predictions, labels, clusters, draws)
    atomic_csv(output/'summary.csv', SUMMARY_COLUMNS, summary)
    atomic_csv(output/'metrics.csv', METRICS_COLUMNS, metrics)
    atomic_csv(output/'paired_ci.csv', CI_COLUMNS, intervals)
    return summary


def run(splits, data_audit, output, local, *, clusters=None, points=None, epochs=EPOCHS, draws=BOOT_DRAWS):
    start = time.perf_counter()
    torch.set_num_threads(4)
    counts = validate_splits(splits)
    labels, ids = splits['test'][1].cpu().numpy().astype(np.uint8), np.asarray(splits['test'][2], dtype=str)
    clusters = ids if clusters is None else np.asarray(clusters, dtype=str)
    if clusters.shape != ids.shape or not np.char.str_len(clusters).all():
        raise ValueError('Require nonempty bootstrap image-hash clusters aligned to test IDs')
    points = experiment_grid() if points is None else tuple(points)
    if (not points or len(set(points)) != len(points) or epochs < 1 or draws < 2
            or any(point not in experiment_grid() for point in points)):
        raise ValueError('Invalid experiment grid, epochs, or bootstrap draws')
    output.mkdir(parents=True, exist_ok=False)
    local.mkdir(parents=True, exist_ok=False)
    on_cuda = splits['test'][1].is_cuda
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    predictions, records = {}, []
    for point in points:
        fits = []
        for seed in SEEDS:
            predicted, record = fit(splits, point, seed, epochs)
            fits.append(predicted)
            records.append(record)
            print(f'{point.channel}: {point.ratio} {point.method} seed={seed} epoch={record["epoch"]} '
                  f'energy_err={record["total_energy_max_error"]:.3g}', flush=True)
        predictions[point] = np.stack(fits)
        np.save(local/f'{point.key}.npy', predictions[point], allow_pickle=False)
    summary = save_tables(output, predictions, labels, clusters, draws)
    atomic_csv(output/'budget_audit.csv', FIT_COLUMNS, records)
    pareto = [row for row in summary if row['channel'] == 'AWGN' and row['method'] in ('mask', 'single', 'symmetric', 'targeted')]
    front = {name: [row for row, keep in zip(pareto, nondominated([(row['none'], row[name]) for row in pareto])) if keep]
             for name in ('average_erasure', 'worst_erasure')}
    np.savez_compressed(local/'predictions.npz', ids=ids, labels=labels, pixel_hashes=clusters,
                        **{point.key: value for point, value in predictions.items()})
    audit = dict(status='complete', dataset=data_audit, counts=counts, seeds=SEEDS, snrs=SNRS, outages=OUTAGES,
                 epochs=epochs, test_draws=TEST_DRAWS, validation_noise_seed=VALIDATION_NOISE_SEED,
                 test_noise_seed=TEST_NOISE_SEED, transmitted_complex_symbols=2 * USES,
                 transmitted_total_energy=2 * USES, validation_only_checkpoint_selection=True,
                 common_random_numbers='Same test rows, outage masks, full-waveform noise draws across points and training seeds; '
                                       'in Rayleigh, common matched block-fade draws too. Same draw reused across SNRs/outages.',
                 rayleigh='Independent per-example per-link h~CN(0,1), constant across its 8 complex symbols; '
                          'SNR refers to mean received SNR before fading, unit power; perfect receiver CSI, '
                          'scalar LMMSE, no transmitter CSI, no pilots; models retrained per channel.',
                 bootstrap=dict(draws=draws, seed=BOOT_SEED, clusters=len(np.unique(clusters)),
                                unit='decoded image pixel hash', worst='Recomputed minimum of the two group scores per method per draw',
                                caveat='Matched pixel-cluster percentile intervals, conditional on the trained seeds and channel draws; '
                                       'pointwise and unadjusted for multiplicity or model/ratio selection. Full test overlaps pilot.'),
                 pareto_point_estimates=front, fits=records, peak_reserved_mib=(torch.cuda.max_memory_reserved()/2**20 if on_cuda else None),
                 wall_seconds=time.perf_counter()-start)
    temporary = output/'audit.tmp'
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(output/'audit.json')
    print(f'Complete: {len(points)} points / {len(records)} fits / {counts["test"]} test rows', flush=True)


def validate_protocol(counts, audited_counts, widths):
    if counts != audited_counts or counts['train'] != 7244 or counts['val'] != 1201 or not 22000 <= counts['test'] <= 22716:
        raise ValueError(f'Split not frozen to registered protocol: {counts}')
    if widths != (512, 512):
        raise ValueError('Expected CLIP ViT-B/32 + BERT-small feature widths 512 + 512')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('frozen-cache', 'full-test', 'output', 'local'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    from experiments.food101_full_test import load_full_splits

    if args.output.resolve() == args.local.resolve() or args.output.resolve() in args.local.resolve().parents:
        parser.error('Local IDs/predictions must be outside the public results directory')
    if not torch.cuda.is_available():
        parser.error('The frozen full-test loader and registered run require CUDA')
    with args.full_test.open('rb') as stream:
        fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()
    splits, audit = load_full_splits(args.frozen_cache, args.full_test)
    validate_protocol(validate_splits(splits), audit['counts'], tuple(feature.shape[-1] for feature in splits['test'][0]))
    with np.load(args.full_test, allow_pickle=False) as data:
        order = {str(identity): index for index, identity in enumerate(data['ids'])}
        ids = [str(identity) for identity in splits['test'][2]]
        if len(order) != len(ids) or order.keys() != set(ids):
            raise ValueError('Full-test ID mismatch')
        clusters = data['pixel_hashes'][[order[identity] for identity in ids]]
    run(splits, dict(audit, full_test_feature_sha256=fingerprint), args.output, args.local, clusters=clusters)


if __name__ == '__main__':
    main()

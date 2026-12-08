'''Sweep per-link local/extra AWGN allocations on the frozen UPMC Food-101 cache.'''

import argparse
import csv
import json
from pathlib import Path
from types import FunctionType

import numpy as np
import torch
from torch import nn

from experiments import upmc_food101 as food
from experiments.mmimdb_d import Codec, OUTAGES, SEEDS, SNRS, USES, mlp, sweep


ANCHORS = (('mask', 0), ('single', 2), ('symmetric', 2), ('targeted', 2))


def grid():
    return ANCHORS + tuple((method, extra) for extra in (1, 3, 4) for method in ('single', 'symmetric', 'targeted'))


class AllocationCodec(Codec):
    def __init__(self, dims, classes, method, extra):
        if (method, extra) not in grid():
            raise ValueError(f'Unsupported allocation: {method}, {extra}')
        if (method, extra) in ANCHORS:
            super().__init__(dims, classes, method)
            return
        nn.Module.__init__(self)
        self.method = method
        self.extra = (extra, 0 if method == 'single' else extra)
        self.image_stem, self.text_stem = (mlp(dim, 128, 96) for dim in dims)
        self.local = nn.ModuleList(nn.Linear(96, 2 * (USES - count)) for count in self.extra)
        if method == 'single':
            self.evidence = mlp(96, 36, extra * 2)
        elif method == 'symmetric':
            self.evidence = nn.ModuleList(mlp(96, 36, extra * 2) for _ in range(2))
        else:
            self.evidence = nn.ModuleList(mlp(192, 18, extra * 2) for _ in range(2))
        self.decoder = mlp(4 * USES + 2, 128, classes)


def audit_signal(signal, extra):
    '''Check every sample before channel corruption or erasure.'''
    if signal.ndim != 3 or signal.shape[1:] != (2, 2 * USES) or not len(signal):
        raise ValueError(f'Unexpected waveform shape: {signal.shape}')
    if len(extra) != 2 or any(count not in range(5) for count in extra):
        raise ValueError(f'Invalid extra slot allocation: {extra}')
    squared = signal.square()
    link = squared.sum(-1)
    errors = []
    for idx, count in enumerate(extra):
        split = 2 * (USES - count)
        errors += [(squared[:, idx, :split].sum(-1) - (USES - count)).abs(),
                   (squared[:, idx, split:].sum(-1) - count).abs()]
    report = dict(
        tested_samples=len(signal), total_complex_symbols=signal.shape[1] * signal.shape[2] // 2,
        target_total_energy=2 * USES, local_complex_symbols=[USES - count for count in extra],
        extra_complex_symbols=list(extra), link_extra_fraction=[count / USES for count in extra],
        total_extra_fraction=sum(extra) / (2 * USES),
        total_energy_max_error=(link.sum(-1) - 2 * USES).abs().max().item(),
        link_energy_max_error=(link - USES).abs().max().item(),
        segment_energy_max_error=torch.stack(errors).max().item(),
    )
    if not all(0 <= value <= 1e-5 for key, value in report.items() if key.endswith('_max_error')):
        raise ValueError(f'Per-sample transmit energy check failed: {report}')
    return report


def fit(splits, method, seed, extra):
    '''Run the unchanged Food-101 trainer with private codec/sweep bindings.'''
    audits = []

    def new_codec(dims, classes, codec_method):
        return AllocationCodec(dims, classes, codec_method, extra)

    @torch.no_grad()
    def audited_sweep(model, features, noise_seed, draws):
        evaluation = sweep(model, features, noise_seed, draws)
        if draws == 3:
            audits.append(audit_signal(model.transmit(*features), model.extra))
        return evaluation

    original = food.fit
    bindings = dict(original.__globals__, Codec=new_codec, sweep=audited_sweep)
    trainer = FunctionType(original.__code__, bindings, original.__name__, original.__defaults__, original.__closure__)
    predicted, record = trainer(splits, method, seed)
    audit, = audits
    return predicted, dict(record, **audit)


def result_metrics(correct):
    metrics = {name: float(correct[:, index].mean()) for index, name in enumerate(OUTAGES)}
    worst = min(OUTAGES[1:], key=metrics.__getitem__)
    return dict(metrics, average_erasure=float(correct[:, 1:].mean()),
                worst_erasure=metrics[worst], worst_erasure_group=worst)


def nondominated(points):
    '''Two maximization coordinates, with identical points retained.'''
    return [not any(other_normal >= normal and other_robust >= robust
                    and (other_normal > normal or other_robust > robust)
                    for other_normal, other_robust in points)
            for normal, robust in points]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment(args):
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    splits, dataset_audit = food.load_features(args.cache, 'text')
    labels = splits['test'][1].cpu().numpy()
    identities = splits['test'][2]
    with np.load(args.reference, allow_pickle=False) as archive:
        np.testing.assert_array_equal(identities, archive['ids'])
        np.testing.assert_array_equal(labels, archive['labels'])
        anchor_arrays = {method: archive[method] for method, _ in ANCHORS}
    args.output.mkdir(parents=True, exist_ok=False)
    args.results.mkdir(parents=True, exist_ok=True)
    summaries, granular, audits, anchors, correctness = [], [], [], {}, {}
    for method, extra in grid():
        variant = f'{method}_{extra}'
        counts = (extra, 0 if method == 'single' else extra)
        design = dict(variant=variant, method=method, allocation=f'{USES - extra}+{extra}',
                      image_local=USES - counts[0], image_extra=counts[0],
                      text_local=USES - counts[1], text_extra=counts[1],
                      image_extra_fraction=counts[0] / USES, text_extra_fraction=counts[1] / USES,
                      total_extra_fraction=sum(counts) / (2 * USES))
        results = []
        for seed in SEEDS:
            prediction, audit = fit(splits, method, seed, extra)
            results.append(prediction == labels)
            audits.append(dict(variant=variant, **audit))
            print(f'{variant}, seed {seed} finished', flush=True)
        correct = correctness[variant] = np.stack(results)
        if (method, extra) in ANCHORS:
            np.testing.assert_array_equal(correct, anchor_arrays[method], err_msg=f'Anchor mismatch for {variant}')
            anchors[variant] = True
        for seed_idx, seed in enumerate(SEEDS):
            for outage_idx, outage in enumerate(OUTAGES):
                for snr_idx, snr in enumerate(SNRS):
                    condition = correct[seed_idx, outage_idx, snr_idx]
                    granular.append(dict(**design, seed=seed, outage=outage, snr_db=snr,
                                         correct=int(condition.sum()), trials=condition.size, top1=float(condition.mean())))
        summaries.append(dict(**design, **result_metrics(correct)))

    for metric in ('average_erasure', 'worst_erasure'):
        flags = nondominated([(row['none'], row[metric]) for row in summaries])
        for row, flag in zip(summaries, flags, strict=True):
            row[f'pareto_normal_vs_{metric}'] = flag
    summaries.sort(key=lambda row: (row['image_extra'], row['method']))
    np.savez_compressed(args.output / 'correct.npz', ids=identities, labels=labels, **correctness)
    write_csv(args.results / 'summary.csv', summaries)
    write_csv(args.results / 'by_seed_snr.csv', granular)
    metadata = dict(dataset=dataset_audit, cache=str(args.cache), reference=str(args.reference),
                    anchor_correctness_bitwise=anchors, seeds=SEEDS, snrs_db=SNRS, outages=OUTAGES,
                    noise_draws=3, validation_seed=812, test_seed=963,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, fits=audits)
    (args.results / 'audit.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('cache', 'reference', 'output', 'results'):
        parser.add_argument(f'--{arg}', type=Path, required=True)
    experiment(parser.parse_args())

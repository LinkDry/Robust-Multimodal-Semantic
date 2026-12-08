"""Matched UPMC Food-101 two-link flat block-Rayleigh experiment."""

import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.mmimdb_d import Codec, METHODS, OUTAGES, SEEDS, SNRS, USES, masks
from experiments.mosei_pilot import cluster_ci
from experiments.upmc_food101 import load_features, outage_losses, paired_link_contrasts


METHODS_RAYLEIGH = (*METHODS, 'targeted')
DRAWS = 3
BOOTSTRAP_DRAWS = 2000


def flat_fading(signal, snr, standard_noise, fading):
    """Apply y=h x+n, then scalar LMMSE using unit complex symbol power."""
    shape = (*signal.shape[:-1], -1, 2)
    symbol = torch.view_as_complex(signal.reshape(shape).contiguous())
    noise = torch.view_as_complex(standard_noise.reshape(shape).contiguous())
    coeff = torch.view_as_complex(fading.contiguous()).unsqueeze(-1)
    variance = (10. ** (-snr / 10))[:, None, None]
    received = coeff * symbol + (variance / 2).sqrt() * noise
    equalized = coeff.conj() * received / (coeff.abs().square() + variance)
    return torch.view_as_real(equalized).flatten(-2)


def draw(signal, generator):
    noise = torch.randn(signal.shape, device=signal.device, dtype=signal.dtype, generator=generator)
    fading = torch.randn((*signal.shape[:2], 2), device=signal.device, dtype=signal.dtype,
                         generator=generator) / math.sqrt(2)
    return noise, fading


def matched_draws(signal, seed):
    return draw(signal, torch.Generator(device=signal.device).manual_seed(seed))


@torch.no_grad()
def sweep(model, features, seed, draws):
    signal = model.transmit(*features)
    device = signal.device
    generator = torch.Generator(device=device).manual_seed(seed)
    logits = torch.empty((len(OUTAGES), len(SNRS), draws, len(signal), model.decoder[-1].out_features))
    for trial in range(draws):
        noise, fading = draw(signal, generator)
        for snr_idx, snr in enumerate(SNRS):
            equalized = flat_fading(signal, torch.full((len(signal),), snr, device=device), noise, fading)
            for area in range(len(OUTAGES)):
                present = masks(torch.full((len(signal),), area, device=device))
                logits[area, snr_idx, trial] = model.receive(equalized, present).cpu()
    error = (signal.square().sum(-1) - USES).abs().max().item()
    return logits, error


def fit(splits, method, seed):
    torch.manual_seed(seed)
    train, target, _ = splits['train']
    validation, validation_target, _ = splits['val']
    test, _, _ = splits['test']
    model = Codec(tuple(array.shape[-1] for array in train), 101, method).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    rng = torch.Generator(device='cuda').manual_seed(seed + 2490)
    best_loss = float('inf')
    for epoch in range(16):
        model.train()
        for indices in torch.randperm(len(target), device='cuda', generator=rng).split(256):
            signal = model.transmit(*(array[indices] for array in train))
            snr = torch.empty(len(indices), device='cuda').uniform_(-6., 12., generator=rng)
            noise, fading = draw(signal, rng)
            codes = torch.randint(len(OUTAGES), (len(indices),), device='cuda', generator=rng)
            equalized = flat_fading(signal, snr, noise, fading)
            if method == 'targeted':
                loss = outage_losses(model, equalized, target[indices]).mean()
            else:
                loss = F.cross_entropy(model.receive(equalized, masks(codes)), target[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            preds, _ = sweep(model, validation, 812, 1)
            dev_labels = validation_target.cpu().expand(preds.shape[:-1]).reshape(-1)
            loss = F.cross_entropy(preds.reshape(-1, 101), dev_labels).item()
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch + 1
                best_state = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    logits, error = sweep(model, test, 963, DRAWS)
    return logits.argmax(-1).numpy(), dict(seed=seed, method=method, epoch=best_epoch,
                                            dev_loss=best_loss, energy_error=error)


def run(cache, output, local):
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=False)
    local.mkdir(parents=True, exist_ok=False)
    splits, audit = load_features(cache, 'text')
    labels = splits['test'][1].cpu().numpy()
    ids = splits['test'][2]
    correct, fits, rows = {}, [], []
    for method in METHODS_RAYLEIGH:
        repetitions = []
        for seed in SEEDS:
            preds, details = fit(splits, method, seed)
            repetitions.append(preds == labels)
            fits.append(details)
        correct[method] = np.stack(repetitions)
        for area, outage in enumerate(OUTAGES):
            for snr_idx, snr in enumerate(SNRS):
                rows.append(dict(method=method, outage=outage, snr=snr,
                                 top1=float(correct[method][:, area, snr_idx].mean())))
        print(f'Finished {method} in {time.perf_counter()-start:.1f}s', flush=True)
    assert max(item['energy_error'] for item in fits) < 1e-5
    contrasts = paired_link_contrasts(correct, ids, reference='targeted', baselines=METHODS)
    estimates = {}
    for method, array in correct.items():
        estimates[method] = {}
        groups = {name: array[:, index:index+1] for index, name in enumerate(OUTAGES)}
        groups['average_erasure'] = array[:, 1:]
        for name, group in groups.items():
            values = group.mean(axis=(0, 1, 2, 3))
            estimates[method][name] = {
                'top1': float(values.mean()), 'ci95': cluster_ci(values, ids, seed=71243, draws=BOOTSTRAP_DRAWS),
            }
    summary = dict(channel='independent complex flat block Rayleigh per sample/link',
                   fading='CN(0,1), constant over all 8 complex symbols on each link',
                   noise='CN(0,N0), independent per symbol/link; nominal Es/N0 with Es=1',
                   receiver='ideal Rx CSI, unit-power scalar linear MMSE; no side information to task head',
                   training='channel-specific retraining; reference loss schedules unchanged',
                   seeds=SEEDS, snrs=SNRS, outages=OUTAGES, noise_draws=DRAWS, bootstrap_draws=BOOTSTRAP_DRAWS,
                   used_complex_symbols=2*USES, total_energy=2*USES, test_count=len(labels), audit=audit,
                   fits=fits, estimates=estimates, paired_contrasts=contrasts,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   runtime_seconds=time.perf_counter()-start)
    with (output/'sweep.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    np.savez_compressed(local/'predictions.npz', ids=ids, labels=labels, **correct)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'output', 'local'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    run(args.cache, args.output, args.local)

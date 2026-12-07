"""CMU-MOSEI whole-link erasure pilot with a fixed symbol and energy budget."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.mosei_pilot import MODALITIES, load_splits


USES = 8
WIDTH = 2 * USES
SUMMARY_USES = 2
METHODS = ('mask', 'text_repeat', 'joint')
OUTAGES = ('none',) + MODALITIES
SNRS = (-6, 0, 6, 12)
CONTRASTS = (('joint', 'mask'), ('joint', 'text_repeat'), ('text_repeat', 'mask'))


def load_data(root, limit, device, bert_cache=None):
    if bert_cache is not None and limit:
        raise ValueError('The BERT cache requires full data; do not supply --limit')
    splits, provenance = load_splits(root, limit, device)
    if bert_cache is not None:
        from experiments.bert_text_cache import replace_text
        return replace_text(splits, provenance, bert_cache)
    return splits, provenance


def normalize_links(tx, energy=USES):
    norm = torch.linalg.vector_norm(tx, dim=-1, keepdim=True)
    fallback = (torch.arange(tx.shape[-1], device=tx.device) == 0).to(tx.dtype)
    return torch.where(norm > 1e-8, tx / norm.clamp_min(1e-8), fallback) * energy**0.5


class Model(nn.Module):
    def __init__(self, dims, method):
        super().__init__()
        if method not in METHODS or len(dims) != len(MODALITIES):
            raise ValueError('Expected a known method and (text, vision, audio) dimensions')
        self.method = method
        self.shared_uses = 0 if method == 'mask' else SUMMARY_USES
        self.local_uses = USES - self.shared_uses
        self.decoder = nn.Sequential(nn.Linear(3 * (WIDTH + 1), 64), nn.GELU(), nn.Linear(64, 1))
        self.stems = nn.ModuleList(nn.Linear(dim, 64) for dim in dims)
        self.local = nn.ModuleList(nn.Linear(64, 2 * self.local_uses) for _ in dims)
        if self.shared_uses:
            self.summary = nn.Sequential(nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 2 * self.shared_uses))

    def encode(self, arrays):
        return tuple(F.gelu(stem(array)) for stem, array in zip(self.stems, arrays, strict=True))

    def summarize(self, hidden):
        pooled = hidden[0] if self.method == 'text_repeat' else sum(hidden) / len(hidden)**0.5
        return normalize_links(self.summary(pooled), self.shared_uses)

    def shared_evidence(self, arrays):
        return self.summarize(self.encode(arrays))

    def transmit(self, arrays):
        hidden = self.encode(arrays)
        local = torch.stack(tuple(head(features) for head, features in zip(self.local, hidden, strict=True)), dim=1)
        if self.shared_uses:
            shared = self.summarize(hidden)
            local = torch.cat((local, shared[:, None, :].expand(-1, len(MODALITIES), -1)), dim=-1)
        return normalize_links(local)

    def receive(self, received, mask):
        visible = torch.where(mask.unsqueeze(-1), received, 0.)
        return self.decoder(torch.cat((visible.flatten(1), mask.to(visible.dtype)), dim=1)).squeeze(-1)


def add_awgn(tx, snr_db, noise):
    return tx + noise * ((10. ** (-snr_db / 10.)) / 2.)**0.5


def condition_mask(codes):
    return codes[:, None] != torch.arange(1, 4, device=codes.device)


def training_condition(size, device, generator):
    codes = torch.randint(4, (size,), device=device, generator=generator)
    snr = torch.empty(size, device=device).uniform_(min(SNRS), max(SNRS), generator=generator)
    noise = torch.randn((size, 3, WIDTH), device=device, generator=generator)
    return condition_mask(codes), snr, noise


@torch.no_grad()
def validation_score(model, dev, labels, shared_noise):
    tx = model.transmit(dev)
    errors = []
    for snr in SNRS:
        received = add_awgn(tx, snr, shared_noise)
        for outage in range(len(OUTAGES)):
            mask = condition_mask(torch.full_like(labels, outage, dtype=torch.long))
            errors.append(F.l1_loss(model.receive(received, mask), labels))
    return torch.stack(errors).mean().item()


def train_model(splits, args, seed, method):
    train, targets, _ = splits['train']
    dev, dev_targets, _ = splits['dev']
    device = targets.device
    torch.manual_seed(seed)
    model = Model(tuple(array.shape[1] for array in train), method).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    rng = torch.Generator(device=device).manual_seed(seed + 5101)
    val_rng = torch.Generator(device=device).manual_seed(5102)
    val_noise = torch.randn((len(dev_targets), 3, WIDTH), device=device, generator=val_rng)
    best_score = float('inf')
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(targets), device=device, generator=rng)
        for indices in order.split(args.batch):
            mask, snr, noise = training_condition(len(indices), device, rng)
            tx = model.transmit(tuple(array[indices] for array in train))
            received = add_awgn(tx, snr[:, None, None], noise)
            loss = F.smooth_l1_loss(model.receive(received, mask), targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = validation_score(model, dev, dev_targets, val_noise)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if not best_epoch:
        raise RuntimeError(f'No finite dev score for {method} seed {seed}')
    model.load_state_dict(best_state)
    return model.eval(), {'best_epoch': best_epoch, 'dev_mae': best_score,
                          'parameters': sum(param.numel() for param in model.parameters())}


@torch.no_grad()
def evaluate(model, split, noise_draws):
    arrays, targets, _ = split
    tx = model.transmit(arrays)
    energy = tx.square().sum(dim=-1)
    link_error = (energy - USES).abs().max().item()
    total_error = (energy.sum(dim=1) - 3 * USES).abs().max().item()
    if not (link_error < 1e-4 and total_error < 1e-4):
        raise RuntimeError(f'Transmit energy mismatch: link={link_error}, total={total_error}')
    shared = (tx[:, :, -2 * model.shared_uses:].square().sum(-1).mean(0).cpu().tolist()
              if model.shared_uses else [0.] * len(MODALITIES))
    audit = {'max_link_energy_error': link_error, 'max_total_energy_error': total_error,
             'mean_shared_link_energy': dict(zip(MODALITIES, shared, strict=True))}
    predictions = np.empty((len(OUTAGES), len(SNRS), noise_draws, len(targets)), dtype=np.float32)
    rng = torch.Generator(device=targets.device).manual_seed(5103)
    for draw in range(noise_draws):
        noise = torch.randn(tx.shape, device=targets.device, generator=rng)
        for snr_index, snr in enumerate(SNRS):
            received = add_awgn(tx, snr, noise)
            for outage in range(len(OUTAGES)):
                mask = condition_mask(torch.full_like(targets, outage, dtype=torch.long))
                predictions[outage, snr_index, draw] = model.receive(received, mask).cpu().numpy()
    return predictions, audit


class VideoBootstrap:
    def __init__(self, videos, keep, draws):
        _, self.groups = np.unique(videos, return_inverse=True)
        count = int(self.groups.max()) + 1
        rng = np.random.default_rng(5104)
        self.weights = rng.multinomial(count, np.full(count, 1. / count), size=draws).astype(float)
        self.acc_lengths = self.weights @ np.bincount(self.groups, weights=keep, minlength=count)
        self.mae_lengths = self.weights @ np.bincount(self.groups, minlength=count)

    def interval(self, values, denominator):
        groups = np.bincount(self.groups, weights=values, minlength=self.weights.shape[1])
        valid = denominator > 0
        if not valid.any():
            raise ValueError('No eligible samples for video bootstrap')
        samples = (self.weights @ groups)[valid] / denominator[valid]
        return np.quantile(samples, [0.025, 0.975]).tolist()


def scores(predictions, labels):
    keep = labels != 0
    correct = ((predictions >= 0) == (labels > 0)) & keep
    return correct, np.abs(predictions - labels)


def compare(candidate, baseline, labels, bootstrap):
    c_acc, c_abs = scores(candidate, labels)
    b_acc, b_abs = scores(baseline, labels)
    diff_acc = 100. * (c_acc.astype(np.int8) - b_acc)
    diff_mae = c_abs.astype(np.float64) - b_abs
    neutral = labels == 0
    return {'acc2_pp': float(diff_acc[..., ~neutral].mean()),
            'acc2_ci95_pp': bootstrap.interval(diff_acc.mean(axis=(0, 1)), bootstrap.acc_lengths),
            'mae_delta': float(diff_mae.mean()),
            'mae_ci95': bootstrap.interval(diff_mae.mean(axis=(0, 1)), bootstrap.mae_lengths),
            'seed_acc2_pp': diff_acc[..., ~neutral].mean(axis=(1, 2)).tolist(),
            'seed_mae_delta': diff_mae.mean(axis=(1, 2)).tolist()}


def summarize(output, config, predictions, labels, videos, draws):
    keep = labels != 0
    bootstrap = VideoBootstrap(videos, keep, draws)
    all_groups = []
    metrics_path = output / 'metrics.csv'
    with metrics_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=('outage', 'snr_db', 'seed', 'method', 'acc2_pct', 'mae'))
        writer.writeheader()
        for outage_index, outage in enumerate(OUTAGES):
            for snr_index, snr in enumerate(SNRS):
                chosen = {method: predictions[method][:, outage_index, snr_index] for method in METHODS}
                group = {'outage': outage, 'snr_db': snr, 'methods': {}, 'contrasts': {}}
                for method, predicted in chosen.items():
                    correct, errors = scores(predicted, labels)
                    acc = 100. * correct[..., keep].mean(axis=(1, 2))
                    mae = errors.mean(axis=(1, 2), dtype=np.float64)
                    group['methods'][method] = dict(acc2_pct=float(acc.mean()), mae=float(mae.mean()))
                    for seed, acc_value, mae_value in zip(config['seeds'], acc, mae, strict=True):
                        writer.writerow(dict(outage=outage, snr_db=snr, seed=seed, method=method,
                                             acc2_pct=acc_value, mae=mae_value))
                for candidate, baseline in CONTRASTS:
                    group['contrasts'][f'{candidate}-{baseline}'] = compare(
                        chosen[candidate], chosen[baseline], labels, bootstrap)
                all_groups.append(group)
    np.savez_compressed(output / 'predictions.npz', labels=labels, videos=videos, **predictions)
    (output / 'summary.json').write_text(json.dumps({'config': config, 'groups': all_groups}, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bert-cache', type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--noise-draws', type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.draws, args.noise_draws) <= 0 or args.limit < 0:
        parser.error('epochs, batch, and draws must be positive; limit must be nonnegative')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be unique')
    if args.bert_cache is not None and args.limit:
        parser.error('--bert-cache requires full data; omit --limit')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    started = time.perf_counter()
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    splits, provenance = load_data(args.data, args.limit, args.device, args.bert_cache)
    _, test_targets, videos = splits['test']
    config = dict(provenance, seeds=args.seeds, torch=torch.__version__, device=args.device,
                  epochs=args.epochs, batch=args.batch, noise_draws=args.noise_draws,
                  draws=args.draws, snrs=SNRS, outages=OUTAGES, modalities=MODALITIES,
                  text_features='tfidf' if args.bert_cache is None else 'frozen_bert_cache',
                  tx_data_uses=3 * USES, tx_energy=3 * USES, pilot_uses=0,
                  allocation_each_link={'mask': [USES, 0], 'text_repeat': [USES - SUMMARY_USES, SUMMARY_USES],
                                        'joint': [USES - SUMMARY_USES, SUMMARY_USES]},
                  prediction_shape=['seed', 'outage', 'snr', 'noise_draw', 'clip'], runs=[])
    predictions = {method: [] for method in METHODS}
    print(f'Starting {args.seeds} x {METHODS} with {provenance["used_counts"]}', flush=True)
    for seed in args.seeds:
        for method in METHODS:
            model, fit = train_model(splits, args, seed, method)
            predicted, audit = evaluate(model, splits['test'], args.noise_draws)
            predictions[method].append(predicted)
            config['runs'].append(dict(seed=seed, method=method, **fit, **audit))
            print(f'{seed} {method}: epoch {fit["best_epoch"]} dev MAE {fit["dev_mae"]:.4f} '
                  f'at {time.perf_counter() - started:.1f}s', flush=True)
    if args.device == 'cuda':
        config.update(cuda_device=torch.cuda.get_device_name(),
                      peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    config['runtime_seconds_before_summary'] = time.perf_counter() - started
    summarize(args.output, config, {method: np.stack(values) for method, values in predictions.items()},
              test_targets.cpu().numpy(), videos, args.draws)
    print(f'Completed: {args.output}', flush=True)


if __name__ == '__main__':
    main()

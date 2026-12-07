"""Equal-budget CMU-MOSEI source outage pilot with an optimistic dev-grid policy."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from experiments.mosei_pilot import MODALITIES, SNRS, load_splits


TOTAL = 16
GRID = (4, 6, 8, 10, 12)
MAX_USES = max(GRID)
STATES = tuple((missing, first, second) for missing in range(3) for first in SNRS
               for second in SNRS if max(first, second) == 12)
POLICIES = ('equal', 'fixed', 'dev_static', 'oracle')


def survivors(missing):
    return tuple(index for index in range(3) if index != missing)


def budget(missing, first):
    first_modality, second_modality = survivors(missing)
    allocation = [0, 0, 0]
    allocation[first_modality] = first
    allocation[second_modality] = TOTAL - first
    return tuple(allocation)


def snrs(state):
    missing, first, second = state
    first_modality, second_modality = survivors(missing)
    values = [0., 0., 0.]
    values[first_modality] = float(first)
    values[second_modality] = float(second)
    return values


def transmit(phase, uses):
    """Each active complex symbol has unit energy; the others are not transmitted."""
    active = torch.arange(phase.shape[-1], device=phase.device) < uses.unsqueeze(-1)
    tx = torch.stack((phase.cos(), phase.sin()), dim=-1) * active.unsqueeze(-1)
    return tx, active


def add_awgn(tx, active, snr_db, standard_noise):
    scale = (10. ** (-snr_db / 10) / 2).sqrt()[..., None, None]
    return (tx + scale * standard_noise) * active.unsqueeze(-1)


def link(phase, uses, snr_db, standard_noise):
    tx, active = transmit(phase, uses)
    return tx, add_awgn(tx, active, snr_db, standard_noise), active


class Codec(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.encoders = nn.ModuleList(nn.Sequential(nn.Linear(dim, 96), nn.LayerNorm(96), nn.GELU(),
                                                   nn.Dropout(.15), nn.Linear(96, MAX_USES)) for dim in dims)
        self.receivers = nn.ModuleList(nn.Sequential(nn.Linear(3 * MAX_USES, 48), nn.LayerNorm(48), nn.GELU())
                                       for _ in dims)
        self.head = nn.Sequential(nn.Linear(3 * 48 + 3, 96), nn.LayerNorm(96), nn.GELU(),
                                  nn.Dropout(.15), nn.Linear(96, 1))

    def encode(self, features):
        return 2 * torch.stack([encoder(modality) for encoder, modality in zip(self.encoders, features)], dim=1)

    def decode(self, received, active):
        present = active.any(dim=-1)
        padded = torch.cat((received.flatten(-2), active.to(received.dtype)), dim=-1)
        decoded = [receiver(padded[:, index]) * present[:, index:index + 1]
                   for index, receiver in enumerate(self.receivers)]
        return self.head(torch.cat((*decoded, present.to(received.dtype)), dim=-1)).squeeze(-1).clamp(-3, 3)

    def forward(self, features, uses, snr, noise):
        _, received, active = link(self.encode(features), uses, snr, noise)
        return self.decode(received, active)


def train_codec(train, epochs, batch, seed):
    arrays, labels, _ = train
    device = labels.device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(52_819 + seed)
    model = Codec(tuple(array.shape[1] for array in arrays)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00015)
    candidate_uses = torch.tensor([[budget(state[0], first) for first in GRID] for state in STATES], device=device)
    candidate_snrs = torch.tensor([snrs(state) for state in STATES], device=device)
    for _ in range(epochs):
        for indices in torch.randperm(len(labels), device=device, generator=rng).split(batch):
            shape = (len(indices),)
            state = torch.randint(len(STATES), shape, device=device, generator=rng)
            selection = torch.randint(len(GRID), shape, device=device, generator=rng)
            noise = torch.randn((*shape, 3, MAX_USES, 2), device=device, generator=rng)
            pred = model(tuple(array[indices] for array in arrays), candidate_uses[state, selection],
                         candidate_snrs[state], noise)
            loss = nn.functional.smooth_l1_loss(pred, labels[indices], beta=.2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    return model.eval()


def unimodal_probes(train, dev, epochs, batch, seed):
    arrays, targets, _ = train
    dev_arrays, dev_targets, _ = dev
    device = targets.device
    output = []
    for index, (features, dev_features) in enumerate(zip(arrays, dev_arrays)):
        torch.manual_seed(31_542 + seed + index)
        rng = torch.Generator(device=device).manual_seed(13_149 + seed)
        model = nn.Sequential(nn.Linear(features.shape[1], 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.15),
                              nn.Linear(96, 1)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.015)
        for _ in range(epochs):
            for indices in torch.randperm(len(targets), device=device, generator=rng).split(batch):
                pred = model(features[indices]).squeeze(-1).clamp(-3, 3)
                loss = nn.functional.smooth_l1_loss(pred, targets[indices], beta=.2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.inference_mode():
            predicted = model.eval()(dev_features).squeeze(-1).clamp(-3, 3).cpu().numpy()
        output.append(metrics(task_values(dev_targets.cpu().numpy(), predicted), dev_targets.cpu().numpy()))
    return output


def task_values(targets, predicted):
    correct = ((predicted >= 0) == (targets > 0)) & (targets != 0)
    return np.stack((correct, np.abs(predicted - targets)), axis=-2)


def metrics(values, targets):
    totals = values.sum(axis=-1, dtype=np.float64)
    return {'acc2': float(totals[0] / np.count_nonzero(targets)), 'mae': float(totals[1] / len(targets))}


@torch.inference_mode()
def evaluate_grid(features, model, candidates, noise_seed):
    phase = model.encode(features)
    sample_count, _, _ = phase.shape
    device = phase.device
    rng = torch.Generator(device=device).manual_seed(noise_seed)
    noise = torch.randn((sample_count, 3, MAX_USES, 2), device=device, generator=rng)
    channels = {state: torch.tensor(snrs(state), device=device) for state in STATES}
    tx_cache = {}
    predictions = {}
    energy_error = torch.zeros((), device=device)
    min_total_uses, max_total_uses = TOTAL, TOTAL
    for state, first in candidates:
        missing = state[0]
        key = missing, first
        if key not in tx_cache:
            allocation = budget(missing, first)
            uses = torch.tensor(allocation, device=device)
            tx, active = transmit(phase, uses)
            actual_uses = active.sum().item()
            min_total_uses = min(min_total_uses, actual_uses)
            max_total_uses = max(max_total_uses, actual_uses)
            max_error = (tx.square().sum(dim=(-1, -2, -3)) - TOTAL).abs().max()
            energy_error = torch.maximum(energy_error, max_error)
            tx_cache[key] = tx, active
        tx, active = tx_cache[key]
        received = add_awgn(tx, active, channels[state], noise)
        predictions[state, first] = model.decode(received, active.expand(sample_count, -1, -1)).cpu().numpy()
    audit = dict(min_total_uses=min_total_uses, max_total_uses=max_total_uses,
                 max_abs_energy_error=float(energy_error))
    if min_total_uses != TOTAL or max_total_uses != TOTAL or not audit['max_abs_energy_error'] <= 1e-5:
        raise RuntimeError(f'Budget audit failed: {audit}')
    return predictions, audit


def select_policies(scores, priority):
    """Consumes dev-grid scores only. Test labels and predictions are not inputs."""
    def choose(states):
        return min(GRID, key=lambda first: (np.mean([scores[state, first]['mae'] for state in states]),
                                            abs(first - 8), first))

    static = {missing: choose([state for state in STATES if state[0] == missing]) for missing in range(3)}
    fixed = {missing: 12 if min(survivors(missing), key=priority.index) == survivors(missing)[0] else 4
             for missing in range(3)}
    return {'equal': {state: 8 for state in STATES},
            'fixed': {state: fixed[state[0]] for state in STATES},
            'dev_static': {state: static[state[0]] for state in STATES},
            'oracle': {state: choose([state]) for state in STATES}}


class ClusterSampler:
    def __init__(self, group_inverse, weights):
        self.groups = group_inverse
        self.weights = weights

    def estimates(self, values, targets):
        values = np.asarray(values, dtype=np.float32)
        values = values * np.stack(((targets != 0), np.ones_like(targets)), axis=0)
        flat = values.reshape(-1, values.shape[-1])
        sums = np.stack([np.bincount(self.groups, weights=row, minlength=self.weights.shape[1])
                         for row in flat]).astype(np.float32)
        estimates = (self.weights @ sums.T).reshape(self.weights.shape[0], *values.shape[:-1])
        non_neutral = np.bincount(self.groups, weights=(targets != 0), minlength=self.weights.shape[1])
        all_clips = np.bincount(self.groups, minlength=self.weights.shape[1])
        denominators = self.weights @ np.stack((non_neutral, all_clips), axis=1).astype(np.float32)
        denominators = denominators.reshape((len(self.weights), *([1] * (estimates.ndim - 2)), 2))
        return estimates / np.where(denominators > 0, denominators, np.nan)

    def interval(self, differences, targets):
        return np.nanpercentile(self.estimates(differences, targets), (2.5, 97.5), axis=0).T


def cluster_sampler(videos, draws):
    video_names, inverse = np.unique(videos, return_inverse=True)
    group_count = len(video_names)
    counts = np.random.default_rng(81_133).multinomial(group_count, np.full(group_count, 1 / group_count), size=draws)
    return ClusterSampler(inverse, counts.astype(np.float32))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def describe(state):
    missing, first, second = state
    left, right = survivors(missing)
    return dict(missing=MODALITIES[missing], first_modality=MODALITIES[left], second_modality=MODALITIES[right],
                first_snr_db=first, second_snr_db=second)


def selection_rows(policies):
    return [dict(**describe(state), **{name: schedule[state] for name, schedule in policies.items()})
            for state in STATES]


def report(output, predictions, targets, videos, policies, seeds, draws):
    score_values = np.stack([np.stack([np.stack([task_values(targets, predictions[seed][state, schedule[state]])
                                                for state in STATES]) for schedule in policies.values()])
                             for seed in seeds])
    pooled = score_values.mean(axis=0)
    samples = cluster_sampler(videos, draws)
    by_group = []
    state_rows = []
    test_by_seed = []
    contrasts = []
    for seed, seed_values in zip(seeds, score_values):
        for method, method_values in zip(policies, seed_values):
            for state, state_values in zip(STATES, method_values):
                first = policies[method][state]
                test_by_seed.append(dict(seed=seed, policy=method, **describe(state), uses_first=first,
                                         uses_second=TOTAL - first, **metrics(state_values, targets)))
    for method, values in zip(policies, pooled):
        for state, state_values in zip(STATES, values):
            first = policies[method][state]
            state_rows.append(dict(policy=method, **describe(state), uses_first=first, uses_second=TOTAL - first,
                                   **metrics(state_values, targets)))
    groups = {'overall': list(range(len(STATES))),
              **{f'missing_{modality}': [index for index, state in enumerate(STATES) if state[0] == missing]
                 for missing, modality in enumerate(MODALITIES)}}
    changed_fixed = [index for index, state in enumerate(STATES) if policies['oracle'][state] != policies['fixed'][state]]
    changed_static = [index for index, state in enumerate(STATES)
                      if policies['oracle'][state] != policies['dev_static'][state]]
    if changed_fixed:
        groups['oracle_differs_from_fixed'] = changed_fixed
    if changed_static:
        groups['oracle_differs_from_dev_static'] = changed_static
    for name, indices in groups.items():
        group_values = pooled[:, indices].mean(axis=1)
        for method, values in zip(policies, group_values):
            by_group.append(dict(group=name, policy=method, states=len(indices), **metrics(values, targets)))
        for baseline in ('equal', 'fixed', 'dev_static'):
            values = group_values[POLICIES.index('oracle')] - group_values[POLICIES.index(baseline)]
            contrasts.append(contrast_row(name, baseline, values, targets, samples))
    for index, state in enumerate(STATES):
        for baseline in ('equal', 'fixed', 'dev_static'):
            values = pooled[POLICIES.index('oracle'), index] - pooled[POLICIES.index(baseline), index]
            state_name = '/'.join(map(str, (MODALITIES[state[0]], *state[1:])))
            contrasts.append(contrast_row(state_name, baseline, values, targets, samples))
    worst = []
    for method in policies:
        method_rows = [row for row in state_rows if row['policy'] == method]
        worst.append(dict(policy=method, acc2_state=min(method_rows, key=lambda row: row['acc2']),
                          mae_state=max(method_rows, key=lambda row: row['mae'])))
    write_csv(output / 'test_by_state.csv', state_rows)
    write_csv(output / 'test_by_seed_state.csv', test_by_seed)
    write_csv(output / 'test_aggregates.csv', by_group)
    write_csv(output / 'test_paired_intervals.csv', contrasts)
    write_json(output / 'summary.json', {'aggregates': by_group, 'worst': worst,
                                        'paired_intervals': [row for row in contrasts if '/' not in row['group']]})
    np.savez_compressed(output / 'test_predictions.npz', targets=targets, videos=videos, seeds=seeds,
                        states=STATES, policies=list(policies),
                        predictions=np.stack([np.stack([np.stack([predictions[seed][state, schedule[state]]
                                                                  for state in STATES])
                                                        for schedule in policies.values()]) for seed in seeds]))


def contrast_row(name, baseline, values, targets, samples):
    point = metrics(values, targets)
    interval = samples.interval(values, targets)
    return dict(group=name, baseline=baseline, acc2_diff=point['acc2'], acc2_low=float(interval[0, 0]),
                acc2_high=float(interval[0, 1]), mae_diff=point['mae'], mae_low=float(interval[1, 0]),
                mae_high=float(interval[1, 1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('runs/pilot/data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--probe-epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--bert-cache', type=Path)
    args = parser.parse_args(argv)
    if min(args.epochs, args.probe_epochs, args.batch, args.draws) <= 0 or args.limit < 0:
        parser.error('epochs, probe-epochs, batch and draws must be positive; limit must be non-negative')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('seeds must be distinct')
    if args.bert_cache is not None and args.limit != 0:
        parser.error('--bert-cache requires full data (--limit=0)')
    return args


def main():
    args = parse_args()
    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        torch.cuda.reset_peak_memory_stats()
    splits, provenance = load_splits(args.data, args.limit, args.device)
    if args.bert_cache is not None:
        from experiments.bert_text_cache import replace_text

        splits, provenance = replace_text(splits, provenance, args.bert_cache)
    print('Loaded split counts:', provenance['used_counts'], flush=True)
    dev_noise_seed, test_noise_seed = 9_019, 18_937
    dev_features, dev_targets, _ = splits['dev']
    dev_targets = dev_targets.cpu().numpy()
    dev_candidates = [(state, first) for state in STATES for first in GRID]
    models = {}
    probes = {}
    dev_audits = {}
    dev_scores_by_seed = {}
    for seed in args.seeds:
        seed_start = time.perf_counter()
        probes[seed] = unimodal_probes(splits['train'], splits['dev'], args.probe_epochs, args.batch, seed)
        models[seed] = train_codec(splits['train'], args.epochs, args.batch, seed)
        predictions, audit = evaluate_grid(dev_features, models[seed], dev_candidates, dev_noise_seed)
        dev_scores_by_seed[seed] = {key: metrics(task_values(dev_targets, value), dev_targets)
                                    for key, value in predictions.items()}
        dev_audits[seed] = audit
        print(f'Seed {seed}: train and dev grid finished in {time.perf_counter() - seed_start:.1f}s', flush=True)
    priority = sorted(range(3), key=lambda index: np.mean([result[index]['mae'] for result in probes.values()]))
    dev_scores = {candidate: {metric: float(np.mean([scores[candidate][metric]
                                                    for scores in dev_scores_by_seed.values()]))
                              for metric in ('acc2', 'mae')} for candidate in dev_candidates}
    policies = select_policies(dev_scores, priority)
    write_csv(args.output / 'frozen_schedule.csv', selection_rows(policies))
    write_csv(args.output / 'dev_grid.csv', [dict(**describe(state), uses_first=first, uses_second=TOTAL - first,
                                                 **dev_scores[state, first]) for state, first in dev_candidates])
    write_csv(args.output / 'dev_grid_by_seed.csv', [dict(seed=seed, **describe(state), uses_first=first,
                                                         uses_second=TOTAL - first, **scores[state, first])
                                                    for seed, scores in dev_scores_by_seed.items()
                                                    for state, first in dev_candidates])
    print('Frozen dev-only schedules. Clean unimodal priority:', [MODALITIES[index] for index in priority], flush=True)
    test_features, test_targets, test_videos = splits['test']
    test_candidates = sorted({(state, first) for schedule in policies.values() for state, first in schedule.items()})
    test_predictions = {}
    test_audits = {}
    for seed, model in models.items():
        test_predictions[seed], test_audits[seed] = evaluate_grid(test_features, model, test_candidates, test_noise_seed)
    test_targets = test_targets.cpu().numpy()
    report(args.output, test_predictions, test_targets, test_videos, policies, args.seeds, args.draws)
    config = dict(provenance=provenance, torch_version=str(torch.__version__), numpy_version=np.__version__,
                  device=args.device, epochs=args.epochs, probe_epochs=args.probe_epochs, batch=args.batch,
                  limit=args.limit, seeds=args.seeds, bootstrap_draws=args.draws, data_uses=TOTAL,
                  source_outages=1, pilot_uses=0, complex_unit_energy=1, total_tx_energy=TOTAL,
                  data_path=str(args.data), feature_widths=[item.shape[1] for item in splits['train'][0]],
                  bert_cache=str(args.bert_cache) if args.bert_cache is not None else None,
                  fixed_priority=[MODALITIES[index] for index in priority], clean_unimodal_dev_scores=probes,
                  policy_access='Dev schedules frozen before test; Oracle assumes Tx has outage/SNR state and Rx '
                                'knows slot ownership at zero signaling or CSI cost. Decoder does not use SNR.',
                  dev_noise_seed=dev_noise_seed, test_noise_seed=test_noise_seed,
                  dev_budget_audit=dev_audits, test_budget_audit=test_audits,
                  test_non_neutral=int(np.count_nonzero(test_targets)), elapsed_seconds=time.perf_counter() - start)
    if args.device == 'cuda':
        config.update(cuda_device=torch.cuda.get_device_name(), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    write_json(args.output / 'config.json', config)
    print(f'Completed in {config["elapsed_seconds"]:.1f}s: {args.output}', flush=True)


if __name__ == '__main__':
    main()

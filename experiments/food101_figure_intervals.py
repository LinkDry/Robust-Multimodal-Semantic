"""Export paired Fig. 3 intervals without releasing sample-level predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.food101_paper_figures import historical_contrasts, load_final, load_pilot


def paired_interval(differences, groups, draws=2000, seed=71243):
    _, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=differences)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, draws, 64):
        indices = rng.integers(len(counts), size=(min(draws-start, 64), len(counts)))
        values.extend(sums[indices].sum(axis=1) / counts[indices].sum(axis=1))
    return np.quantile(values, (.025, .975)).tolist()


def export(results, runs, output, pilot):
    food = results/'upmc-food101'
    table = load_pilot(food) if pilot else load_final(food/'final')['awgn']
    rows = historical_contrasts(results, table)
    mmimdb_file = results/'mmimdb/bootstrap.json'
    mmimdb = json.loads(mmimdb_file.read_text(encoding='utf-8-sig'))
    food_path = ('upmc-food101/raw-d-targeted/link.npz' if pilot
                 else 'upmc-food101/final-experiments/predictions.npz')
    with np.load(runs/'branch-d/bert/predictions.npz', allow_pickle=False) as mosei, \
            np.load(runs/food_path, allow_pickle=False) as food_predictions:
        mosei_target = mosei['labels']
        non_neutral = mosei_target != 0
        food_target = food_predictions['labels']
        for row in rows:
            endpoint, candidate, reference = (row[name] for name in ('endpoint', 'candidate', 'reference'))
            if row['dataset'] == 'CMU-MOSEI':
                outage = slice(1, 2) if endpoint == 'text' else slice(1, None)
                scores = [((mosei[method][:, outage, ..., non_neutral] >= 0) == (mosei_target[non_neutral] > 0))
                          for method in (candidate, reference)]
                delta = 100 * (scores[0].astype(np.int8)-scores[1]).mean(axis=(0, 1, 2, 3))
                low, high = paired_interval(delta, mosei['videos'][non_neutral], seed=5104)
                unit, draws = 'video ID (non-neutral clips)', 2000
            elif row['dataset'] == 'MM-IMDb':
                endpoints = {'text': 'erase_text', 'mean': 'mean_erase'}
                bounds = mmimdb['ci95_macro_micro'][f'{candidate}_vs_{reference}'][endpoints[endpoint]]
                low, high = (bound[0] for bound in bounds)
                unit, draws = 'movie ID', mmimdb['draws']
                delta = None
            else:
                outage = slice(2, 3) if endpoint == 'text' else slice(1, None)
                scores = [food_predictions[method if pilot else f'awgn_6_2_{method}'][:, outage]
                          for method in (candidate, reference)]
                if not pilot:
                    scores = [prediction == food_target for prediction in scores]
                delta = 100 * (scores[0].astype(np.int8)-scores[1]).mean(axis=(0, 1, 2, 3))
                clusters = food_predictions['ids' if pilot else 'pixel_hashes']
                low, high = paired_interval(delta, clusters)
                unit, draws = ('image ID' if pilot else 'decoded image pixel hash'), 2000
            if delta is not None and not np.isclose(delta.mean(), row['delta_pp'], rtol=0, atol=1e-8):
                raise ValueError(f'Saved predictions do not reproduce figure point: {row}')
            row.update(ci95_low_pp=low, ci95_high_pp=high, bootstrap_unit=unit, bootstrap_draws=draws)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    export(args.results, args.runs, args.output, args.pilot)

"""Recompute table and paired intervals from the targeted AWGN pilot."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.mmimdb_d import OUTAGES
from experiments.mosei_pilot import cluster_ci


METHODS = ('joint', 'joint_matched', 'targeted')


def run(input_path, output):
    output.mkdir(parents=True, exist_ok=False)
    results, contrasts = [], []
    with np.load(input_path, allow_pickle=False) as archive:
        identities = archive['ids']
        arrays = {method: archive[method] for method in METHODS}
        if any(array.shape != (3, 3, 4, 3, len(identities)) for array in arrays.values()):
            raise ValueError('Unexpected seed / outage / SNR / draw / sample dimensions')
        for index, (method, array) in enumerate(arrays.items()):
            groups = {outage: array[:, area:area+1] for area, outage in enumerate(OUTAGES)}
            groups['average_erasure'] = array[:, 1:]
            results.append(dict(method=method, **{name: 100*part.mean() for name, part in groups.items()}))
            if index == 0:
                continue
            baseline = METHODS[index-1]
            difference = array.astype(float) - arrays[baseline]
            contrasts_by_group = {name: difference[:, area:area+1] for area, name in enumerate(OUTAGES)}
            contrasts_by_group['average_erasure'] = difference[:, 1:]
            for name, part in contrasts_by_group.items():
                values = part.mean(axis=(0, 1, 2, 3))
                low, high = cluster_ci(values, identities, seed=71243, draws=2000)
                contrasts.append(dict(method=method, baseline=baseline, group=name,
                                      delta_pp=100*values.mean(), ci95_low_pp=100*low, ci95_high_pp=100*high))
    for file, rows in [('top1.csv', results), ('paired_ci.csv', contrasts)]:
        with (output/file).open('w', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args()
    run(options.input, options.output)

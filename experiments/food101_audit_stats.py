"""Audit the locked Food-101 frontier and its sensitivity to pilot overlap."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.food101_final import AREAS, Point, area_scores, bootstrap_areas, experiment_grid
from experiments.food101_full_test import frozen_reference
from experiments.upmc_food101 import title_words


def evaluate(predictions, pilot, titles=None, frozen_cache=None):
    if (titles is None) != (frozen_cache is None):
        raise ValueError('Provide both titles and frozen cache to audit title overlap')
    points = tuple(point for point in experiment_grid() if point.channel == 'AWGN')
    selection = points.index(Point('AWGN', 'targeted', 4))
    peers = [i for i, point in enumerate(points) if i != selection and point.method in ('mask', 'single', 'symmetric', 'targeted')]
    dimensions = [AREAS.index(name) for name in ('none', 'image', 'text', 'average_erasure', 'worst_erasure')]
    audit = {}
    with np.load(predictions, allow_pickle=False) as data, np.load(pilot, allow_pickle=False) as previous:
        new = ~np.isin(data['ids'], previous['ids'])
        labels = data['labels']
        accuracy = np.stack([(data[point.key] == labels).mean((0,2,3)).T for point in points], axis=1)
        scopes = [('full', np.ones(len(labels), dtype=bool)), ('not_in_pilot', new)]
        if titles is not None:
            texts = json.loads(titles.read_text(encoding='utf8'))
            reference, keep = frozen_reference(frozen_cache)
            names = reference['ids'][keep & (reference['splits'] != 'test')]
            seen_titles = {title_words(texts[name]) for name in names}
            title_disjoint = np.asarray([title_words(texts[name]) not in seen_titles for name in data['ids']])
            scopes += [('title_disjoint', title_disjoint), ('not_in_pilot_and_title_disjoint', new & title_disjoint)]
        for name, mask in scopes:
            per_sample = accuracy[mask]
            scores = 100*area_scores(per_sample.mean(0))
            bootstrap = 100*bootstrap_areas(per_sample, data['pixel_hashes'][mask], 2000)
            observed = scores[selection,dimensions][None,:]-scores[np.ix_(peers,dimensions)]
            bootstrap_diff = bootstrap[:,selection,dimensions][:,None,:]-bootstrap[:,peers][:,:,dimensions]
            critical = np.quantile(np.abs(bootstrap_diff-observed).max((1,2)), .95)
            lower = observed-critical
            summary = {point.key:dict(zip(AREAS,scores[index].tolist(),strict=True)) for index,point in enumerate(points)}
            audit[name] = dict(samples=int(mask.sum()), image_hash_clusters=int(len(np.unique(data['pixel_hashes'][mask]))),
                               tested_contrasts=int(observed.size), simultaneous_half_width_pp=float(critical),
                               minimum_lower_bound_by_endpoint_pp=dict(zip((AREAS[i] for i in dimensions),lower.min(0).tolist(),strict=True)),
                               minimum_lower_bound_pp=float(lower.min()), all_positive=bool((lower>0).all()),
                               summary=summary)
    return dict(method='95% centered maximum-absolute-deviation paired pixel-cluster bootstrap over 12 grid competitors × 5 endpoints',
                caveat='Conditional on 3 trained seeds and matching channel draws; exploratory, not a new training-seed population or a registered confirmation.',
                **audit)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('predictions','pilot','output'):
        parser.add_argument('--'+field,type=Path,required=True)
    parser.add_argument('--titles', type=Path)
    parser.add_argument('--frozen-cache', type=Path)
    args = parser.parse_args()
    statistics = evaluate(args.predictions, args.pilot, args.titles, args.frozen_cache)
    args.output.write_text(json.dumps(statistics,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for name in ('full', 'not_in_pilot', 'title_disjoint', 'not_in_pilot_and_title_disjoint'):
        if name not in statistics:
            continue
        print(name, {key:value for key,value in statistics[name].items() if key!='summary'})

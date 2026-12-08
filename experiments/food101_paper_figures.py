"""Render the ICME figures from published aggregate tables; never train or fetch data."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox


ROOT = Path(__file__).resolve().parents[1]
SNRS = (-6, 0, 6, 12)
RATIOS = ('7+1', '6+2', '5+3', '4+4')
OUTAGES = ('none', 'image', 'text')
FIELDS = (*OUTAGES, 'average_erasure', 'worst_erasure')
STYLES = {
    'mask': ('Mask-only', '#434C56', 'P', ':'),
    'single': ('Text repeat', '#0072B2', 's', '--'),
    'symmetric': ('Symmetric repeat', '#8A4A92', '^', '-.'),
    'joint': ('Shared summary', '#007C63', 'D', '--'),
    'targeted': ('Targeted summary', '#C84B12', 'o', '-'),
}
GRID = [('mask', '8+0')] + [
    (method, ratio) for method in ('single', 'symmetric', 'targeted') for ratio in RATIOS
]


@dataclass
class Tables:
    summary: dict
    metrics: dict
    sources: tuple


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def score(value):
    value = float(value)
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Expected a score in [0, 1], got {value}')
    return value


def key(row):
    return row['method'].strip().lower(), row['ratio'].replace(' ', '')


def unique(entries):
    result = {}
    for entry_key, value in entries:
        if entry_key in result:
            raise ValueError(f'Duplicate result key: {entry_key}')
        result[entry_key] = value
    return result


def summaries(metrics):
    result = {}
    for method, ratio in sorted({item[:2] for item in metrics}):
        row = {outage: mean(metrics[method, ratio, outage, snr] for snr in SNRS)
               for outage in OUTAGES}
        row['average_erasure'] = mean((row['image'], row['text']))
        row['worst_erasure'] = min(row['image'], row['text'])
        result[method, ratio] = row
    return result


def load_final(folder):
    paths = tuple(folder / filename for filename in ('metrics.csv', 'summary.csv', 'paired_ci.csv', 'audit.json'))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Full-stage table not ready: {path}')
    audit = json.loads(paths[3].read_text(encoding='utf-8-sig'))
    if (audit.get('status') != 'complete' or not 22000 <= audit['counts']['test'] <= 22716
            or tuple(audit['snrs']) != SNRS or len(set(audit['seeds'])) != 3
            or audit['transmitted_complex_symbols'] != 16 or audit['transmitted_total_energy'] != 16):
        raise ValueError('Full-stage audit does not match the completed full-test protocol')
    metrics_rows, summary_rows, ci_rows = map(read_csv, paths[:3])
    if not ci_rows:
        raise ValueError(f'Empty full-stage paired comparison table: {paths[2]}')
    channels = {}
    for channel in ('awgn', 'rayleigh'):
        metrics = unique(((*key(row), row['outage'].strip().lower(), int(row['snr'])), score(row['top1']))
                         for row in metrics_rows if row['channel'].strip().lower() == channel)
        summary = unique((key(row), {field: score(row[field]) for field in FIELDS})
                         for row in summary_rows if row['channel'].strip().lower() == channel)
        recomputed = summaries(metrics)
        if set(summary) != set(recomputed) or set(metrics) != {
            (method, ratio, outage, snr) for method, ratio in summary
            for outage in OUTAGES for snr in SNRS
        }:
            raise ValueError(f'{channel}: summary and expected metric coverage differ')
        for item, values in summary.items():
            for field, value in values.items():
                if not isclose(value, recomputed[item][field], rel_tol=0, abs_tol=5e-6):
                    raise ValueError(f'{channel} {item} {field}: summary differs from SNR mean')
        channels[channel] = Tables(recomputed, metrics, paths)
    required = {*GRID, *((method, ratio) for method in ('joint', 'joint_matched')
                         for ratio in ('6+2', '4+4'))}
    missing = required - channels['awgn'].summary.keys()
    if missing:
        raise ValueError(f'AWGN grid/ablation missing: {sorted(missing)}')
    for ratio in ('6+2', '4+4'):
        for method in STYLES:
            required_ratio(channels['rayleigh'], method, ratio)
    return channels


def load_pilot(folder):
    paths = (folder / 'pareto/by_seed_snr.csv', folder / 'link.csv')
    groups = {}
    for row in read_csv(paths[0]):
        item = (row['method'], row['allocation'], row['outage'], int(row['snr_db']))
        groups.setdefault(item, []).append(score(row['top1']))
    if any(len(values) != 3 for values in groups.values()):
        raise ValueError('Pilot Pareto rows must have three seed values per condition')
    metrics = {item: mean(values) for item, values in groups.items()}
    metrics.update({('joint', '6+2', row['outage'], int(row['snr'])): score(row['top1'])
                    for row in read_csv(paths[1]) if row['method'] == 'joint'})
    return Tables(summaries(metrics), metrics, paths)


def load_rayleigh_pilot(folder):
    path = folder / 'rayleigh/sweep.csv'
    metrics = unique(((row['method'], '8+0' if row['method'] == 'mask' else '6+2',
                       row['outage'], int(row['snr'])), score(row['top1'])) for row in read_csv(path))
    return Tables(summaries(metrics), metrics, (path,))


def required_ratio(tables, method, ratio):
    if method == 'mask' and (method, '8+0') in tables.summary:
        return '8+0'
    if (method, ratio) not in tables.summary:
        raise ValueError(f'Missing {method} at {ratio}')
    return ratio


def curve(tables, method, ratio, endpoint):
    ratio = required_ratio(tables, method, ratio)
    groups = ('image', 'text') if endpoint == 'average_erasure' else (endpoint,)
    return [mean(tables.metrics[method, ratio, group, snr] for group in groups) for snr in SNRS]


def frontier(points):
    """Return every nondominated point, preserving equal coordinates as ties."""
    return {item for item, (normal, erased) in points.items() if not any(
        other_normal >= normal and other_erased >= erased
        and (other_normal > normal or other_erased > erased)
        for other_normal, other_erased in points.values()
    )}


def historical_contrasts(results, food):
    mosei = results / 'mosei-d/bert/metrics.csv'
    mmimdb = results / 'mmimdb/link/metrics.csv'
    output = []

    def append(dataset, metric, endpoint, candidates, references, scores):
        reference = max(references, key=scores.__getitem__)
        for candidate in candidates:
            output.append(dict(dataset=dataset, metric=metric, endpoint=endpoint,
                               candidate=candidate, reference=reference,
                               candidate_pct=scores[candidate], reference_pct=scores[reference],
                               delta_pp=scores[candidate] - scores[reference]))

    for dataset, metric, path, field, snr_field, repeats, outages, factor in (
        ('CMU-MOSEI', 'Acc-2', mosei, 'acc2_pct', 'snr_db', ('text_repeat',), ('audio', 'vision', 'text'), 1),
        ('MM-IMDb', 'Macro-F1', mmimdb, 'macro', 'snr', ('single', 'symmetric'), ('image', 'text'), 100),
    ):
        values = unique(((row['method'], row['outage'], int(row[snr_field]), int(row['seed'])),
                         score(float(row[field]) * factor / 100) * 100) for row in read_csv(path))
        seeds = sorted({item[3] for item in values})
        for endpoint, groups in (('mean', outages), ('text', ('text',))):
            scores = {method: mean(values[method, group, snr, seed] for group in groups
                                   for snr in SNRS for seed in seeds)
                      for method in ('joint', *repeats)}
            append(dataset, metric, endpoint, ('joint',), repeats, scores)
    for endpoint, field in (('mean', 'average_erasure'), ('text', 'text')):
        scores = {method: 100 * food.summary[method, '6+2'][field]
                  for method in ('joint', 'targeted', 'single', 'symmetric')}
        append('UPMC Food-101', 'Top-1', endpoint, ('joint', 'targeted'), ('single', 'symmetric'), scores)
    return output


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6,
        'axes.labelcolor': '#18242D', 'text.color': '#18242D', 'xtick.color': '#364551',
        'ytick.color': '#364551', 'grid.color': '#DFE5E9', 'grid.linewidth': .55,
        'legend.frameon': False, 'legend.fontsize': 7, 'figure.facecolor': 'white',
        'lines.linewidth': 1.25, 'lines.markersize': 4.5,
    })


def handles(methods):
    return [Line2D([], [], label=label, color=color, marker=marker,
                   linestyle='none' if method == 'mask' else line,
                   markeredgewidth=.85, markerfacecolor=color if method == 'targeted' else 'white')
            for method in methods for label, color, marker, line in (STYLES[method],)]


def label_points(fig, ax, points):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels = {item: ax.transData.transform(coords) for item, coords in points.items()}
    occupied = [Bbox.from_bounds(px - 4, py - 4, 8, 8) for px, py in pixels.values()]
    bounds = ax.get_window_extent(renderer).expanded(.995, .99)
    for item in GRID:
        method, ratio = item
        offsets = [(6, 5), (6, -9), (-6, 5), (-6, -9), (0, 10), (0, -13)]
        offsets += [(x, y) for distance in (13, 19, 25, 31, 37) for x, y in (
            (distance, 0), (-distance, 0), (0, distance), (0, -distance),
            (distance, distance), (-distance, distance), (distance, -distance), (-distance, -distance),
        )]
        for offset in offsets:
            horizontal = 'left' if offset[0] > 0 else 'right' if offset[0] < 0 else 'center'
            text = ax.annotate(ratio, points[item], xytext=offset, textcoords='offset points',
                               ha=horizontal, va='center', fontsize=6.3, color=STYLES[method][1],
                               bbox=dict(boxstyle='square,pad=.07', fc='white', ec='none', alpha=.94))
            box = text.get_window_extent(renderer).expanded(1.08, 1.08)
            if bounds.contains(*box.min) and bounds.contains(*box.max) and not any(
                box.overlaps(taken) for taken in occupied
            ):
                occupied.append(box)
                break
            text.remove()
        else:
            raise ValueError(f'No uncluttered ratio label position for {item}')


def pareto_figure(tables):
    fig = plt.figure(figsize=(3.5, 2.72))
    ax = fig.add_axes((.17, .19, .79, .65))
    points = {item: (100 * tables.summary[item]['none'], 100 * tables.summary[item]['average_erasure'])
              for item in GRID}
    nondominated = frontier(points)
    for method in ('mask', 'single', 'symmetric', 'targeted'):
        color, marker, line = STYLES[method][1:]
        coords = [points[item] for item in GRID if item[0] == method]
        ax.plot(*zip(*coords), color=color, marker=marker, linestyle='none' if method == 'mask' else line,
                markerfacecolor=color if method == 'targeted' else 'white', zorder=3)
    for item in nondominated:
        ax.scatter(*points[item], facecolors='none', edgecolors='#18242D', s=90, linewidths=.7, zorder=4)
    ax.set(xlabel='No erasure Top-1 (%)', ylabel='Mean erasure Top-1 (%)')
    ax.margins(x=.14, y=.17)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid()
    ax.tick_params(length=2, pad=2)
    fig.legend(handles=handles(('mask', 'single', 'symmetric', 'targeted')), ncol=2,
               loc='upper center', bbox_to_anchor=(.54, 1), columnspacing=1.8)
    fig.text(.54, .043, 'Plotted grid only; shared-head ablations omitted', ha='center', fontsize=6.3)
    label_points(fig, ax, points)
    return fig, sorted(nondominated)


def snr_figure(channels, ratio):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(7.16, 3.25))
    fig.subplots_adjust(left=.087, right=.99, top=.81, bottom=.16, wspace=.12, hspace=.40)
    for row_axes, channel in zip(axes, ('awgn', 'rayleigh')):
        for ax, endpoint, title in zip(row_axes, ('none', 'average_erasure', 'text'),
                                       ('No erasure', 'Mean erasure', 'Text erased')):
            for method, (_, color, marker, line) in STYLES.items():
                ax.plot(SNRS, [100 * value for value in curve(channels[channel], method, ratio, endpoint)],
                        color=color, marker=marker, linestyle=line,
                        markerfacecolor=color if method == 'targeted' else 'white')
            ax.set_title(f"{('AWGN' if channel == 'awgn' else 'Rayleigh')}  |  {title}", fontsize=8)
            ax.set_xticks(SNRS)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis='y')
            ax.tick_params(length=2, pad=2)
    fig.supxlabel('Nominal SNR (dB)', y=.04, fontsize=8)
    fig.supylabel('Top-1 accuracy (%)', x=.016, fontsize=8)
    fig.legend(handles=handles(STYLES), ncol=5, loc='upper center',
               bbox_to_anchor=(.515, 1.005), columnspacing=1.2)
    fig.text(.515, .90, f'{ratio} comparison  |  Mask-only: 8+0', ha='center', fontsize=7)
    return fig


def history_figure(rows):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.28))
    fig.subplots_adjust(left=.078, right=.982, top=.70, bottom=.26, wspace=.32)
    datasets = tuple(dict.fromkeys(row['dataset'] for row in rows))
    deltas = [row['delta_pp'] for row in rows]
    lower, upper = min(0, *deltas), max(0, *deltas)
    span = max(upper - lower, 1)
    for ax, dataset in zip(axes, datasets):
        subset = [row for row in rows if row['dataset'] == dataset]
        ax.axvline(0, color='#727C86', linewidth=.75, linestyle=':')
        for row in subset:
            targeted = row['candidate'] == 'targeted'
            center = 1 if row['endpoint'] == 'mean' else 0
            lane = center + ((-.14 if targeted else .14) if len(subset) == 4 else 0)
            delta = row['delta_pp']
            color = STYLES[row['candidate']][1]
            ax.hlines(lane, 0, delta, color=color, linewidth=1.15)
            ax.plot(delta, lane, marker='o' if targeted else 'D', color=color,
                    markerfacecolor=color if targeted else 'white', linestyle='none', markersize=4)
            offset = 5 if delta >= 0 else -5
            ax.annotate(f'{delta:+.2f}', (delta, lane), xytext=(offset, 0), textcoords='offset points',
                        ha='left' if delta >= 0 else 'right', va='center', color=color, fontsize=7)
        ax.set_title(f"{dataset}\n{subset[0]['metric']}", fontsize=8, linespacing=1.25)
        ax.set(xlim=(lower - .30 * span, upper + .30 * span), ylim=(-.46, 1.46), yticks=[0, 1])
        ax.set_yticklabels(['Text', 'Mean'] if ax is axes[0] else [])
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(axis='x')
        ax.tick_params(length=2, pad=2)
    fig.supxlabel('Gain over strongest available repeat (pp)', y=.06, fontsize=8)
    fig.legend(handles=handles(('joint', 'targeted')), ncol=2, loc='upper center',
               bbox_to_anchor=(.53, 1.01))
    return fig


def save(fig, output, name, pilot):
    if pilot:
        fig.text(.99, .006, 'PILOT SUBSETS', ha='right', va='bottom', fontsize=6, color='#75403A')
    for suffix in ('pdf', 'png'):
        fig.savefig(output / f'{name}.{suffix}', dpi=300)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--pilot', action='store_true', help='Read historical subsets; requires separate output')
    parser.add_argument('--snr-ratio', choices=('6+2', '4+4'), help='Fig. 2 ratio; default 4+4 (pilot: 6+2)')
    args = parser.parse_args(argv)
    if args.pilot and (args.output is None or (ROOT / 'figures').resolve() in
                       (args.output.resolve(), *args.output.resolve().parents)):
        parser.error('--pilot requires --output outside the paper figures/ directory')
    output = args.output or ROOT / 'figures'
    folder = args.results / 'upmc-food101'
    ratio = args.snr_ratio or ('6+2' if args.pilot else '4+4')
    try:
        channels = ({'awgn': load_pilot(folder), 'rayleigh': load_rayleigh_pilot(folder)}
                    if args.pilot else load_final(folder / 'final'))
        rows = historical_contrasts(args.results, channels['awgn'])
        setup_style()
        fig1, nondominated = pareto_figure(channels['awgn'])
        fig2, fig3 = snr_figure(channels, ratio), history_figure(rows)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f'Figure input/render error: {exc}\n')
    output.mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig1, 'fig1-food101-pareto'), (fig2, 'fig2-food101-snr'), (fig3, 'fig3-cross-dataset')):
        save(fig, output, name, args.pilot)
    with (output / 'fig3-data.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    inputs = {path for tables in channels.values() for path in tables.sources} | {
        args.results / 'mosei-d/bert/metrics.csv', args.results / 'mmimdb/link/metrics.csv',
    }
    manifest = dict(food101_scope='pilot_subset' if args.pilot else 'final_stage',
                    food101_test_samples=(3214 if args.pilot else
                                          json.loads((folder / 'final/audit.json').read_text(encoding='utf-8-sig'))['counts']['test']),
                    snr_db=SNRS, snr_figure_allocation=ratio, fig3_food101_allocation='6+2',
                    fig1_grid=GRID,
                    fig1_point_estimate_nondominated=nondominated,
                    source_sha256={path.relative_to(args.results).as_posix(): sha256(path.read_bytes()).hexdigest()
                                   for path in sorted(inputs)})
    (output / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f"Rendered {'PILOT SUBSETS' if args.pilot else 'FINAL-STAGE FOOD-101'} figures to {output}")


if __name__ == '__main__':
    main()

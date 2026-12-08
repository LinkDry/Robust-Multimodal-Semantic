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
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox


ROOT = Path(__file__).resolve().parents[1]
SNRS = (-6, 0, 6, 12)
RATIOS = ('7+1', '6+2', '5+3', '4+4')
OUTAGES = ('none', 'image', 'text')
FIELDS = (*OUTAGES, 'average_erasure', 'worst_erasure')
STYLES = {
    'mask': ('Mask-only', '#7F8C8D', 'v', '-.'),
    'single': ('Text repeat', '#E67E22', 's', '--'),
    'symmetric': ('Symmetric repeat', '#1F77B4', '^', '-.'),
    'joint': ('Shared summary', '#0F766E', 'D', '--'),
    'targeted': ('Ours', '#C0392B', 'o', '-'),
}
ANNOTATION_PT = 7.5
FONT = 'Times New Roman'
COLUMN_WIDTH = 3.45
DOUBLE_WIDTH = 7.16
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


def attach_intervals(rows, intervals):
    fields = ('dataset', 'endpoint', 'candidate', 'reference')
    indexed = unique((tuple(row[field] for field in fields), row) for row in intervals)
    expected = {tuple(row[field] for field in fields) for row in rows}
    if expected != indexed.keys() or len(expected) != len(rows):
        raise ValueError('Figure contrasts and 95% CI rows do not match')
    result = []
    for row in rows:
        interval = indexed[tuple(row[field] for field in fields)]
        point = float(interval['delta_pp'])
        if not isclose(point, row['delta_pp'], rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'95% CI point estimate differs from rendered contrast: {row}')
        low, high = (float(interval[field]) for field in ('ci95_low_pp', 'ci95_high_pp'))
        if not (isfinite(low) and isfinite(high) and low <= row['delta_pp'] <= high):
            raise ValueError(f'Invalid paired 95% CI for {row}')
        result.append(dict(row, ci95_low_pp=low, ci95_high_pp=high,
                           bootstrap_unit=interval.get('bootstrap_unit'), bootstrap_draws=interval.get('bootstrap_draws')))
    return result


def setup_style():
    font_manager.findfont(FONT, fallback_to_default=False)
    plt.rcParams.update({
        'font.family': FONT, 'font.size': 8, 'pdf.fonttype': 42, 'pdf.use14corefonts': False,
        'axes.spines.top': True, 'axes.spines.right': True, 'axes.spines.bottom': True,
        'axes.spines.left': True, 'axes.linewidth': .8, 'axes.edgecolor': 'black',
        'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.labelcolor': 'black',
        'text.color': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': .8, 'ytick.major.width': .8, 'xtick.top': True, 'ytick.right': True,
        'axes.axisbelow': True, 'grid.color': '#D9D9D9', 'grid.linestyle': '--',
        'grid.linewidth': .5, 'grid.alpha': .7,
        'legend.frameon': False, 'legend.fontsize': 8, 'figure.facecolor': 'white',
        'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.transparent': False,
    })


def line_style(method, connect=True):
    _, color, marker, line = STYLES[method]
    ours = method == 'targeted'
    return dict(color=color, marker=marker, linestyle=line if connect else 'none',
                linewidth=1.8 if ours else 1.2, markersize=6.5 if ours else 5.,
                markeredgewidth=.85, markerfacecolor=color if ours else 'white')


def handles(methods, labels=None, disconnected=()):
    return [Line2D([], [], label=labels[method] if labels else STYLES[method][0],
                   **line_style(method, connect=method not in disconnected)) for method in methods]


def label_points(fig, ax, points, corner):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels = {item: ax.transData.transform(coords) for item, coords in points.items()}
    occupied = [Bbox.from_bounds(px - 5., py - 5., 10., 10.) for px, py in pixels.values()]
    occupied.append(corner.get_window_extent(renderer).expanded(1.05, 1.18))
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
                               ha=horizontal, va='center', fontsize=ANNOTATION_PT,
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
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.82))
    fig.subplots_adjust(left=.16, right=.974, top=.866, bottom=.17)
    points = {item: (100 * tables.summary[item]['none'], 100 * tables.summary[item]['average_erasure'])
              for item in GRID}
    nondominated = frontier(points)
    for method in ('mask', 'single', 'symmetric', 'targeted'):
        coords = [points[item] for item in GRID if item[0] == method]
        ax.plot(*zip(*coords), **line_style(method, connect=method != 'mask'), zorder=3)
    for item in nondominated:
        ax.scatter(*points[item], facecolors='none', edgecolors='black', s=104, linewidths=.8, zorder=4)
    ax.set(xlabel='No erasure Top-1 (%)', ylabel='Mean erasure Top-1 (%)')
    ax.margins(x=.14, y=.17)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True)
    ax.tick_params(length=3, pad=2)
    methods = ('mask', 'single', 'symmetric', 'targeted')
    labels = dict(mask='Mask-only', single='Text repeat', symmetric='Sym. repeat', targeted='Ours')
    fig.legend(handles=handles(methods, labels, disconnected=('mask',)), ncol=len(methods),
               loc='upper center', bbox_to_anchor=(.5, .99), columnspacing=.95,
               handlelength=1.65, handletextpad=.4)
    corner = ax.text(.035, .953, 'Top-right is better', transform=ax.transAxes,
                     ha='left', va='top', fontsize=ANNOTATION_PT)
    label_points(fig, ax, points, corner)
    return fig, sorted(nondominated)


def snr_figure(channels, ratio):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(DOUBLE_WIDTH, 3.32))
    fig.subplots_adjust(left=.087, right=.982, top=.795, bottom=.166, wspace=.18, hspace=.38)
    for row_axes, channel in zip(axes, ('awgn', 'rayleigh')):
        for ax, endpoint, title in zip(row_axes, ('none', 'average_erasure', 'text'),
                                       ('No erasure', 'Mean erasure', 'Text erased')):
            for method in STYLES:
                ax.plot(SNRS, [100 * value for value in curve(channels[channel], method, ratio, endpoint)],
                        **line_style(method), zorder=4 if method == 'targeted' else 3)
            ax.set_title(f"{('AWGN' if channel == 'awgn' else 'Rayleigh')} | {title}")
            ax.set_xticks(SNRS)
            ax.margins(x=.075, y=.085)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(True)
            ax.tick_params(length=3, pad=2)
    fig.supxlabel('Nominal SNR (dB)', y=.046, fontsize=9)
    fig.supylabel('Top-1 accuracy (%)', x=.023, fontsize=9)
    fig.legend(handles=handles(STYLES), ncol=5, loc='upper center',
               bbox_to_anchor=(.5, .99), columnspacing=1.5, handlelength=2.3)
    fig.text(.5, .878, f'{ratio} comparison  |  Mask-only: 8+0', ha='center', fontsize=ANNOTATION_PT)
    return fig


def history_figure(rows):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(DOUBLE_WIDTH, 2.6))
    fig.subplots_adjust(left=.089, right=.983, top=.74, bottom=.20, wspace=.18)
    datasets = tuple(dict.fromkeys(row['dataset'] for row in rows))
    lower = min(0, *(row['ci95_low_pp'] for row in rows))
    upper = max(0, *(row['ci95_high_pp'] for row in rows))
    span = max(upper - lower, 1.0)
    bar_styles = {'joint': dict(facecolor='white', edgecolor=STYLES['joint'][1], hatch='///'),
                  'targeted': dict(facecolor=STYLES['targeted'][1], edgecolor='black')}
    for ax, dataset in zip(axes, datasets):
        subset = [row for row in rows if row['dataset'] == dataset]
        grouped = len({row['candidate'] for row in subset}) > 1
        for row in subset:
            method = row['candidate']
            center = 0 if row['endpoint'] == 'mean' else 1
            location = center + ((.2 if method == 'targeted' else -.2) if grouped else 0)
            delta = row['delta_pp']
            low, high = row['ci95_low_pp'], row['ci95_high_pp']
            ax.bar(location, delta, width=.34 if grouped else .40, linewidth=.8,
                   yerr=[[delta-low], [high-delta]], capsize=2., **bar_styles[method],
                   error_kw=dict(ecolor='black', elinewidth=.8, capthick=.8, zorder=5), zorder=3)
            ax.annotate(f'{delta:+.2f}', (location, high if delta >= 0 else low),
                        xytext=(0, 4 if delta >= 0 else -4), textcoords='offset points',
                        ha='center', va='bottom' if delta >= 0 else 'top', fontsize=ANNOTATION_PT)
        ax.axhline(0, color='black', linewidth=.8, linestyle='--', zorder=4)
        ax.set_title(f"{dataset}\n{subset[0]['metric']}", linespacing=1.10)
        ax.set(xlim=(-.52, 1.52), ylim=(lower-.18*span, upper+.18*span))
        ax.set_xticks([0, 1], ['Mean erasure', 'Text erased'])
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(True, axis='y')
        ax.tick_params(length=3, pad=2)
    fig.supylabel('Gain over strongest repeat (pp)', x=.025, fontsize=9)
    fig.legend(handles=[Patch(**bar_styles[method], linewidth=.8, label=STYLES[method][0])
                        for method in ('joint', 'targeted')], ncol=2, loc='upper center',
               bbox_to_anchor=(.5, .986), handletextpad=.6, columnspacing=1.8)
    return fig


def save(fig, output, name, pilot):
    if pilot:
        fig.text(.99, .006, 'PILOT SUBSETS', ha='right', va='bottom', fontsize=ANNOTATION_PT)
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
    interval_path = args.results / 'figure-ci' / ('cross-dataset-pilot.csv' if args.pilot else 'cross-dataset-final.csv')
    try:
        channels = ({'awgn': load_pilot(folder), 'rayleigh': load_rayleigh_pilot(folder)}
                    if args.pilot else load_final(folder / 'final'))
        rows = attach_intervals(historical_contrasts(args.results, channels['awgn']), read_csv(interval_path))
        setup_style()
        fig1, nondominated = pareto_figure(channels['awgn'])
        fig2, fig3 = snr_figure(channels, ratio), history_figure(rows)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f'Figure input/render error: {exc}\n')
    output.mkdir(parents=True, exist_ok=True)
    for fig, name in ((fig1, 'fig1-food101-pareto'), (fig2, 'fig2-food101-snr'), (fig3, 'fig3-cross-dataset')):
        save(fig, output, name, args.pilot)
    with (output / 'fig3-data.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    inputs = {path for tables in channels.values() for path in tables.sources} | {interval_path,
        args.results / 'mosei-d/bert/metrics.csv', args.results / 'mmimdb/link/metrics.csv',
    }
    manifest = dict(food101_scope='pilot_subset' if args.pilot else 'final_stage',
                    food101_test_samples=(3214 if args.pilot else
                                          json.loads((folder / 'final/audit.json').read_text(encoding='utf-8-sig'))['counts']['test']),
                    snr_db=SNRS, snr_figure_allocation=ratio, fig3_food101_allocation='6+2',
                    figure_style=dict(font=FONT, pdf_fonttype=42, dpi=300, widths_in=(COLUMN_WIDTH, DOUBLE_WIDTH)),
                    fig1_grid=GRID,
                    fig1_point_estimate_nondominated=nondominated,
                    source_sha256={path.relative_to(args.results).as_posix(): sha256(path.read_bytes()).hexdigest()
                                   for path in sorted(inputs)})
    (output / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(f"Rendered {'PILOT SUBSETS' if args.pilot else 'FINAL-STAGE FOOD-101'} figures to {output}")


if __name__ == '__main__':
    main()

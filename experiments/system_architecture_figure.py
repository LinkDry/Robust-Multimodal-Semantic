"""Render the IEEE system schematic with one verified Food-101 test image."""

import argparse
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path, PurePosixPath
import re
import textwrap

import matplotlib

matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath
import numpy as np
from PIL import Image, ImageOps

from experiments.food101_full_test import RangeFiles, decode_image


FONT = 'Times New Roman'
WIDTH, HEIGHT = 7.16, 2.85
MODULE, NOTE, ZONE = 8, 7.5, 8.5
INK = '#20242B'
RED = '#C0392B'
IMAGE = '#E8F1FA'
TEXT = '#EBF7EE'
SIDE = '#FDEDEC'
FUSION = '#F3E8FF'
FILENAME = 'fig0-system-architecture'


@dataclass(frozen=True)
class Sample:
    photo: Image.Image
    title: str
    category: str
    prediction: str
    provenance: dict


def square_photo(image):
    return ImageOps.fit(image.convert('RGB'), (420, 420), method=Image.Resampling.LANCZOS)


def visual_score(photo):
    rgb = np.asarray(photo.resize((144, 144), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    rgb = rgb[20:-20, 20:-20]
    gray = rgb @ np.asarray([.299, .587, .114])
    contrast = np.quantile(gray, .92) - np.quantile(gray, .08)
    detail = np.minimum(np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean(), .18)
    color = (rgb.max(axis=-1) - rgb.min(axis=-1)).mean()
    clipping = ((gray < .025) | (gray > .975)).mean()
    return float(contrast + 1.25 * detail + .38 * color - .75 * clipping)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def choose_sample(root):
    titles = read_json(root/'text.json')
    classes = {int(value): name for name, value in read_json(root/'class_idx.json').items()}
    archive = root/'full-test-ranges'
    ranges = read_json(archive/'done.json')
    reader = RangeFiles(archive, ranges['chunk'], ranges['stop'])
    with np.load(root/'full-test/features.npz', allow_pickle=False) as cache:
        valid = dict(zip(cache['ids'].tolist(), cache['file_hashes'].tolist(), strict=True))
    entries = []
    target_classes = {'ramen', 'pizza', 'tiramisu'}
    for row in read_json(root/'zip-index.json'):
        path = PurePosixPath(row[0])
        if path.name not in valid or path.parent.name not in target_classes or path.parts[2] != 'test':
            continue
        title = ' '.join(html.unescape(titles[path.name]).split())
        if 7 <= len(title) <= 37 and title.isascii() and 2 <= len(title.split()) <= 7:
            if max(map(len, textwrap.wrap(title, width=16))) <= 16:
                entries.append((row, path, title))
    best = None
    candidate_count = 0
    for row, path, title in sorted(entries, key=lambda entry: entry[0][1]):
        encoded = reader.member(row)
        checksum = hashlib.sha256(encoded).hexdigest()
        if checksum != valid[path.name]:
            raise ValueError(f'Image differs from the locked test record: {path.name}')
        image, _ = decode_image(encoded)
        if min(image.size) < 180:
            continue
        photo = square_photo(image)
        score = visual_score(photo)
        candidate_count += 1
        if best is None or score > best[0]:
            best = score, path, title, photo, checksum
    if best is None:
        raise ValueError('No verified short-title test photo matches the requested categories')
    score, path, title, photo, checksum = best
    with np.load(root/'final-experiments/predictions.npz', allow_pickle=False) as predictions:
        indices = np.flatnonzero(predictions['ids'] == path.name)
        if len(indices) != 1:
            raise ValueError('No unique recorded prediction for the selected sample')
        index = int(indices[0])
        predicted = int(predictions['awgn_4_4_targeted'][0, 2, 3, 0, index])
        category = classes[int(predictions['labels'][index])]
    if category != path.parent.name:
        raise ValueError('Recorded class does not match the selected sample')
    provenance = dict(sample=path.name, original_title=title, dataset='UPMC Food-101 locked test split',
                      class_name=category, prediction=classes[predicted], original_image_sha256=checksum,
                      archive_revision=ranges['revision'], candidates_scored=candidate_count, visual_score=score,
                      prediction_condition=dict(method='targeted', ratio='4+4', channel='AWGN', outage='text',
                                                snr_db=12, training_seed=11, noise_draw_index=0),
                      width_in=WIDTH, height_in=HEIGHT, font=FONT, pdf_fonttype=42, dpi=300)
    return Sample(photo, title, category, classes[predicted], provenance)


def render(sample):
    font_manager.findfont(FONT, fallback_to_default=False)
    matplotlib.rcParams.update({'font.family': FONT, 'pdf.fonttype': 42, 'pdf.use14corefonts': False,
                                'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
                                'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
                                'mathtext.fallback': None})
    figure = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white')
    canvas = figure.add_axes((0, 0, 1, 1), xlim=(0, WIDTH*72), ylim=(0, HEIGHT*72), aspect='equal')
    canvas.set_axis_off()
    blue, green, amber, lilac = IMAGE, TEXT, '#F6EDD3', FUSION
    ink = '#242424'

    def label(xpos, ypos, words, size=MODULE, *, color=ink, italic=False, bold=False, **kwargs):
        return canvas.text(xpos, ypos, words, ha=kwargs.pop('ha', 'center'), va='center',
                           fontsize=size, color=color, fontstyle='italic' if italic else 'normal',
                           fontweight='bold' if bold else 'normal', linespacing=.99, zorder=7, **kwargs)

    def frame(left, bottom, width, height, *, fill='white', edge=ink, dashed=False, radius=2,
              weight=.65, tag=None, layer=3):
        patch = FancyBboxPatch((left, bottom), width, height,
                               boxstyle=f'round,pad=0,rounding_size={radius}', facecolor=fill,
                               edgecolor=edge, linewidth=weight, linestyle=(0, (5, 3)) if dashed else '-',
                               zorder=layer, gid=tag)
        canvas.add_patch(patch)
        return patch

    def wire(*points, arrow=True, color=ink, dashed=False, weight=.7):
        for index, (start, stop) in enumerate(zip(points, points[1:])):
            if start[0] != stop[0] and start[1] != stop[1]:
                raise ValueError(f'Non-orthogonal signal route: {points}')
            style = (0, (3.1, 1.9)) if dashed else '-'
            if index == len(points)-2 and arrow:
                canvas.add_patch(FancyArrowPatch(start, stop, arrowstyle='-|>', mutation_scale=5.6,
                                                 linewidth=weight, linestyle=style, color=color,
                                                 shrinkA=0, shrinkB=0, zorder=5))
            else:
                canvas.plot([start[0], stop[0]], [start[1], stop[1]], color=color,
                            linewidth=weight, linestyle=style, solid_capstyle='butt', zorder=4)

    def dot(xpos, ypos, color=ink):
        canvas.add_patch(Circle((xpos, ypos), 1.05, facecolor=color, edgecolor='none', zorder=6))

    upper, lower = 139, 55
    middle = (upper + lower) / 2
    neutral = '#F2F1EB'
    erased_ink = '#62666A'
    for key, title, center in (('source', 'Source Space', 34), ('tx', 'Transmitter', 186),
                               ('channel', 'Parallel Wireless Channels', 354), ('rx', 'Receiver', 459)):
        label(center, 189, title, ZONE, bold=True, gid=f'zone-{key}')
    for left, right in ((70, 301), (305, 403), (407, 512)):
        frame(left, 18, right-left, 158, dashed=True, edge='#626262', radius=5, layer=0, weight=.60)

    label(251, 166, r'$K=16,\ E=16$', NOTE)
    label(354, 166, 'AWGN / Rayleigh', NOTE, italic=True)

    card_left, card_width = 7, 54
    for row, tag in ((upper, 'photo'), (lower, 'title')):
        canvas.add_patch(Rectangle((card_left, row-card_width/2), card_width, card_width,
                                   facecolor='none', edgecolor='black', linewidth=.72,
                                   zorder=6, gid=f'source-{tag}-frame'))
    zoom = card_width / sample.photo.width
    canvas.add_artist(AnnotationBbox(OffsetImage(np.asarray(sample.photo), zoom=zoom,
                                                interpolation='antialiased'), (34, upper),
                                     frameon=False, pad=0, zorder=3))
    title_lines = ['']
    title_font = font_manager.FontProperties(family=FONT)
    for word in sample.title.split():
        candidate = (title_lines[-1] + ' ' + word).strip()
        measured = TextPath((0, 0), candidate, size=MODULE, prop=title_font).get_extents().width
        if title_lines[-1] and measured > card_width - 7:
            title_lines.append(word)
        else:
            title_lines[-1] = candidate
    label(34, lower, '\n'.join(title_lines), MODULE, gid='source-title-text')

    for row, stream, backbone, stem, fill in ((upper, 'image', 'Frozen CLIP\nViT-B/32', 'Img Enc', blue),
                                              (lower, 'text', 'Frozen\nBERT-small', 'Txt Enc', green)):
        wire((card_left+card_width,row), (75,row))
        canvas.add_patch(Polygon([(75,row-13),(122,row-18),(122,row+18),(75,row+13)],
                                 closed=True, facecolor=fill, edgecolor=ink, linewidth=.7, zorder=3))
        label(98, row, backbone)
        wire((122,row), (128,row))
        frame(128, row-18, 14, 36, fill=fill)
        label(135, row, stem, rotation=90)
        wire((142,row), (233,row))
        lane = 'I' if stream == 'image' else 'T'
        label(155, row+6, rf'$z_{{\mathrm{{{lane}}}}}$', NOTE)
        port = middle+5.5 if stream == 'image' else middle-5.5
        dot(148, row)
        wire((148,row), (148,port), (154,port))

        slot_width, packet_left = 4.5, 233
        for index in range(8):
            segment = 'local' if index < 4 else 'side'
            canvas.add_patch(Rectangle((packet_left+slot_width*index, row-4.5), slot_width, 9,
                                       facecolor=fill if index < 4 else '#F5C8BF', edgecolor=ink if index < 4 else RED,
                                       linewidth=.52, zorder=3, gid=f'packet-{stream}-{segment}-{index%4}'))
        if stream == 'image':
            label(242, row+11, 'Local', NOTE)
            label(260, row+11, 'Side', NOTE, color=RED)
        wire((269,row), (277,row))
        frame(277,row-23.5,15,47,fill=neutral,tag='power-norm-'+stream)
        label(284.5,row,'Power Norm',MODULE,rotation=90)
        wire((292,row), (323,row))

    frame(154,middle-14,66,28,fill=SIDE,edge=RED,weight=.95,tag='summary-feature-block')
    label(187,middle,'Cross-Link\nSemantic Summary',MODULE)
    wire((220,middle), (224,middle), arrow=False, color=RED)
    dot(224,middle,RED)
    for head_y, row, stream, lane in ((middle+12, upper, 'image','I'), (middle-12, lower, 'text','T')):
        wire((224,middle), (224,head_y), (232,head_y), color=RED)
        frame(232,head_y-6,17,12,fill=SIDE,edge=RED,tag=f'summary-head-{stream}')
        label(240.5,head_y,rf'$g_{{\mathrm{{{lane}}}}}$',MODULE)
        tip = row-4.5 if row == upper else row+4.5
        wire((249,head_y), (260,head_y), (260,tip), color=RED)

    for row, number, stream, present in ((upper, 1, 'image', True), (lower, 2, 'text', False)):
        label(315.5, row+7, rf'$h_{number}x_{number}$', NOTE)
        canvas.add_patch(Circle((328,row),5,facecolor='white',edgecolor=ink,linewidth=.7,zorder=3))
        label(328, row, '+', MODULE)
        label(328, row+15, rf'$n_{number}$', NOTE)
        wire((328,row+11), (328,row+5))
        wire((333,row), (366,row))
        gate_x, radius = 372, 6
        canvas.add_patch(Circle((gate_x,row),radius,facecolor='white',edgecolor=ink,linewidth=.7,
                                zorder=3,gid=f'mask-node-{stream}'))
        label(gate_x,row,'×',MODULE)
        label(gate_x,row+15.5,rf'$m_{number}={int(present)}$',NOTE)
        wire((gate_x,row+12), (gate_x,row+radius))
        wire((gate_x+radius,row), (418,row), color=ink if present else erased_ink)
        if not present:
            label(372,row-13,'Link Erasure',NOTE,color=erased_ink,italic=True)
            label(393,row+6,'0',NOTE,color=erased_ink)

    frame(418, lower-6, 26, upper-lower+12, fill=lilac)
    label(431,middle,'Mask + Concat',MODULE,rotation=90)
    wire((444,middle), (451,middle))
    frame(451,middle-21,15,42,fill=amber)
    label(458.5,middle,'Classifier',MODULE,rotation=90)
    wire((466,middle), (478,middle))
    for shift in (3,1.5,0):
        frame(478+shift,middle-7-shift,28,14,fill='white',radius=.7,weight=.65)
    label(492,middle,sample.prediction.replace('_',' ').title(),MODULE,bold=True)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/upmc-food101'))
    parser.add_argument('--output', type=Path, default=Path('figures'))
    args = parser.parse_args()
    sample = choose_sample(args.root)
    figure = render(sample)
    args.output.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output/f'{FILENAME}.pdf', dpi=300, facecolor='white')
    figure.savefig(args.output/f'{FILENAME}.png', dpi=300, facecolor='white')
    plt.close(figure)
    (args.root/'system-architecture-sample.json').write_text(
        json.dumps(sample.provenance, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(sample.provenance, ensure_ascii=False))


if __name__ == '__main__':
    main()

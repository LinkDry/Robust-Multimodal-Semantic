import unittest

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnnotationBbox

from experiments import system_architecture_figure as architecture


class SystemArchitectureFigureTest(unittest.TestCase):
    def test_crop_is_square_and_visual_ranking_prefers_detail(self):
        plain = Image.new('RGB', (240, 180), '#868686')
        gradient = np.indices((180, 240)).sum(axis=0)//12%2
        patterned = Image.fromarray(np.repeat((40+150*gradient).astype('uint8')[..., None], 3, axis=2))
        thumbnail = architecture.square_photo(patterned)
        self.assertEqual(thumbnail.size, (420, 420))
        self.assertGreater(architecture.visual_score(thumbnail), architecture.visual_score(architecture.square_photo(plain)))

    def test_render_spans_four_zones_and_uses_requested_canvas(self):
        sample = architecture.Sample(Image.new('RGB', (420, 420)), 'An Original Title', 'ramen', 'ramen', {})
        figure = architecture.render(sample)
        self.addCleanup(plt.close, figure)
        np.testing.assert_allclose(figure.get_size_inches(), [7.16, 2.85])
        strings = ' '.join(' '.join(text.get_text().split()) for text in figure.axes[0].texts)
        for required in ('An Original Title', 'Transmitter', 'Parallel Wireless Channels', 'Receiver',
                         'Cross-Link Semantic', 'Mask + Concat', 'Link Erasure', 'Power Norm', 'Ramen',
                         'AWGN / Rayleigh', r'$K=16,\ E=16$'):
            self.assertIn(required, strings)
        for redundant in ('Fixed budget', 'Task decoding', 'tied heads', 'Per link:', 'Ideal Rx EQ',
                          'Hard mask', 'Training only', 'L_{', 'Gated Fusion'):
            self.assertNotIn(redundant, strings)
        self.assertEqual(sum(isinstance(artist, AnnotationBbox) for artist in figure.axes[0].artists), 1)

    def test_integrated_heads_and_physical_symbol_count(self):
        sample = architecture.Sample(Image.new('RGB', (420, 420)), 'Homemade pizza recipes', 'pizza', 'pizza', {})
        figure = architecture.render(sample)
        self.addCleanup(plt.close, figure)
        axis = figure.axes[0]
        tags = [artist.get_gid() for artist in axis.get_children() if artist.get_gid()]
        for stream in ('image', 'text'):
            for segment in ('local', 'side'):
                self.assertEqual(sum(tag.startswith(f'packet-{stream}-{segment}-') for tag in tags), 4)
        self.assertIn('summary-feature-block', tags)
        for stream in ('image', 'text'):
            self.assertIn(f'summary-head-{stream}', tags)
            self.assertIn(f'mask-node-{stream}', tags)
        by_id = {artist.get_gid(): artist for artist in axis.get_children() if artist.get_gid()}
        self.assertEqual(by_id['source-photo-frame'].get_width(), by_id['source-title-frame'].get_width())
        self.assertEqual(by_id['source-photo-frame'].get_edgecolor(), by_id['source-title-frame'].get_edgecolor())
        figure.canvas.draw()
        card = by_id['source-title-frame'].get_window_extent()
        title = by_id['source-title-text'].get_window_extent(figure.canvas.get_renderer())
        self.assertTrue(card.contains(*title.min) and card.contains(*title.max))
        for stream in ('image', 'text'):
            self.assertEqual(by_id['summary-feature-block'].get_edgecolor(), by_id[f'summary-head-{stream}'].get_edgecolor())
            self.assertEqual(by_id[f'summary-head-{stream}'].get_edgecolor(), by_id[f'packet-{stream}-side-0'].get_edgecolor())
            self.assertNotEqual(by_id[f'packet-{stream}-side-0'].get_facecolor(), by_id[f'packet-{stream}-local-0'].get_facecolor())
        headers = [by_id[f'zone-{name}'] for name in ('source', 'tx', 'channel', 'rx')]
        self.assertEqual(len({(text.get_fontsize(), text.get_fontweight(), text.get_fontstyle(),
                               text.get_position()[1]) for text in headers}), 1)
        texts = [text.get_text() for text in axis.texts]
        self.assertFalse(any(text.startswith(('(a)', '(b)', '(c)')) or 'UPMC Food-101' in text for text in texts))

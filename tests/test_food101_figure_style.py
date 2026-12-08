import unittest

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.container import BarContainer
from matplotlib.colors import to_hex

from experiments import food101_paper_figures as figures


class PaperFigureStyleTest(unittest.TestCase):
    def setUp(self):
        self.style = matplotlib.rc_context()
        self.style.__enter__()
        self.addCleanup(self.style.__exit__, None, None, None)
        self.addCleanup(plt.close, 'all')
        figures.setup_style()

    def test_font_and_line_style(self):
        self.assertEqual(matplotlib.rcParams['font.family'], ['Times New Roman'])
        self.assertEqual(matplotlib.rcParams['axes.labelsize'], 9)
        self.assertEqual(matplotlib.rcParams['legend.fontsize'], 8)
        self.assertEqual(matplotlib.rcParams['pdf.fonttype'], 42)
        methods = ('mask', 'single', 'symmetric', 'joint', 'targeted')
        lines = figures.handles(methods)
        self.assertEqual(len({line.get_marker() for line in lines}), len(methods))
        self.assertEqual(lines[-1].get_color(), '#C0392B')
        self.assertEqual(lines[-1].get_markerfacecolor(), '#C0392B')
        self.assertEqual(lines[-1].get_linewidth(), 1.8)
        self.assertEqual(lines[-1].get_markersize(), 6.5)
        for line in lines[:-1]:
            self.assertEqual(line.get_linewidth(), 1.2)

    def test_histogram_uses_ci_and_exact_canvas(self):
        data = [dict(dataset=dataset, metric='Top-1', endpoint=endpoint, candidate='joint',
                     delta_pp=.2, ci95_low_pp=-.1, ci95_high_pp=.4)
                for dataset in ('One', 'Two', 'Three') for endpoint in ('mean', 'text')]
        figure = figures.history_figure(data)
        self.assertAlmostEqual(figure.get_figwidth(), 7.16)
        self.assertAlmostEqual(figure.subplotpars.wspace, .18)
        for axis in figure.axes:
            bars = [container for container in axis.containers if isinstance(container, BarContainer)]
            self.assertTrue(bars and all(container.errorbar.has_yerr for container in bars))
            self.assertTrue(any(line.get_linestyle() == '--' and list(line.get_ydata()) == [0, 0]
                                for line in axis.lines))
            for spine in axis.spines.values():
                self.assertTrue(spine.get_visible())
                self.assertEqual(spine.get_linewidth(), .8)
                self.assertEqual(to_hex(spine.get_edgecolor()), '#000000')

    def test_ci_point_must_match_rendered_contrast(self):
        row = dict(dataset='One', endpoint='mean', candidate='joint', reference='single', delta_pp=.2)
        interval = dict(row, delta_pp=.3, ci95_low_pp=-.1, ci95_high_pp=.4)
        with self.assertRaisesRegex(ValueError, 'point estimate'):
            figures.attach_intervals([row], [interval])

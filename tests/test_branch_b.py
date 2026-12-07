import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from experiments import branch_b as exp


class BranchBTest(unittest.TestCase):
    def test_states_and_symbol_budget(self):
        self.assertEqual(len(exp.STATES), 21)
        for missing, snr_first, snr_second in exp.STATES:
            self.assertEqual(max(snr_first, snr_second), 12)
            for first in exp.GRID:
                allocation = exp.budget(missing, first)
                self.assertEqual(allocation[missing], 0)
                self.assertEqual(sum(allocation), 16)
                self.assertEqual(sum(value > 0 for value in allocation), 2)

    def test_exact_energy_and_common_awgn_prefix(self):
        phase = torch.linspace(-4, 4, 72).reshape(2, 3, 12)
        noise = torch.randn(2, 3, 12, 2, generator=torch.Generator().manual_seed(49))
        snr = torch.tensor([[12., 0., -6.], [0., 12., 6.]])
        low = torch.tensor([[8, 0, 8], [8, 0, 8]])
        high = torch.tensor([[12, 0, 4], [12, 0, 4]])
        tx_low, rx_low, mask_low = exp.link(phase, low, snr, noise)
        for uses in (low, high):
            tx, rx, active = exp.link(phase, uses, snr, noise)
            torch.testing.assert_close(tx.square().sum((-1, -2)), uses.float())
            torch.testing.assert_close(tx.square().sum(-1), active.float())
            torch.testing.assert_close((rx - tx).masked_select(active.unsqueeze(-1)),
                                       (noise * (10 ** (-snr / 10) / 2).sqrt()[..., None, None])
                                       .masked_select(active.unsqueeze(-1)))
            self.assertEqual(int(torch.count_nonzero(rx[~active])), 0)
            overlap = active & mask_low
            self.assertTrue(torch.equal(tx[overlap], tx_low[overlap]))
            self.assertTrue(torch.equal(rx[overlap], rx_low[overlap]))

    def test_missing_source_cannot_influence_predictions(self):
        codec = exp.Codec((4, 3, 2)).eval()
        features = (torch.zeros(2, 4), torch.zeros(2, 3), torch.zeros(2, 2))
        args = (torch.tensor([[0, 8, 8], [0, 12, 4]]), torch.zeros(2, 3), torch.zeros(2, 3, 12, 2))
        self.assertTrue(torch.equal(codec(features, *args), codec((features[0] + 120, *features[1:]), *args)))

    def test_schedule_uses_dev_mae_and_conditional_vs_static(self):
        scores = {(state, first): dict(mae=1. if first == 8 else 2., acc2=0.99 if first == 6 else 0.7)
                  for state in exp.STATES for first in exp.GRID}
        state = (0, 12, -6)
        scores[state, 10]['mae'] = 0.8
        by_policy = exp.select_policies(scores, [2, 0, 1])
        self.assertEqual(by_policy['fixed'][state], 4)
        self.assertEqual(by_policy['equal'][state], 8)
        self.assertEqual(by_policy['dev_static'][state], 8)
        self.assertEqual(by_policy['oracle'][state], 10)
        self.assertEqual(by_policy['oracle'][(0, -6, 12)], 8)

    def test_grouped_intervals_with_neutral_and_paired_difference(self):
        videos = np.array(['v1', 'v1', 'v2', 'v2'])
        targets = np.array([-1, 1, 0, -1], dtype=np.float32)
        ref = targets + .25
        clf = exp.cluster_sampler(videos, 100)
        np.testing.assert_allclose(clf.interval(exp.task_values(targets, ref) - exp.task_values(targets, targets),
                                               targets), [[0, 0], [.25, .25]])

    def test_bert_cache_option_requires_full_dataset(self):
        minimal = ['--output', 'unused']
        self.assertIsNone(exp.parse_args(minimal).bert_cache)
        self.assertEqual(exp.parse_args([*minimal, '--bert-cache', 'cache.npz']).bert_cache, Path('cache.npz'))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            exp.parse_args([*minimal, '--bert-cache', 'cache.npz', '--limit', '16'])


if __name__ == '__main__':
    unittest.main()

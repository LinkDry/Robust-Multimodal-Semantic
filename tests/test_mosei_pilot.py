import unittest

import numpy as np
import torch

from experiments import mosei_pilot as pilot


class PilotTest(unittest.TestCase):
    def test_awgn_and_pilots_use_separate_samples(self):
        rng = torch.Generator().manual_seed(19)
        latent = pilot.power_norm(torch.randn(12000, 3, 16, generator=rng))
        self.assertAlmostEqual(latent.square().mean().item(), 0.5, places=4)
        noise = torch.randn(latent.shape, generator=rng)
        pilots = torch.randn(latent.shape, generator=rng)
        received, gain = pilot.link(latent, torch.zeros(12000, 3), noise, pilots)
        self.assertAlmostEqual((received - latent).square().mean().item(), 0.5, places=2)
        self.assertLess(abs(gain.mean().item() - 0.5), 0.06)
        self.assertAlmostEqual(pilot.power_norm(torch.zeros(1, 3, 16)).sum().item(), 0)

    def test_source_and_link_accounting_distinct(self):
        mask = torch.tensor([[True, False, True], [True, True, True]])
        self.assertEqual(pilot.symbol_counts(mask, 'source').tolist(), [32, 48])
        self.assertEqual(pilot.symbol_counts(mask, 'erasure').tolist(), [48, 48])

    def test_missing_latents_cannot_change_task_input(self):
        initial = torch.ones(2, 3, 16)
        mask = torch.tensor([[True, False, True], [False, True, False]])
        poisoned = torch.where(mask.unsqueeze(-1), initial, torch.full_like(initial, float('nan')))
        completer = pilot.Completer()
        gain = torch.full((2, 3), 0.4)
        for variant in ('mask', 'gate', 'fill', 'fill_aug'):
            first = pilot.task_input(initial, mask, gain, variant, completer)
            second = pilot.task_input(poisoned, mask, gain, variant, completer)
            torch.testing.assert_close(first, second)
        masked = pilot.task_input(initial, mask, gain, 'mask', completer)
        gated = pilot.task_input(initial, mask, gain, 'gate', completer)
        torch.testing.assert_close(gated[:, :48], 0.4 * masked[:, :48])

    def test_test_metrics_keep_neutral_in_mae(self):
        targets = np.array([-1, 0, 1, -1])
        predicted = np.array([-2, 2, 2, 1])
        stats = pilot.metrics(predicted, targets)
        self.assertAlmostEqual(stats['acc2'], 2 / 3)
        self.assertAlmostEqual(stats['mae'], 1.5)

    def test_paired_bootstrap_constant_difference(self):
        differences = np.array([2., 2., 2., 2.])
        groups = np.array(['a', 'a', 'a', 'b'])
        result = pilot.cluster_ci(differences, groups, seed=3, draws=30)
        self.assertEqual(result, [2., 2.])


if __name__ == '__main__':
    unittest.main()

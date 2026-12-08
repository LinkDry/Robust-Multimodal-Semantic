import unittest

import torch

from experiments.mmimdb_d import Codec
from experiments.upmc_food101 import outage_losses


class TargetedSummaryTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = Codec((8, 12), 3, 'targeted')
        self.image = torch.randn(5, 8)
        self.text = torch.randn(5, 12)
        self.targets = torch.tensor([0, 1, 2, 0, 2])

    def test_independent_summary_heads_keep_energy_and_capacity(self):
        self.assertEqual(self.model.extra, (2, 2))
        signal = self.model.transmit(self.image, self.text)
        self.assertEqual(signal.shape, (5, 2, 16))
        torch.testing.assert_close(signal[..., :12].square().sum(-1), torch.full((5, 2), 6.))
        torch.testing.assert_close(signal[..., 12:].square().sum(-1), torch.full((5, 2), 2.))
        independent = sum(p.numel() for p in self.model.parameters())
        shared = sum(p.numel() for p in Codec((8, 12), 3, 'joint').parameters())
        self.assertEqual(independent, shared + 4)
        self.assertFalse(torch.equal(signal[:, 0, -4:], signal[:, 1, -4:]))

    def test_outage_losses_only_update_surviving_summary(self):
        signal = self.model.transmit(self.image, self.text)
        losses = outage_losses(self.model, signal, self.targets)
        self.assertEqual(losses.shape, (3,))
        heads = tuple(head[-1].weight for head in self.model.evidence)
        expected = [(True, True), (False, True), (True, False)]
        for loss, present in zip(losses, expected, strict=True):
            gradients = torch.autograd.grad(loss, heads, retain_graph=True)
            self.assertEqual(tuple(bool(g.abs().sum()) for g in gradients), present)

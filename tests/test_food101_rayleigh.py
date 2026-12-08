import unittest

import torch

from experiments.food101_rayleigh import flat_fading, matched_draws


class RayleighChannelTest(unittest.TestCase):
    def test_complex_phase_noise_and_equalized_scaling(self):
        signal = torch.tensor([[[1., 0., 0., 1.], [2., 1., 3., 0.]]])
        fading = torch.tensor([[[0., 1.], [2., 0.]]])
        noise = torch.tensor([[[0., 2., -2., 0.], [0., 0., 0., 0.]]])
        expected = torch.tensor([[[(1+2**.5)/2, 0., 0., (1+2**.5)/2], [1.6, .8, 2.4, 0.]]])
        torch.testing.assert_close(flat_fading(signal, torch.tensor([0.]), noise, fading), expected)

    def test_null_fade_is_finite_and_zero(self):
        signal = torch.ones((4, 2, 16))
        output = flat_fading(signal, torch.full((4,), 12.), signal, torch.zeros((4, 2, 2)))
        torch.testing.assert_close(output, torch.zeros_like(output))

    def test_common_draws_are_reproducible_and_independent_across_links(self):
        signal = torch.ones((16000, 2, 16))
        first = matched_draws(signal, 963)
        second = matched_draws(signal, 963)
        for actual, expected in zip(first, second, strict=True):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(first[1].shape, (16000, 2, 2))
        self.assertLess(abs(first[1].square().sum(-1).mean().item()-1), .03)
        self.assertLess(abs((first[1][:, 0]*first[1][:, 1]).mean().item()), .025)

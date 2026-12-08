import unittest

import numpy as np
import torch

from experiments.food101_pareto import (
    AllocationCodec, audit_signal, grid, nondominated, result_metrics,
)
from experiments.mmimdb_d import Codec


class Food101ParetoTest(unittest.TestCase):
    def setUp(self):
        self.features = (torch.randn(5, 8), torch.randn(5, 12))

    def test_grid_sends_exact_slot_budgets(self):
        self.assertEqual(len(grid()), 13)
        self.assertEqual(len(set(grid())), 13)
        self.assertEqual(grid().count(('mask', 0)), 1)
        for method, slots in grid():
            with self.subTest(method=method, slots=slots):
                model = AllocationCodec((8, 12), 101, method, slots)
                expected = (slots, slots if method != 'single' else 0)
                self.assertEqual(model.extra, expected)
                signal = model.transmit(*self.features)
                self.assertEqual(signal.shape, (5, 2, 16))
                audit = audit_signal(signal, expected)
                self.assertEqual(audit['total_complex_symbols'], 16)
                self.assertEqual(audit['total_extra_fraction'], sum(expected) / 16)
                self.assertEqual(audit['link_extra_fraction'], [count / 8 for count in expected])
                self.assertLess(audit['total_energy_max_error'], 1e-5)
                self.assertLess(audit['segment_energy_max_error'], 1e-5)

    def test_audit_rejects_wrong_segment_energy_even_when_total_matches(self):
        waveform = torch.zeros(3, 2, 16)
        waveform[..., 0] = 2.0
        waveform[..., 12] = 2.0
        with self.assertRaisesRegex(ValueError, 'energy'):
            audit_signal(waveform, (2, 2))

    def test_anchors_keep_initialization_and_waveform_bitwise(self):
        for method, slots in [('mask', 0), ('single', 2), ('symmetric', 2), ('targeted', 2)]:
            with self.subTest(method=method):
                torch.manual_seed(11)
                original = Codec((8, 12), 101, method)
                original_rng = torch.random.get_rng_state()
                torch.manual_seed(11)
                allocated = AllocationCodec((8, 12), 101, method, slots)
                state = allocated.state_dict()
                self.assertEqual(tuple(state), tuple(original.state_dict()))
                self.assertTrue(torch.equal(torch.random.get_rng_state(), original_rng))
                for name, tensor in original.state_dict().items():
                    self.assertTrue(torch.equal(tensor, state[name]), name)
                self.assertTrue(torch.equal(original.transmit(*self.features), allocated.transmit(*self.features)))

    def test_worst_group_and_nondominance_before_rounding(self):
        correct = np.array([[[[[1, 1, 1, 1]]], [[[1, 0, 0, 0]]], [[[1, 1, 1, 0]]]]])
        metrics = result_metrics(correct)
        self.assertEqual(metrics, dict(none=1., image=.25, text=.75, average_erasure=.5,
                                       worst_erasure=.25, worst_erasure_group='image'))
        points = [(0.90001, 0.80), (0.90002, 0.80), (0.90002, 0.80), (0.89, 0.81), (0.88, 0.80)]
        self.assertEqual(nondominated(points), [False, True, True, True, False])


if __name__ == '__main__':
    unittest.main()

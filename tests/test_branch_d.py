import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments import branch_d as branch


class BranchDTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.arrays = tuple(torch.randn(8, width) for width in (7, 5, 3))

    def test_budget_includes_summary_and_erased_link(self):
        expected = {'mask': (8, 0), 'text_repeat': (6, 2), 'joint': (6, 2)}
        for method, (local, shared) in expected.items():
            with self.subTest(method=method):
                net = branch.Model((7, 5, 3), method)
                tx = net.transmit(self.arrays)
                self.assertEqual((net.local_uses, net.shared_uses), (local, shared))
                self.assertEqual(tx.shape, (8, 3, 16))
                torch.testing.assert_close(tx.square().sum(-1), torch.full((8, 3), 8.))
                torch.testing.assert_close(tx.square().sum((1, 2)), torch.full((8,), 24.))
        torch.testing.assert_close(branch.normalize_links(torch.zeros(8, 3, 16)).square().sum(-1),
                                   torch.full((8, 3), 8.))

    def test_erased_link_cannot_contribute_even_if_nan(self):
        mask = torch.tensor([[False, True, True]]).expand(8, -1)
        for method in branch.METHODS:
            with self.subTest(method=method):
                net = branch.Model((7, 5, 3), method)
                rx = net.transmit(self.arrays).detach().requires_grad_()
                actual = net.receive(rx, mask)
                poisoned = rx.detach().clone()
                poisoned[:, 0, :] = float('nan')
                torch.testing.assert_close(net.receive(poisoned, mask), actual)
                actual.sum().backward()
                self.assertEqual(torch.count_nonzero(rx.grad[:, 0, :]).item(), 0)
                self.assertGreater(torch.count_nonzero(rx.grad[:, 1:, :]).item(), 0)

    def test_text_repetition_uses_only_text_and_is_shared_across_links(self):
        repeat = branch.Model((7, 5, 3), 'text_repeat')
        joint = branch.Model((7, 5, 3), 'joint')
        perturbed = (self.arrays[0], self.arrays[1] * -2, self.arrays[2] + 5)
        for model in (repeat, joint):
            directions = torch.nn.functional.normalize(model.transmit(self.arrays)[:, :, -4:], dim=-1)
            torch.testing.assert_close(directions, directions[:, :1].expand(-1, 3, -1))
        torch.testing.assert_close(repeat.shared_evidence(self.arrays), repeat.shared_evidence(perturbed))
        self.assertFalse(torch.allclose(joint.shared_evidence(self.arrays), joint.shared_evidence(perturbed)))
        self.assertEqual(sum(param.numel() for param in repeat.parameters()),
                         sum(param.numel() for param in joint.parameters()))

    def test_erased_source_cannot_change_survivors_local_waveform(self):
        edited = (self.arrays[0] * -6 + 1, *self.arrays[1:])
        for method in branch.METHODS:
            model = branch.Model((7, 5, 3), method)
            original = model.transmit(self.arrays)
            perturbed = model.transmit(edited)
            torch.testing.assert_close(original[:, 1:, :2 * model.local_uses],
                                       perturbed[:, 1:, :2 * model.local_uses])
            if model.shared_uses:
                self.assertFalse(torch.allclose(original[:, 1:, -4:], perturbed[:, 1:, -4:]))

    def test_training_conditions_reproducible_and_at_most_one_erasure(self):
        first = branch.training_condition(100, 'cpu', torch.Generator().manual_seed(44))
        second = branch.training_condition(100, 'cpu', torch.Generator().manual_seed(44))
        for actual, expected in zip(first, second):
            torch.testing.assert_close(actual, expected)
        mask, snr, noise = first
        self.assertEqual(set(mask.sum(-1).tolist()), {2, 3})
        self.assertEqual(snr.shape, (100,))
        self.assertEqual(noise.shape, (100, 3, 16))
        self.assertGreaterEqual(snr.min(), -6)
        self.assertLessEqual(snr.max(), 12)

    def test_paired_deltas_acc2_excludes_neutral_but_mae_includes_it(self):
        videos = np.array(['aa', 'bb', 'aa', 'bb'])
        labels = np.array([-1., 1., 0., 1.])
        better = np.array([-1., 1., 0., 1.])[None, None, :]
        worse = np.array([1., 1., 2., -1.])[None, None, :]
        bootstrap = branch.VideoBootstrap(videos, labels != 0, draws=40)
        result = branch.compare(better, worse, labels, bootstrap)
        self.assertAlmostEqual(result['acc2_pp'], 200 / 3)
        self.assertAlmostEqual(result['mae_delta'], -1.5)
        self.assertEqual(result['mae_ci95'], [-2., -1.])

    def test_bert_cache_is_conditionally_loaded_and_not_compatible_with_limit(self):
        original = ({'test': 'original'}, {'sha256': {}})
        replaced = ({'test': 'replacement'}, {'new_key': True})
        replacement = Mock(return_value=replaced)
        with patch.object(branch, 'load_splits', return_value=original) as loader, patch.dict(
                'sys.modules', {'experiments.bert_text_cache': SimpleNamespace(replace_text=replacement)}):
            self.assertEqual(branch.load_data(Path('data'), 0, 'cpu'), original)
            loader.assert_called_once_with(Path('data'), 0, 'cpu')
            replacement.assert_not_called()
            self.assertEqual(branch.load_data(Path('data'), 0, 'cpu', Path('cache')), replaced)
            replacement.assert_called_once_with(*original, Path('cache'))
            with self.assertRaises(ValueError):
                branch.load_data(Path('data'), 1, 'cpu', Path('cache'))


if __name__ == '__main__':
    unittest.main()

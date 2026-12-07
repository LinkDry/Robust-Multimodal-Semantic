import unittest

import numpy as np
import torch

from experiments.mmimdb_d import METHODS, Codec, f1, signature


class MovieErasureTest(unittest.TestCase):
    def setUp(self):
        self.image = torch.randn(5, 8)
        self.text = torch.randn(5, 12)

    def test_budgets_and_energy(self):
        for method in METHODS:
            model = Codec((8, 12), 3, method).eval()
            emitted = model.transmit(self.image, self.text)
            self.assertEqual(emitted.shape, (5, 2, 16))
            torch.testing.assert_close(emitted.square().sum(-1), torch.full((5, 2), 8.))
            for link, extra in enumerate(model.extra):
                if extra:
                    torch.testing.assert_close(emitted[:, link, -2*extra:].square().sum(-1), torch.full((5,), float(extra)))

    def test_erased_waveform_does_not_reach_receiver(self):
        model = Codec((8, 12), 3, 'joint').eval()
        emitted = model.transmit(self.image, self.text)
        mask = torch.tensor([[False, True]]).expand(5, -1)
        corrupted = emitted.clone()
        corrupted[:, 0] = float('nan')
        torch.testing.assert_close(model.receive(emitted, mask), model.receive(corrupted, mask))

    def test_single_repeats_text_to_image_only(self):
        model = Codec((8, 12), 3, 'single').eval()
        emitted = model.transmit(self.image, self.text)
        changed_image = model.transmit(self.image + 12, self.text)
        torch.testing.assert_close(emitted[:, :, -4:][:, 0], changed_image[:, :, -4:][:, 0])
        torch.testing.assert_close(emitted[:, 1], changed_image[:, 1])

    def test_f1_multilabel(self):
        counts = f1(np.array([[1,0],[1,1]], bool), np.array([[1,1],[0,1]], bool))
        np.testing.assert_allclose(counts, [2/3, 2/3])

    def test_signature_invariant_to_whitespace_label_order(self):
        self.assertEqual(signature('Some  Plot ', ['Comedy','Drama']), signature('some plot', ['Drama','Comedy']))

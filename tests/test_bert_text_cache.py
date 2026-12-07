import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.bert_text_cache import replace_text, token_mean


class BertCacheTest(unittest.TestCase):
    def test_pooling_excludes_padding_and_special_tokens(self):
        hidden = torch.tensor([[[99.], [2.], [4.], [99.], [99.]], [[7.], [99.], [99.], [99.], [99.]]])
        attention = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
        special = torch.tensor([[1, 0, 0, 1, 1], [1, 1, 1, 1, 1]])
        torch.testing.assert_close(token_mean(hidden, attention, special), torch.tensor([[3.], [7.]]))

    def test_cache_requires_provenance_and_preserves_non_text(self):
        base = (torch.zeros(2, 3), torch.ones(2, 2), torch.ones(2, 4))
        labels = torch.zeros(2)
        videos = np.array(['id_a', 'id_b'])
        keys = ('train', 'dev', 'test')
        splits = {key: (base, labels, videos) for key in keys}
        provenance = {'sha256': {key: 'expected' for key in keys}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'cache.npz'
            np.savez(path, **{key: np.ones((2, 512), dtype=np.float16) for key in keys},
                     **{key+'_videos': videos for key in keys}, sha256=['bad']*3, revision='rev')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                replace_text(splits, provenance, path)
            np.savez(path, **{key: np.ones((2, 512), dtype=np.float16) for key in keys},
                     **{key+'_videos': videos for key in keys}, sha256=['expected']*3, revision='rev')
            result, metadata = replace_text(splits, provenance, path)
            self.assertEqual(result['test'][0][0].shape, (2, 512))
            self.assertIs(result['test'][0][1], base[1])
            self.assertIs(result['test'][1], labels)
            self.assertEqual(metadata['text_features']['revision'], 'rev')

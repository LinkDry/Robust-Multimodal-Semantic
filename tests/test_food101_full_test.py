import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.food101_full_test import RangeFiles, duplicate_mask


class FoodFullTest(unittest.TestCase):
    def test_range_reader_exact_offset_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for offset, part in ((0, b'abc'), (3, b'def'), (6, b'gh')):
                (root / f'{offset:012}.bin').write_bytes(part)
            reader = RangeFiles(root, chunk=3, stop=8)
            self.assertEqual(reader.read(2, 6), b'cdefgh')
            self.assertEqual(reader.read(8, 0), b'')
            with self.assertRaises(ValueError):
                reader.read(6, 3)

    def test_test_filter_rejects_union_byte_pixel_and_old_exclusions(self):
        result = duplicate_mask(['a', 'b', 'c', 'd', 'e'], ['z', 'w', 'x', 'q', 'q'],
                                ['P', 'X', 'P', 'Q', 'Q'], {'w'}, {'P'}, {'e'})
        np.testing.assert_array_equal(result, [True, True, True, False, True])

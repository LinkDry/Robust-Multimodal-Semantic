import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments import food101_final as final
from experiments import food101_rayleigh, mmimdb_d


def synthetic_split(name, count):
    features = torch.randn(count, 3), torch.randn(count, 5)
    return features, torch.randint(0, 101, (count,)), np.array([f'{name}-{index}' for index in range(count)])


class FinalFood101Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_grid_exact_and_mask_reused(self):
        grid = final.experiment_grid()
        self.assertEqual(len(grid), len(set(grid)))
        self.assertEqual(sum(point.channel == 'AWGN' for point in grid), 17)
        self.assertEqual(sum(point.channel == 'Rayleigh' for point in grid), 9)
        for channel in final.CHANNELS:
            self.assertEqual([point.ratio for point in grid if point.channel == channel and point.method == 'mask'], ['8+0'])
        for extra in (2, 4):
            self.assertIn(final.Point('AWGN', 'joint_matched', extra), grid)
            self.assertIn(final.Point('Rayleigh', 'joint', extra), grid)

    def test_waveform_and_energy_budget_for_all_points(self):
        features = synthetic_split('test', 8)[0]
        with torch.no_grad():
            for point in final.experiment_grid():
                model = final.build_codec((3, 5), 101, point.method, point.extra)
                signal = model.transmit(*features)
                detail = final.audit_signal(signal, model.extra)
                self.assertEqual(detail['total_complex_symbols'], 16)
                self.assertEqual(detail['target_total_energy'], 16)
                self.assertEqual(detail['extra_complex_symbols'], [point.extra, 0 if point.method == 'single' else point.extra])
                self.assertLessEqual(detail['segment_energy_max_error'], 1e-5)
        with self.assertRaises(ValueError):
            final.audit_signal(torch.zeros(8, 2, 16), (2, 2))

    def test_anchors_are_identical_to_original_codec(self):
        features = synthetic_split('test', 8)[0]
        for method in ('mask', 'single', 'symmetric', 'joint', 'joint_matched', 'targeted'):
            codec_method = 'joint' if method == 'joint_matched' else method
            torch.manual_seed(29)
            anchor = mmimdb_d.Codec((3, 5), 101, codec_method)
            torch.manual_seed(29)
            codec = final.build_codec((3, 5), 101, method, 0 if method == 'mask' else 2)
            torch.testing.assert_close(codec.transmit(*features), anchor.transmit(*features), rtol=0, atol=0)

    def test_streamed_sweep_reproduces_channel_reference(self):
        features = synthetic_split('test', 17)[0]
        model = final.build_codec((3, 5), 101, 'targeted', 2).eval()
        references = {'AWGN': mmimdb_d.sweep, 'Rayleigh': food101_rayleigh.sweep}
        for channel, reference in references.items():
            prediction, report = final.predict(model, features, channel, final.TEST_NOISE_SEED, 3, batch_size=7)
            logits, _ = reference(model, features, final.TEST_NOISE_SEED, 3)
            np.testing.assert_array_equal(prediction, logits.argmax(-1).numpy())
            self.assertEqual(prediction.dtype, np.uint8)
            self.assertEqual(report['tested_samples'], len(features[0]))

    def test_paired_interval_resamples_clusters_and_recomputes_worst(self):
        first = final.Point('AWGN', 'targeted', 4)
        second = final.Point('AWGN', 'symmetric', 4)
        labels = np.zeros(7, dtype=np.uint8)
        base = np.zeros((3, 3, 4, 3, len(labels)), dtype=np.uint8)
        targeted = base.copy()
        targeted[:, 1] = 1
        base[:, 2, :, :, :3] = 1
        groups = np.array(['a', 'a', 'a', 'b', 'c', 'd', 'd'])
        rows, metrics, intervals = final.measurements({first: targeted, second: base}, labels, clusters=groups, draws=100)
        self.assertEqual(len(rows), 2)
        self.assertEqual(tuple(rows[0]), final.SUMMARY_COLUMNS)
        self.assertEqual(tuple(metrics[0]), final.METRICS_COLUMNS)
        self.assertEqual(len(metrics), 24)
        comparisons = {row['outage']: row for row in intervals if row['comparison'] == 'same_ratio'}
        self.assertAlmostEqual(comparisons['worst_erasure']['delta_pp'], -400/7)
        self.assertEqual(comparisons['none']['ci95_low_pp'], 0)
        self.assertEqual(comparisons['none']['ci95_high_pp'], 0)
        _, _, iid = final.measurements({first: targeted, second: base}, labels, draws=100)
        iid = next(row for row in iid if row['comparison'] == 'same_ratio' and row['outage'] == 'worst_erasure')
        self.assertNotEqual(comparisons['worst_erasure']['ci95_high_pp'], iid['ci95_high_pp'])

    def test_validate_splits_rejects_duplicate_ids(self):
        splits = {name: synthetic_split(name, 2) for name in ('train', 'val', 'test')}
        self.assertEqual(final.validate_splits(splits), {'train': 2, 'val': 2, 'test': 2})
        features, labels, _ = splits['test']
        splits['test'] = features, labels, splits['train'][2]
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            final.validate_splits(splits)

    def test_registered_split_accepts_cached_512_by_512_features(self):
        counts = dict(train=7244, val=1201, test=22614)
        final.validate_protocol(counts, counts, (512, 512))
        with self.assertRaisesRegex(ValueError, 'feature widths'):
            final.validate_protocol(counts, counts, (512, 256))

    def test_small_run_writes_public_contract_and_private_predictions(self):
        splits = dict(train=synthetic_split('a', 15), val=synthetic_split('b', 7), test=synthetic_split('c', 11))
        point = final.Point('Rayleigh', 'targeted', 4)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            public, local = base/'public', base/'local'
            final.run(splits, {}, public, local, points=(point,), epochs=1, draws=20)
            with (public/'metrics.csv').open(newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 12)
            audit = json.loads((public/'audit.json').read_text())
            self.assertEqual(len(audit['fits']), 3)
            self.assertEqual(audit['seeds'], [11, 29, 47])
            self.assertFalse(list(public.glob('*.npz')))
            with np.load(local/'predictions.npz', allow_pickle=False) as saved:
                self.assertEqual(saved[point.key].shape, (3, 3, 4, 3, 11))
                np.testing.assert_array_equal(saved['ids'], splits['test'][2])


if __name__ == '__main__':
    unittest.main()

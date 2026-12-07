import io
from pathlib import Path
import unittest
import zipfile

import numpy as np

from experiments.upmc_food101 import decode_entry, health_gate, paired_link_contrasts, title_has_label, title_redactor


class FoodPilotTest(unittest.TestCase):
    def test_zip_member_checks_crc(self):
        temp = io.BytesIO()
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('images/example.jpg', b'paired image bytes')
        with zipfile.ZipFile(temp) as archive:
            info = archive.infolist()[0]
        row = [info.filename, info.header_offset, info.compress_size, info.file_size, info.CRC, info.compress_type]
        self.assertEqual(decode_entry(temp.getvalue(), 0, row), b'paired image bytes')
        row[4] ^= 1
        with self.assertRaisesRegex(ValueError, 'CRC'):
            decode_entry(temp.getvalue(), 0, row)

    def test_label_audit_uses_boundaries_and_word_normalization(self):
        self.assertTrue(title_has_label('The Apple-Pie Recipe', 'apple_pie'))
        self.assertFalse(title_has_label('Pancakes Recipe', 'cake'))
        redact = title_redactor(['apple_pie', 'pizza'])
        self.assertNotIn('apple', redact('Apple-pie and pizza recipe'))
        self.assertNotIn('pizza', redact('Apple-pie and pizza recipe'))

    def test_health_gate_requires_balance_effect_and_confidence(self):
        self.assertTrue(health_gate(.77, .80, .84, [.022,.052]))
        self.assertFalse(health_gate(.63, .80, .84, [.022,.052]))
        self.assertFalse(health_gate(.77, .80, .81, [.001,.02]))
        self.assertFalse(health_gate(.77, .80, .84, [-.001,.07]))
        self.assertFalse(health_gate(.662, .775, .865, [.079,.102]))
        self.assertTrue(health_gate(.662, .775, .865, [.079,.102], max_gap=.12))

    def test_link_contrasts_pair_outages_and_baselines(self):
        joint = np.ones((3, 3, 4, 3, 6), dtype=bool)
        single = joint.copy()
        single[:, 2] = False
        symmetric = joint.copy()
        symmetric[:, 1] = False
        contrasts = paired_link_contrasts({'joint': joint, 'single': single, 'symmetric': symmetric},
                                         np.arange(6))
        self.assertEqual(contrasts['single']['text']['delta'], 1.0)
        self.assertEqual(contrasts['symmetric']['text']['delta'], 0.0)
        self.assertEqual(contrasts['symmetric']['average_erasure']['ci95'], [.5, .5])

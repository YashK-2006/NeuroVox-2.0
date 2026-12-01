"""Verification suite for the NeuroVoz PD screening research pipeline."""

from __future__ import annotations

import unittest

import numpy as np

from neurovoz.audit import _frame_quality_metrics, _repetition_for_task
from neurovoz.constants import TASK_FAMILY_MAP


class AuditUnitTests(unittest.TestCase):
    def test_task_mapping_and_repetition(self) -> None:
        self.assertEqual(TASK_FAMILY_MAP["A1"], "vowel_a")
        self.assertEqual(TASK_FAMILY_MAP["PATAKA"], "ddk")
        self.assertEqual(TASK_FAMILY_MAP["PAN_VINO"], "listen_repeat")
        self.assertEqual(TASK_FAMILY_MAP["FREE"], "monologue")
        self.assertEqual(_repetition_for_task("A3"), 3)
        self.assertEqual(_repetition_for_task("PATAKA"), 1)

    def test_frame_quality_metrics_on_sine_and_silence(self) -> None:
        rate = 44100
        t = np.arange(rate) / rate
        tone = 0.25 * np.sin(2 * np.pi * 150 * t)
        q_tone = _frame_quality_metrics(tone, rate)
        self.assertLess(q_tone["silence_ratio"], 0.05)
        self.assertGreater(q_tone["rms_dbfs"], -20.0)

        half_silent = np.r_[np.zeros(rate), tone]
        q_half = _frame_quality_metrics(half_silent, rate)
        self.assertGreater(q_half["silence_ratio"], 0.45)
        self.assertGreater(q_half["estimated_snr_db"], 30.0)


if __name__ == "__main__":
    unittest.main()

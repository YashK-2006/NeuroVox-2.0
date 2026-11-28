import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from italian_validation.cohort import check_duplicates, window
from italian_validation.freeze import locked
from italian_validation.report import metrics, select_first


class ItalianExternalTests(unittest.TestCase):
    def test_lock(self):
        with (
            patch.dict("os.environ", {"PHASE8_UNLOCK": "1"}),
            self.assertRaises(RuntimeError),
        ):
            locked()

    def test_window_uses_earliest_longest_and_clamps(self):
        rate = 24000
        n = 24000
        x = np.linspace(-0.1, 0.1, n)[:, None]
        for bounds, left in [
            ((20, 4000), 0),
            ((8000, 16000), 6240),
            ((18000, 23900), 12480),
        ]:
            with patch(
                "italian_validation.cohort.track", return_value=([], [], bounds)
            ):
                result, data = window(x, rate, "fixture")
                np.testing.assert_array_equal(result.mono, x[left : left + 11520, 0])
                self.assertEqual(data["window_start"], left)
        with patch("italian_validation.cohort.track", return_value=([], [], (2, 1000))):
            result, _ = window(x[:2000], rate, "fixture")
            self.assertEqual(len(result.mono), 2000)
        s, _ = window(np.zeros((16000, 1)), 16000, "silence")
        self.assertIsNone(s)

    def test_failed_first_take_is_not_replaced(self):
        visits = pd.DataFrame(
            [["p", "v", "PD", 1], ["q", "w", "HC", 1]],
            columns=["speaker", "visit", "group", "visit_order"],
        )
        d = pd.DataFrame(
            [
                ["p", "v", "PD", 1, 1, "no_voicing_in_window", np.nan],
                ["p", "v", "PD", 1, 2, "", 2.0],
                ["q", "w", "HC", 1, 2, "", 3.0],
            ],
            columns=[*visits, "take", "reason", "score"],
        )
        first = select_first(visits, d)
        self.assertTrue(first.score.isna().all())
        self.assertEqual(first.reason.tolist(), ["no_voicing_in_window", "missing_VA1"])

    def test_audio_overlap_and_repeats(self):
        d = pd.DataFrame(
            [
                ["p", "v", 1, 1, "a"],
                ["p", "v", 1, 2, "a"],
                ["q", "w", 1, 1, "b"],
                ["r", "x", 1, 1, "b"],
                ["s", "y", 1, 1, "p"],
            ],
            columns=["speaker", "visit", "visit_order", "take", "file_hash"],
        )
        d = d.assign(
            signal_hash=d.file_hash, window_hash=d.file_hash, member="file", reason=""
        )
        r = check_duplicates(d, ({"p"}, set(), set(), {}))
        self.assertEqual(
            d.reason.tolist(),
            [
                "",
                "duplicate_within_speaker",
                "duplicate_across_speakers",
                "duplicate_across_speakers",
                "overlap_with_previous_corpus",
            ],
        )
        self.assertEqual(r["conflicting_speakers"], 2)

    def test_speaker_metrics_and_denominator(self):
        d = pd.DataFrame(
            {
                "speaker": list("abcde"),
                "group": ["PD", "PD", "HC", "HC", "HC"],
                "score": [1.0, -1.0, -0.4, -0.3, np.nan],
            }
        )
        r = metrics(d, "score", True)
        self.assertEqual(
            (r["tp"], r["fn"], r["tn"], r["fp"], r["scored"], r["eligible"]),
            (1, 1, 2, 0, 4, 5),
        )
        self.assertEqual(r["balanced_accuracy"], 0.75)
        self.assertEqual(r, metrics(d, "score", True))

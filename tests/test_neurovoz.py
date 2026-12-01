"""Verification suite for the NeuroVoz PD screening research pipeline."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from neurovoz.audit import _frame_quality_metrics, _repetition_for_task
from neurovoz.constants import CACHE_DIR, RESULTS_DIR, SEED, TASK_FAMILY_MAP
from neurovoz.splits import create_splits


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


class SplitTests(unittest.TestCase):
    def test_splits_leakage_balance_and_reproducibility(self) -> None:
        manifest_path = CACHE_DIR / "manifest.parquet"
        split_path = RESULTS_DIR / "split_manifest.json"
        if not manifest_path.exists() or not split_path.exists():
            self.skipTest("Cached Phase 0/1 artifacts not built yet")
        manifest = pd.read_parquet(manifest_path)
        saved = json.loads(split_path.read_text())
        rebuilt = create_splits(manifest, seed=SEED)
        self.assertEqual(saved, rebuilt)

        spk_df = pd.DataFrame(saved["speakers"])
        dev_ids = set(spk_df[spk_df["partition"] == "development"]["speaker_id"])
        test_ids = set(spk_df[spk_df["partition"] == "test"]["speaker_id"])
        self.assertEqual(len(dev_ids) + len(test_ids), 108)
        self.assertFalse(dev_ids & test_ids)

        verified = manifest[manifest["verified_cohort"]]
        dev_recs = verified[verified["speaker_id"].isin(dev_ids)]
        test_recs = verified[verified["speaker_id"].isin(test_ids)]
        self.assertFalse(set(dev_recs["speaker_id"]) & set(test_recs["speaker_id"]))

        spk_y = spk_df.set_index("speaker_id")["y"].to_dict()
        for rep_name, fold_map in saved["dev_repeats"].items():
            self.assertEqual(set(fold_map), dev_ids, rep_name)
            for fold in range(saved["outer_splits"]):
                fold_ids = [s for s, f in fold_map.items() if f == fold]
                fold_recs = dev_recs[dev_recs["speaker_id"].isin(fold_ids)]
                # All recordings of a speaker stay together in this fold
                self.assertEqual(set(fold_recs["speaker_id"]), set(fold_ids))
                n_pd = sum(spk_y[s] for s in fold_ids)
                n_hc = len(fold_ids) - n_pd
                self.assertLessEqual(abs(n_pd - n_hc), 2, f"{rep_name} fold {fold}")


if __name__ == "__main__":
    unittest.main()

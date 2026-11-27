"""Regression checks independent of any authorized mPower files."""

import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from phase9.acoustics import analyze, decode, prepare
from phase9.acoustics import measure as app_measure
from phase9.test_acoustics import synthetic_vowel, wav
from screening.features import INPUTS, vector

from .audio import measure, pcm_wav
from .cohort import FILE, ID, ITEMS, KEY, SEED, days, inventory, split
from .fixture import create
from .models import MetricPlan
from .source import remote_files
from .summaries import progression
from .workflow import run


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_pcm_and_app_parity(self):
        raw = wav(synthetic_vowel())
        path = self.dir / "source.wav"
        path.write_bytes(raw)
        sample = decode(raw)
        expected = app_measure(sample, prepare(sample))
        actual = measure(path)
        self.assertEqual(
            (actual["start_sample"], actual["end_sample"]),
            (expected["start_sample"], expected["end_sample"]),
        )
        np.testing.assert_array_equal(vector(expected), [actual[k] for k in INPUTS])

    @unittest.skipUnless(shutil.which("afconvert"), "Mac Core Audio encoder required")
    def test_lossless_and_lossy_containers(self):
        original = self.dir / "original.wav"
        y = synthetic_vowel()
        original.write_bytes(wav(np.column_stack([y, y * 0.75])))
        for codec in ("alac", "aac"):
            target = self.dir / (codec + ".m4a")
            subprocess.run(
                ["afconvert", "-f", "m4af", "-d", codec, str(original), str(target)],
                check=True,
                capture_output=True,
            )
            converted = pcm_wav(target)
            same = decode(converted)
            if codec == "alac":
                np.testing.assert_array_equal(
                    same.mono, decode(original.read_bytes()).mono
                )
            outcome = measure(target)
            np.testing.assert_array_equal(
                vector(analyze(same)), [outcome[k] for k in INPUTS]
            )

    def test_weighted_auc_and_confusion(self):
        y = np.array([False, False, False, True, True, True])
        s = np.array([0.0, 0.0, 1.0, 0.0, 2.0, 4.0])
        codes = np.array([0, 0, 1, 2, 3, 3])
        plan = MetricPlan(y, s, 0.5, codes)
        metrics = plan.compute(np.ones(4))
        expected = roc_auc_score(y, s, sample_weight=[0.5, 0.5, 1, 1, 0.5, 0.5])
        self.assertAlmostEqual(metrics[3], expected)
        np.testing.assert_array_equal(metrics[4:], [1, 1, 1, 1])
        self.assertAlmostEqual(metrics[2], 0.5)

    def test_days_and_survey_availability(self):
        self.assertEqual(
            days(
                pd.Series(["2020-01-01T23:58:00-05:00", "1577923200000", "bad"])
            ).tolist(),
            ["2020-01-02", "2020-01-02", ""],
        )
        empty = pd.DataFrame(columns=[ID, "day"])
        status, _ = progression(self.dir / "unknown", empty)
        self.assertEqual(status["status"], "survey unavailable")
        rows = [
            {
                ID: "x",
                KEY: f"v{i}",
                "createdOn": f"2020-01-{d:02d}",
                **dict.fromkeys(ITEMS, 1),
            }
            for i, d in enumerate([1, 25, 27, 31])
        ]
        path = self.dir / "mds.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        res, _ = progression(
            path, pd.DataFrame({ID: ["x", "x"], "day": ["2020-01-01", "2020-01-27"]})
        )
        self.assertEqual(res["pair_and_both_days_voice_people"], 1)

    def test_remote_batch_verifies_mapping(self):
        file = self.dir / "table.csv"
        table = pd.DataFrame({KEY: ["r"], FILE: ["100"], "ROW_ID": ["8"]})
        table.to_csv(file, index=False)
        client = Mock()
        client.tableQuery.return_value.filepath = file
        client.downloadTableColumns.return_value = {"100": file}
        self.assertEqual(remote_files(client, table), {"100": file})
        with self.assertRaises(ValueError):
            remote_files(client, table.assign(recordId="wrong"))
        self.assertEqual(client.downloadTableColumns.call_count, 1)
        client.downloadTableColumns.return_value = {}
        client.restPOST.return_value = {
            "requestedFiles": [{"fileHandleId": "100", "failureCode": "NOT_FOUND"}]
        }
        self.assertEqual(remote_files(client, table), {})
        client.restPOST.return_value = {
            "requestedFiles": [{"fileHandleId": "100", "failureCode": "UNAUTHORIZED"}]
        }
        with self.assertRaises(OSError):
            remote_files(client, table)

    def test_resume_freeze_and_isolation(self):
        source = self.dir / "input"
        create(source)
        rows, manifest, audit = inventory(source)
        pd.testing.assert_frame_equal(
            manifest.reset_index(drop=True),
            split(manifest.sample(frac=1, random_state=SEED)).reset_index(drop=True),
        )
        self.assertEqual(audit["conflicting_diagnosis"], 1)
        self.assertEqual(audit["no_demographic_join"], 1)
        self.assertEqual(len(manifest), manifest[ID].nunique())
        out = self.dir / "run"
        run(source, out, "pilot", draws=20)
        with sqlite3.connect(out / "features.sqlite") as db:
            cached = {r[0] for r in db.execute("SELECT record FROM results")}
        self.assertTrue(cached <= set(rows.loc[rows.partition == "train", KEY]))
        with patch(
            "mpower.workflow.measure", side_effect=AssertionError("pilot recalc")
        ):
            run(source, out, "pilot", draws=20)
        run(source, out, "train", draws=20)
        with sqlite3.connect(out / "features.sqlite") as db:
            fitted = {r[0] for r in db.execute("SELECT record FROM results")}
        self.assertFalse(fitted & set(rows.loc[rows.partition == "test", KEY]))
        self.assertTrue((out / "freeze/models.joblib").exists())
        run(source, out, "evaluate", draws=20)
        with self.assertRaises(FileExistsError):
            run(source, out, "evaluate", draws=20)
        verification = json.loads(
            (out / "evaluation/aggregate/verification.json").read_text()
        )
        self.assertTrue(verification["model_reload_identical"])
        self.assertTrue(verification["split_disjoint"])
        for p in (out / "evaluation/aggregate").glob("*.csv"):
            self.assertFalse(
                {ID, KEY, FILE, "path", "participant", "pcm_hash"}
                & set(pd.read_csv(p, nrows=0).columns)
            )


if __name__ == "__main__":
    unittest.main()

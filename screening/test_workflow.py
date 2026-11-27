"""Software verification on temporary artificial WAVs with arbitrary fixture group assignments."""

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from phase9.test_acoustics import wav
from screening import workflow
from screening.corpus import inventory
from screening.features import INPUTS, vector
from screening.model import evaluate, gate, metrics, scores


def fixture(root):
    audios = root / "audios"
    audios.mkdir(parents=True)
    (root / "metadata").mkdir()
    rng = np.random.default_rng(42)
    t = np.arange(16000 * 2) / 16000
    for j, group in enumerate(("HC", "PD")):
        ids = list(range(16 * j + 1, 16 * j + 17))
        (root / "metadata" / f"metadata_{group.lower()}.csv").write_text(
            "ID\n" + "".join(f"{i}\n" for i in ids)
        )
        for i in ids:
            for rep in (1, 2):
                y = 0.18 * np.sin(2 * np.pi * t * (130 + i)) + rng.normal(
                    0, 0.001 * rep, len(t)
                )
                (audios / f"{group}_A{rep}_{i:04d}.wav").write_bytes(wav(y))
    (audios / "HC_FREE_0001.wav").write_bytes(b"non-target task never decoded")


class WorkflowTests(unittest.TestCase):
    def test_grouped_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "corpus", Path(tmp) / "outputs"
            fixture(root)
            workflow.audit(root, out)
            index = workflow.read_table(out / "index" / "split_manifest.csv")
            self.assertEqual(len(index), index.participant.nunique())
            held = set(index[index.partition.eq("test")].participant)
            dev = set(index[index.partition.eq("development")].participant)
            self.assertFalse(held & dev)
            # Make the holdout physically unreadable to the development stage.
            hidden = Path(tmp) / "hidden"
            hidden.mkdir()
            for f in (root / "audios").glob("*.wav"):
                if f.stem.split("_")[-1] in held:
                    f.rename(hidden / f.name)
            workflow.train(root, out)
            folds = workflow.read_table(out / "freeze/cv_participants.csv")
            self.assertTrue(
                folds.participant.is_unique and set(folds.participant) == dev
            )
            self.assertEqual(set(folds.fold), set(range(5)))
            frozen = workflow.read_table(out / "freeze/extraction.csv")
            models = joblib.load(out / "freeze/estimators.joblib")
            pred = scores(models, frozen)
            self.assertTrue(np.isfinite(pred.logistic).all())
            for f in hidden.iterdir():
                f.rename(root / "audios" / f.name)
            # The small artificial corpus cannot pass the research-demo gate.
            workflow.final(root, out)
            output = workflow.read_table(out / "evaluation/recording_scores.csv")
            self.assertEqual(set(output.participant), held)
            self.assertEqual(len(output), 2 * len(held))
            self.assertFalse(
                json.loads((out / "evaluation/demo_gate.json").read_text())["passed"]
            )
            with self.assertRaises(FileExistsError):
                workflow.final(root, out)
            (out / "index/split_manifest.csv").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                workflow.check_index(root, out)
            # Verify that the inventory catches speaker-label mismatch.
            f = root / "audios/HC_A1_0001.wav"
            f.rename(f.with_name("PD_A1_0001.wav"))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                inventory(root)

    def test_metrics_aggregation_and_uncertainty(self):
        points = metrics(np.array([0, 0, 1, 1]), np.array([-2, 1, -1, 2]))
        self.assertEqual([points[x] for x in ("tn", "fp", "fn", "tp")], [1] * 4)
        self.assertEqual(points["roc_auc"], 0.75)
        df = pd.DataFrame(
            {
                "participant": ["01", "01", "02", "03", "04"],
                "y": [0, 0, 0, 1, 1],
                "dummy": [0.0] * 5,
                "logistic": [-2.0, 1.0, -1.0, 1.0, 2.0],
            }
        )
        a, b = evaluate(df, draws=50), evaluate(df, draws=50)
        pd.testing.assert_frame_equal(a, b)
        spec = a[(a.model == "logistic") & (a.metric == "specificity")].set_index(
            "level"
        )
        self.assertEqual(spec.loc["participant", "value"], 1.0)
        self.assertAlmostEqual(spec.loc["recording", "value"], 2 / 3)
        coverage = pd.DataFrame(
            [
                {
                    "group": g,
                    "usable_participants": 20,
                    "candidate_participants": 20,
                    "usable_recordings": 30,
                    "candidate_recordings": 30,
                }
                for g in ("PD", "HC")
            ]
        )
        self.assertTrue(any("specificity" in r for r in gate(coverage, a)))
        empty = evaluate(df.iloc[0:0], draws=3)
        self.assertTrue(empty[empty.metric.eq("roc_auc")].value.isna().all())
        self.assertTrue(empty.lo.isna().all())

    def test_incomplete_inputs_abstain(self):
        from phase9.acoustics import Retake
        from screening.features import FIELDS

        rows = [{"name": f["name"], "unit": f["unit"], "value": 1.0} for f in FIELDS]
        self.assertEqual(len(vector({"rows": rows})), len(INPUTS))
        rows[0]["value"] = None
        with self.assertRaises(Retake):
            vector({"rows": rows})
        with self.assertRaisesRegex(ValueError, "order"):
            vector({"rows": list(reversed(rows))})

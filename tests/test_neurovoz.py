"""Verification suite for the NeuroVoz PD screening research pipeline."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from neurovoz.audit import _frame_quality_metrics, _repetition_for_task
from neurovoz.constants import (
    CACHE_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
    TASK_FAMILY_MAP,
)
from neurovoz.features import (
    APP_COLUMN_MAP,
    VOWEL_BRANCH_A_FEATURES,
    extract_from_wav_bytes,
)
from neurovoz.final_test import run_final_test
from neurovoz.inference import (
    FEATURE_DISPLAY,
    classify_sample,
    fit_and_save_bundle,
    predict_screening,
)
from neurovoz.motor_updrs import (
    UPDRS_MODEL_PATH,
    UPDRS_MODEL_VERSION,
    predict_updrs_and_symptoms,
)
from neurovoz.splits import create_splits
from neurovoz.train import fit_calibrated_model, predict_with_artifact
from phase9.acoustics import Retake, analyze, decode
from phase9.test_acoustics import synthetic_vowel, wav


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


class ExtractorEquivalenceTests(unittest.TestCase):
    def test_training_and_app_extract_identical_features(self) -> None:
        rng = np.random.default_rng(42)
        blob = wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000))
        app_out = analyze(decode(blob))
        train_out = extract_from_wav_bytes(
            blob, task_family="vowel_a", enforce_ah_gate=True
        )
        self.assertTrue(train_out["app_gate_passed"])
        self.assertEqual(train_out["start_sample"], app_out["start_sample"])
        self.assertEqual(train_out["end_sample"], app_out["end_sample"])
        app_map = {r["name"]: r["value"] for r in app_out["rows"]}
        for orig_name, col_name in APP_COLUMN_MAP:
            self.assertEqual(train_out[col_name], app_map[orig_name], orig_name)


class DeterminismAndExportTests(unittest.TestCase):
    def test_deterministic_fit_and_predict_screening_contract(self) -> None:
        rng = np.random.default_rng(SEED)
        rows = []
        for s_idx in range(20):
            y = int(s_idx >= 10)
            for rep in (1, 2):
                feats = {
                    col: float(rng.normal(0.5 * y, 1.0))
                    for col in VOWEL_BRANCH_A_FEATURES
                }
                rows.append(
                    {
                        "speaker_id": f"{s_idx:04d}",
                        "y": y,
                        "task_family": "vowel_a",
                        "partition": "development",
                        "extract_ok": True,
                        "rel_path": f"syn_{s_idx}_{rep}.wav",
                        **feats,
                    }
                )
        df = pd.DataFrame(rows)
        cols = list(VOWEL_BRANCH_A_FEATURES)
        art1, _, _ = fit_calibrated_model(df, cols, "logreg_l2", inner_seed=SEED)
        art2, _, _ = fit_calibrated_model(df, cols, "logreg_l2", inner_seed=SEED)
        p1 = predict_with_artifact(art1, df)
        p2 = predict_with_artifact(art2, df)
        np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bundle_path = tmp_dir / "bundle.joblib"
            fit_and_save_bundle(
                df,
                model_name="logreg_l2",
                threshold_youden=0.5,
                threshold_spec90=0.7,
                out_path=bundle_path,
            )
            good_wav = tmp_dir / "good.wav"
            good_wav.write_bytes(wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000)))
            res_a = predict_screening(good_wav, bundle_path=bundle_path)
            res_b = predict_screening(good_wav, bundle_path=bundle_path)
            self.assertEqual(res_a, res_b)
            json_bundle_path = bundle_path.with_suffix(".json")
            self.assertTrue(json_bundle_path.exists())
            res_json = predict_screening(good_wav, bundle_path=json_bundle_path)
            self.assertAlmostEqual(
                float(res_json["probability"]),
                float(res_a["probability"]),
                places=10,
            )
            self.assertEqual(res_json["label"], res_a["label"])
            self.assertEqual(res_a["model_name"], "MaxAccuVocal")
            self.assertTrue(res_a["quality_ok"])
            self.assertIn(res_a["label"], ("HC", "PD"))
            self.assertIn("not a medical device", res_a["disclaimer"].lower())

            quiet_wav = tmp_dir / "quiet.wav"
            quiet_wav.write_bytes(wav(np.zeros(16000)))
            bad_res = predict_screening(quiet_wav, bundle_path=bundle_path)
            self.assertFalse(bad_res["quality_ok"])
            self.assertIsNone(bad_res["probability"])
            self.assertIsNone(bad_res["label"])

    def test_exported_bundle_reproduces_locked_test_predictions(self) -> None:
        pred_csv = RESULTS_DIR / "tables" / "final_test_vowel_a_predictions.csv"
        bundle_path = MODELS_DIR / "neurovoz_screening_v1.joblib"
        alias_path = MODELS_DIR / "MaxAccuVocal.joblib"
        json_path = MODELS_DIR / "MaxAccuVocal.json"
        sha_path = MODELS_DIR / "neurovoz_screening_v1.sha256"
        access_log = RESULTS_DIR / "final_test_access.log"
        if not pred_csv.exists() or not bundle_path.exists():
            self.skipTest("Final test export not yet generated")
        self.assertTrue(alias_path.exists())
        self.assertTrue(json_path.exists())
        self.assertTrue(sha_path.exists())
        self.assertEqual(
            hashlib.sha256(alias_path.read_bytes()).hexdigest(),
            hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        )
        self.assertTrue(access_log.exists())
        log_data = json.loads(access_log.read_text())
        self.assertIn("timestamp_utc", log_data)
        self.assertIn("git_hash", log_data)
        actual_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        recorded_sha = sha_path.read_text().strip().split()[0]
        self.assertEqual(actual_sha, recorded_sha)
        self.assertEqual(actual_sha, log_data["bundle_sha256"])
        json_payload = json.loads(json_path.read_text())
        self.assertEqual(json_payload["format"], "neurovoz-linear-json-v1")
        self.assertEqual(json_payload["source_joblib_sha256"], actual_sha)
        split_sha = (RESULTS_DIR / "split_manifest.sha256").read_text().strip().split()[0]
        self.assertEqual(split_sha, log_data["split_manifest_sha256"])
        with self.assertRaises(FileExistsError):
            run_final_test(allow_rerun=False)

        saved = pd.read_csv(pred_csv)
        for row in saved.itertuples():
            wav_path = ROOT / "datsets" / "NeuroVoz" / row.rel_path
            out_json = predict_screening(wav_path)
            out_job = predict_screening(wav_path, bundle_path=bundle_path)
            self.assertTrue(out_json["quality_ok"])
            self.assertTrue(out_job["quality_ok"])
            self.assertAlmostEqual(
                float(out_json["probability"]), float(row.prob), places=10
            )
            self.assertAlmostEqual(
                float(out_json["probability"]), float(out_job["probability"]), places=10
            )
            self.assertEqual(out_json["label"], row.pred_label)
            self.assertEqual(out_job["label"], row.pred_label)

    def test_maxaccuvocal_ui_schema_and_parity(self) -> None:
        alias_path = MODELS_DIR / "MaxAccuVocal.joblib"
        json_path = MODELS_DIR / "MaxAccuVocal.json"
        if not alias_path.exists() or not json_path.exists():
            self.skipTest("MaxAccuVocal bundle not exported yet")
        self.assertEqual(set(FEATURE_DISPLAY), set(VOWEL_BRANCH_A_FEATURES))
        for fname, unit in FEATURE_DISPLAY.values():
            self.assertTrue(fname.strip())
            self.assertTrue(unit.strip())

        rng = np.random.default_rng(SEED)
        raw_wav = wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000))
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample.wav"
            wav_path.write_bytes(raw_wav)
            cli_out = predict_screening(wav_path)
        sample = decode(raw_wav)
        ui_out = classify_sample(sample)
        ui_job = classify_sample(sample, bundle_path=alias_path)
        self.assertEqual(ui_out["status"], "scored")
        self.assertEqual(ui_out["model_name"], "MaxAccuVocal")
        self.assertEqual(ui_out["label"], cli_out["label"])
        self.assertAlmostEqual(ui_out["probability"], cli_out["probability"], places=10)
        self.assertAlmostEqual(ui_out["probability"], ui_job["probability"], places=10)
        self.assertAlmostEqual(ui_out["score"], ui_job["score"], places=10)
        self.assertAlmostEqual(ui_out["threshold"], ui_job["threshold"], places=10)
        self.assertEqual(len(ui_out["terms"]), len(VOWEL_BRANCH_A_FEATURES))
        reconstructed = ui_out["intercept"] + sum(t["points"] for t in ui_out["terms"])
        self.assertAlmostEqual(reconstructed, ui_out["score"], places=10)

        quiet_ui = classify_sample(decode(wav(np.zeros(16000))))
        self.assertEqual(quiet_ui["status"], "insufficient")
        self.assertTrue(quiet_ui["reason"])
        self.assertIsInstance(Retake("ok"), Retake)

    def test_cloud_runtime_without_joblib_sklearn_pandas_lightgbm(self) -> None:
        if not (MODELS_DIR / "MaxAccuVocal.json").exists():
            self.skipTest("MaxAccuVocal.json not exported yet")
        probe = """
import importlib.abc
import sys
import tempfile
from pathlib import Path
import numpy as np

BLOCKED = {"joblib", "sklearn", "pandas", "lightgbm"}
for mod in list(sys.modules):
    if mod.split(".")[0] in BLOCKED:
        del sys.modules[mod]

class _BlockImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"Blocked in cloud runtime test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockImports())

from neurovoz.constants import SEED
from neurovoz.inference import classify_sample, predict_screening
from neurovoz.motor_updrs import predict_updrs_and_symptoms
from phase9.acoustics import decode
from phase9.motor_demo import predict as predict_motor
from phase9.study import model_benchmarks, screening_tables
from phase9.test_acoustics import synthetic_vowel, wav

tables = screening_tables()
assert any("MaxAccuVocal" in g["title"] and g["rows"] for g in tables), tables
bench = model_benchmarks()
live_names = {x["model"] for x in bench["live_app"]}
assert any("DueVoci v2" in m for m in live_names), live_names
assert any("MaxAccuVocal (" in m for m in live_names), live_names
assert any("MedialVox" in m for m in live_names), live_names
assert any("AccuVox" in m for m in live_names), live_names
assert len(bench["research"]) >= 10, len(bench["research"])

rng = np.random.default_rng(SEED)
raw_wav = wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000))
sample = decode(raw_wav)
ui_out = classify_sample(sample)
assert ui_out["status"] == "scored", ui_out
assert ui_out["model_name"] == "MaxAccuVocal", ui_out
assert len(ui_out["terms"]) == 81, len(ui_out["terms"])

updrs_out = predict_updrs_and_symptoms(sample)
assert updrs_out["model_version"] == "neurovoz-updrs-v1.0.0", updrs_out
assert len(updrs_out["symptoms"]) == 6, len(updrs_out["symptoms"])
motor_out = predict_motor(raw_wav, "cloud-probe-user")
assert motor_out["quality"]["passed"] is True, motor_out
assert motor_out["motor_updrs"] == updrs_out["motor_updrs"]

with tempfile.TemporaryDirectory() as tmp:
    wav_path = Path(tmp) / "cloud_probe.wav"
    wav_path.write_bytes(raw_wav)
    cli_out = predict_screening(wav_path)
assert cli_out["quality_ok"] is True, cli_out
assert cli_out["label"] == ui_out["label"]
assert abs(cli_out["probability"] - ui_out["probability"]) < 1e-10
"""
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            msg=f"Cloud isolation probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_updrs_and_explainable_symptoms_contract(self) -> None:
        if not UPDRS_MODEL_PATH.exists():
            self.skipTest("MaxAccuVocal_UPDRS.json not exported yet")
        meta = json.loads(UPDRS_MODEL_PATH.read_text())
        self.assertEqual(meta["format"], "neurovoz-updrs-symptoms-json-v1")
        self.assertEqual(meta["model_version"], UPDRS_MODEL_VERSION)
        self.assertEqual(meta["features"], list(VOWEL_BRANCH_A_FEATURES))
        self.assertEqual(len(meta["symptoms"]), 6)

        rng = np.random.default_rng(SEED)
        raw_wav = wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000))
        out = predict_updrs_and_symptoms(decode(raw_wav))
        self.assertGreaterEqual(out["motor_updrs"], 0.0)
        self.assertLessEqual(out["motor_updrs"], out["scale_max"])
        self.assertEqual(out["interval"]["coverage"], 0.9)
        self.assertEqual(len(out["top_features"]), 8)
        self.assertEqual(len(out["symptoms"]), 6)
        self.assertIn("rigidity", out["limitation_note"].lower())
        for s in out["symptoms"]:
            self.assertGreaterEqual(s["probability"], 0.0)
            self.assertLessEqual(s["probability"], 1.0)
            self.assertEqual(len(s["drivers"]), 3)
            self.assertTrue(s["explanation"])


if __name__ == "__main__":
    unittest.main()

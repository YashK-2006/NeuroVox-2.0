"""Read committed study tables and dataset benchmarks without mutating frozen artifacts."""

from __future__ import annotations

import csv
import json
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/phase_08"
HASHES = {
    "paired_comparisons.csv": "adc912b73fb555db92707a7a9dba94e1f1eac734bf8f24add061537d0e65209e",
    "intervals.csv": "3b59bb8ca65d8061dcb884ea0aece3269572ec34a1d067a3a6a6198bb6cb58f4",
}


def study_rows() -> list[dict[str, str]]:
    """Return the locked Phase 8 aggregate comparison rows after checksum verification."""
    values: dict[tuple[str, str], dict[str, str]] = {}
    for name, expected in HASHES.items():
        blob = (FOLDER / name).read_bytes()
        if sha256(blob).hexdigest() != expected:
            raise ValueError("Saved Phase 8 aggregate checksum mismatch")
        for row in csv.DictReader(StringIO(blob.decode().split("\n", 1)[1])):
            if row["partition"] not in ("test", "validation") or row["subset"] != "all":
                continue
            key = (row["partition"], row["task"])
            if name == "intervals.csv" or row["registered_comparator"] == "True":
                values.setdefault(key, {}).update(row)
    return [values[p, t] for p in ("test", "validation") for t in ("T1", "T2")]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8") as source:
            return list(csv.DictReader(source))
    except OSError:
        return []


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _rates_from_confusion(
    tp: int, tn: int, fp: int, fn: int
) -> tuple[float, float, float, float]:
    n_pos = tp + fn
    n_neg = tn + fp
    n_tot = n_pos + n_neg
    sens = tp / n_pos if n_pos else 0.0
    spec = tn / n_neg if n_neg else 0.0
    acc = (tp + tn) / n_tot if n_tot else 0.0
    bacc = 0.5 * (sens + spec)
    return acc, bacc, sens, spec


def _figshare_test_counts() -> tuple[int, int]:
    rows = _read_csv_rows(ROOT / "reports/figshare_augmentation/quality.csv")
    enrolled = sum(
        int(r["clips"])
        for r in rows
        if r.get("source") == "Figshare" and r.get("partition") == "test"
    )
    usable = sum(
        int(r["clips"])
        for r in rows
        if r.get("source") == "Figshare"
        and r.get("partition") == "test"
        and r.get("reason") == "usable"
    )
    return usable, enrolled or usable


def screening_tables() -> list[dict[str, Any]]:
    """Read committed speaker-level screening endpoint tables across cohorts."""
    groups: list[dict[str, Any]] = []
    for folder, title, context in [
        (
            "short_voice",
            "PC-GITA · short windows",
            "Acoustic model A trained on PC-GITA speakers (shortened vowel release, averaged takes).",
        ),
        (
            "italian_long_voice",
            "Italian · app recording protocol",
            "Exploratory acoustic model trained on Italian Parkinson’s sustained /a/ recordings (older controls vs PD).",
        ),
    ]:
        rows: list[list[str]] = []
        for r in _read_csv_rows(ROOT / "reports" / folder / "performance.csv"):
            if folder == "short_voice":
                if (r.get("model"), r.get("cohort"), r.get("level")) != (
                    "A",
                    "own",
                    "speaker",
                ):
                    continue
                split = "Test"
                counts = [
                    str(sum(int(r[f"{label}_{field}"]) for label in ("HC", "PD")))
                    for field in ("scored", "eligible")
                ]
            else:
                if r.get("model") != "exploratory acoustic":
                    continue
                split = r["partition"].title()
                counts = [r["scored"], r["eligible"]]
            rates = [
                f"{float(r[k]):.1%}" if r.get(k) else "Undefined"
                for k in ("sensitivity", "specificity", "balanced_accuracy")
            ]
            rows.append([split, f"{counts[0]} / {counts[1]}", *rates])
        groups.append({"title": title, "context": context, "rows": rows})

    dv_rows: list[list[str]] = []
    for r in _read_csv_rows(ROOT / "reports/duevoci_three_cohort/evaluation.csv"):
        tp, tn, fp, fn = int(r["tp"]), int(r["tn"]), int(r["fp"]), int(r["fn"])
        _, _, sens, spec = _rates_from_confusion(tp, tn, fp, fn)
        dv_rows.append(
            [
                r["partition"].title(),
                f"{r['scored']} / {r['enrolled']}",
                f"{sens:.1%}",
                f"{spec:.1%}",
                f"{float(r['balanced_accuracy']):.1%}",
            ]
        )
    if dv_rows:
        groups.append(
            {
                "title": "DueVoci v2 · Italian passage reading (B1/B2)",
                "context": (
                    "Connected-speech passage model trained on all three Italian Parkinson’s "
                    "Voice & Speech folders (Young HC, Elderly HC, PD)."
                ),
                "rows": dv_rows,
            }
        )

    nv_rows_map = {
        r["task"]: r
        for r in _read_csv_rows(ROOT / "results/neurovoz/tables/final_test_metrics.csv")
        if "task" in r
    }
    if "vowel_a_primary" in nv_rows_map:
        r = nv_rows_map["vowel_a_primary"]
        n_spk = str(int(float(r["test_speakers"])))
        groups.append(
            {
                "title": "MaxAccuVocal · NeuroVoz Castilian Spanish (/a/)",
                "context": (
                    "Research screening prototype (not a medical device). Linear SVM over "
                    "81 Branch A features trained on 85 NeuroVoz dev speakers and evaluated "
                    "once on 22 locked test speakers (AUROC 0.686)."
                ),
                "rows": [
                    [
                        "Locked test",
                        f"{n_spk} / {n_spk}",
                        f"{float(r['test_sens']):.1%}",
                        f"{float(r['test_spec']):.1%}",
                        f"{float(r['test_bacc']):.1%}",
                    ]
                ],
            }
        )

    fa = _read_json(ROOT / "reports/figshare_augmentation/evaluation.json")
    model_a = fa.get("models", {}).get("A")
    if model_a:
        usable, enrolled = _figshare_test_counts()
        groups.append(
            {
                "title": "MedialVox · Figshare telephone (/a/)",
                "context": (
                    "Logistic model over 11 Praat features trained on Figshare 23849127 "
                    "sustained-/a/ recordings passing the Phase 9 vowel gate."
                ),
                "rows": [
                    [
                        "Test (gated)",
                        f"{usable} / {enrolled}",
                        f"{float(model_a['sensitivity']):.1%}",
                        f"{float(model_a['specificity']):.1%}",
                        f"{float(model_a['balanced_accuracy']):.1%}",
                    ]
                ],
            }
        )

    bs_test = (
        _read_json(ROOT / "reports/bigvsan_short/evaluation.json")
        .get("metrics", {})
        .get("test", {})
        .get("C")
    )
    if bs_test:
        groups.append(
            {
                "title": "AccuVox · Figshare + BigVSAN short-window (/a/)",
                "context": (
                    "Logistic model over 4 short-window acoustics trained on Figshare real "
                    "speakers plus 11,998 BigVSAN clips conditioned on PC-GITA."
                ),
                "rows": [
                    [
                        "Test",
                        f"{bs_test['scored']} / {bs_test['enrolled']}",
                        f"{float(bs_test['sensitivity']):.1%}",
                        f"{float(bs_test['specificity']):.1%}",
                        f"{float(bs_test['BA']):.1%}",
                    ]
                ],
            }
        )

    multi_rows: list[list[str]] = []
    labels = {
        "late_fusion_6tasks": "6-task fusion (Locked test)",
        "listen_repeat": "Listen & Repeat (Locked test)",
        "ddk": "DDK /pa-ta-ka/ (Locked test)",
        "monologue": "Monologue (Locked test)",
    }
    for task_key, split_label in labels.items():
        if task_key not in nv_rows_map:
            continue
        r = nv_rows_map[task_key]
        n_spk = str(int(float(r["test_speakers"])))
        multi_rows.append(
            [
                split_label,
                f"{n_spk} / 22",
                f"{float(r['test_sens']):.1%}",
                f"{float(r['test_spec']):.1%}",
                f"{float(r['test_bacc']):.1%}",
            ]
        )
    if multi_rows:
        groups.append(
            {
                "title": "NeuroVoz connected speech & 6-task fusion (research)",
                "context": (
                    "Offline multi-task & connected-speech benchmarks trained on NeuroVoz "
                    "dev speakers; evaluated once on 22 locked test speakers."
                ),
                "rows": multi_rows,
            }
        )

    return groups


def model_benchmarks() -> dict[str, list[dict[str, str]]]:
    """Return complete dataset & accuracy catalog for all live and research models."""
    live_app: list[dict[str, str]] = []
    research: list[dict[str, str]] = []

    dv2 = {
        r["partition"]: r
        for r in _read_csv_rows(ROOT / "reports/duevoci_three_cohort/evaluation.csv")
    }
    if "test" in dv2:
        r = dv2["test"]
        tp, tn, fp, fn = int(r["tp"]), int(r["tn"]), int(r["fp"]), int(r["fn"])
        _, _, sens, spec = _rates_from_confusion(tp, tn, fp, fn)
        val_acc = float(dv2["validation"]["accuracy"]) if "validation" in dv2 else 0.0
        live_app.append(
            {
                "model": "DueVoci v2 (App: duevoci)",
                "task": "Italian B1/B2 connected passage reading",
                "dataset": (
                    "Italian Parkinson's Voice & Speech (Young HC + Elderly HC + PD; "
                    "69 recordings / 34 speakers)"
                ),
                "coverage": f"{r['scored']} / {r['enrolled']} test",
                "accuracy": f"{float(r['accuracy']):.1%} acc ({tp + tn}/{int(r['scored'])})",
                "balanced_accuracy": f"{float(r['balanced_accuracy']):.1%}",
                "details": f"Sens {sens:.1%}, Spec {spec:.1%}; Val {val_acc:.1%}",
            }
        )

    nv = {
        r["task"]: r
        for r in _read_csv_rows(ROOT / "results/neurovoz/tables/final_test_metrics.csv")
        if "task" in r
    }
    if "vowel_a_primary" in nv:
        r = nv["vowel_a_primary"]
        bacc = float(r["test_bacc"])
        live_app.append(
            {
                "model": "MaxAccuVocal (App: maxaccuvocal)",
                "task": "Sustained vowel /a/ PD screening (81 Branch A features)",
                "dataset": (
                    "NeuroVoz Castilian Spanish (86 verified dev speakers: 44 HC, 42 PD; "
                    "195 /a/ takes)"
                ),
                "coverage": f"{int(float(r['test_speakers']))} / 22 locked",
                "accuracy": f"{bacc:.1%} acc (14/22)",
                "balanced_accuracy": f"{bacc:.1%}",
                "details": (
                    f"AUROC {float(r['test_auroc']):.3f}; Sens {float(r['test_sens']):.1%}, "
                    f"Spec {float(r['test_spec']):.1%}; Dev CV AUROC {float(r['cv_auroc']):.3f}"
                ),
            }
        )

    up_rows = {
        r["target"]: r
        for r in _read_csv_rows(ROOT / "results/neurovoz/tables/updrs_symptom_eval.csv")
    }
    if "motor_updrs_score" in up_rows:
        u = up_rows["motor_updrs_score"]
        sym_aucs = [
            f"{label} {float(up_rows[k]['test_metric']):.2f}"
            for k, label in (
                ("dysphonia_grbas_g", "GRBAS-G"),
                ("breathiness_grbas_b", "GRBAS-B"),
                ("hypophonic_voice", "Hypophonia"),
                ("sialorrhoea", "Sialorrhoea"),
            )
            if k in up_rows and up_rows[k].get("test_metric")
        ]
        live_app.append(
            {
                "model": "MaxAccuVocal-UPDRS (App: motor & inline)",
                "task": "Sustained vowel /a/ MDS-UPDRS Part III + 6 motor symptoms",
                "dataset": (
                    f"NeuroVoz dev clinical ratings ({u['dev_n']} speakers for UPDRS: "
                    "44 HC=0 + 37 PD; 80–83 speakers for symptoms & GRBAS)"
                ),
                "coverage": f"{u['test_n']} / 22 locked",
                "accuracy": f"MAE {float(u['test_metric']):.2f} pts",
                "balanced_accuracy": (
                    f"r = {float(u['test_secondary']):.3f} (CV r={float(u['dev_secondary']):.3f})"
                ),
                "details": (
                    "Test AUROC: "
                    + ", ".join(sym_aucs)
                    + " (PD-only UPDRS r=-0.033; 90% interval cov 95.0%)"
                ),
            }
        )

    fa = (
        _read_json(ROOT / "reports/figshare_augmentation/evaluation.json")
        .get("models", {})
        .get("A")
    )
    if fa:
        usable, enrolled = _figshare_test_counts()
        acc = (int(fa["tp"]) + int(fa["tn"])) / max(1, usable)
        live_app.append(
            {
                "model": "MedialVox (App: screening)",
                "task": "Sustained vowel /a/ PD screening (11 Praat features)",
                "dataset": (
                    "Figshare 23849127 v1 telephone sustained /a/ (49 train speakers: "
                    "25 HC, 24 PD; 11 usable after gate)"
                ),
                "coverage": f"{usable} / {enrolled} gated",
                "accuracy": f"{acc:.1%} acc ({int(fa['tp']) + int(fa['tn'])}/{usable})",
                "balanced_accuracy": f"{float(fa['balanced_accuracy']):.1%}",
                "details": (
                    f"AUROC {float(fa['roc_auc']):.3f}; Sens {float(fa['sensitivity']):.1%}, "
                    f"Spec {float(fa['specificity']):.1%}; 16/{enrolled} abstained"
                ),
            }
        )

    bs = (
        _read_json(ROOT / "reports/bigvsan_short/evaluation.json")
        .get("metrics", {})
        .get("test", {})
        .get("C")
    )
    if bs:
        live_app.append(
            {
                "model": "AccuVox (App: bigvsan)",
                "task": "Short-window vowel /a/ screening (Pitch, Jitter, Shimmer, HNR)",
                "dataset": (
                    "Figshare 23849127 v1 (49 real; 81 in refit) + BigVSAN 11,998 synthetic "
                    "clips (PC-GITA conditioned)"
                ),
                "coverage": f"{bs['scored']} / {bs['enrolled']} test",
                "accuracy": f"{float(bs['accuracy']):.1%} acc ({int(bs['TP']) + int(bs['TN'])}/{int(bs['scored'])})",
                "balanced_accuracy": f"{float(bs['BA']):.1%}",
                "details": (
                    f"Sens {float(bs['sensitivity']):.1%}, Spec {float(bs['specificity']):.1%}; "
                    "identical decisions to real-only model A"
                ),
            }
        )

    cv_rows = _read_csv_rows(ROOT / "results/neurovoz/tables/train_nested_cv_results.csv")
    wavlm_lr = next(
        (
            r
            for r in cv_rows
            if r.get("task") == "listen_repeat" and r.get("branch") == "branch_b_wavlm"
        ),
        None,
    )
    if wavlm_lr:
        research.append(
            {
                "model": "NeuroVoz WavLM Listen & Repeat (LogReg L2)",
                "task": "Connected speech embeddings (WavLM-Large, 5×3 CV)",
                "dataset": (
                    f"NeuroVoz dev Listen & Repeat ({wavlm_lr['n_speakers']} speakers, "
                    f"{wavlm_lr['n_recordings']} recordings)"
                ),
                "coverage": "Dev 5×3 CV only",
                "accuracy": f"{float(wavlm_lr['spk_bacc']):.1%} CV BA",
                "balanced_accuracy": f"{float(wavlm_lr['spk_bacc']):.1%}",
                "details": (
                    f"CV AUROC {float(wavlm_lr['spk_auroc']):.3f}; "
                    f"Sens {float(wavlm_lr['spk_sens']):.1%}, Spec {float(wavlm_lr['spk_spec']):.1%}"
                ),
            }
        )

    for task_key, label, task_desc, ds_desc in (
        (
            "late_fusion_6tasks",
            "NeuroVoz 6-Task Late Fusion",
            "Mean across vowels /a..u/, DDK, Listen-Repeat, Monologue",
            "NeuroVoz dev (85 speakers across 6 speech tasks)",
        ),
        (
            "listen_repeat",
            "NeuroVoz Listen & Repeat (RF)",
            "Sentence repetition (Branch A acoustic+prosody)",
            "NeuroVoz dev (85 speakers, 1,348 takes)",
        ),
        (
            "ddk",
            "NeuroVoz DDK /pa-ta-ka/ (LogReg L2)",
            "Diadochokinetic rapid syllables (Branch A)",
            "NeuroVoz dev (79 speakers, 79 takes)",
        ),
        (
            "monologue",
            "NeuroVoz Monologue (SVM-RBF)",
            "Spontaneous monologue speech (Branch A)",
            "NeuroVoz dev (58 speakers, 58 takes)",
        ),
        (
            "vowel_i",
            "NeuroVoz Vowel /i/ (RF)",
            "Sustained /i/ phonation (Branch A)",
            "NeuroVoz dev (85 speakers, 182 takes)",
        ),
        (
            "vowel_o",
            "NeuroVoz Vowel /o/ (SVM-Linear)",
            "Sustained /o/ phonation (Branch A)",
            "NeuroVoz dev (85 speakers, 184 takes)",
        ),
        (
            "vowel_u",
            "NeuroVoz Vowel /u/ (SVM-Linear)",
            "Sustained /u/ phonation (Branch A)",
            "NeuroVoz dev (83 speakers, 104 takes)",
        ),
        (
            "vowel_e",
            "NeuroVoz Vowel /e/ (SVM-RBF)",
            "Sustained /e/ phonation (Branch A)",
            "NeuroVoz dev (85 speakers, 148 takes)",
        ),
    ):
        if task_key not in nv:
            continue
        r = nv[task_key]
        research.append(
            {
                "model": label,
                "task": task_desc,
                "dataset": ds_desc,
                "coverage": f"{int(float(r['test_speakers']))} / 22 locked",
                "accuracy": f"{float(r['test_bacc']):.1%} BA",
                "balanced_accuracy": f"{float(r['test_bacc']):.1%}",
                "details": (
                    f"Test AUROC {float(r['test_auroc']):.3f}; "
                    f"Sens {float(r['test_sens']):.1%}, Spec {float(r['test_spec']):.1%}; "
                    f"CV AUROC {float(r['cv_auroc']):.3f}"
                ),
            }
        )

    dv1 = {r["partition"]: r for r in _read_csv_rows(ROOT / "reports/duevoci/evaluation.csv")}
    if "test" in dv1:
        r = dv1["test"]
        tp, tn, fp, fn = int(r["tp"]), int(r["tn"]), int(r["fp"]), int(r["fn"])
        _, _, sens, spec = _rates_from_confusion(tp, tn, fp, fn)
        research.append(
            {
                "model": "DueVoci v1 (baseline cohort)",
                "task": "Italian B1/B2 passage reading (elderly HC vs PD)",
                "dataset": "Italian Parkinson's Voice & Speech (22 Elderly HC + 28 PD)",
                "coverage": f"{r['scored']} / {r['enrolled']} test",
                "accuracy": f"{float(r['accuracy']):.1%} acc ({tp + tn}/{int(r['scored'])})",
                "balanced_accuracy": f"{float(r['balanced_accuracy']):.1%}",
                "details": f"Sens {sens:.1%}, Spec {spec:.1%}",
            }
        )

    sv_rows = [
        r
        for r in _read_csv_rows(ROOT / "reports/short_voice/performance.csv")
        if (r.get("model"), r.get("cohort"), r.get("level")) == ("A", "own", "speaker")
    ]
    if sv_rows:
        r = sv_rows[0]
        scored = int(r["HC_scored"]) + int(r["PD_scored"])
        eligible = int(r["HC_eligible"]) + int(r["PD_eligible"])
        correct = int(r["tn"]) + int(r["tp"])
        research.append(
            {
                "model": "PC-GITA Short-Window Acoustic A",
                "task": "Shortened sustained vowel /a/ (averaged takes/speaker)",
                "dataset": "PC-GITA Spanish PD corpus (short-window speaker split)",
                "coverage": f"{scored} / {eligible} test",
                "accuracy": f"{correct / max(1, scored):.1%} acc ({correct}/{scored})",
                "balanced_accuracy": f"{float(r['balanced_accuracy']):.1%}",
                "details": (
                    f"AUROC {float(r['auc']):.3f}; Sens {float(r['sensitivity']):.1%}, "
                    f"Spec {float(r['specificity']):.1%}"
                ),
            }
        )

    for item in [x for x in study_rows() if x["partition"] == "test"]:
        task_label = (
            "Current UPDRS level (T1)"
            if item["task"] == "T1"
            else "28-day UPDRS change (T2)"
        )
        rule_txt = "Pass" if item.get("passes_numeric_rule") == "True" else "Fail"
        research.append(
            {
                "model": f"Phase 8 ElasticNet ({item['task']})",
                "task": task_label,
                "dataset": "UCI Parkinson's Telemonitoring (5,875 voice rows, 42 PD patients)",
                "coverage": f"{item['patients']} test patients ({item['days']} days)",
                "accuracy": f"MAE {float(item['model_mae']):.3f} pts",
                "balanced_accuracy": (
                    f"Base {float(item['baseline_mae']):.3f} ({item['comparator']})"
                ),
                "details": (
                    f"Paired diff {float(item['mae_difference']):+.3f} "
                    f"[{float(item['ci_low']):+.3f}, {float(item['ci_high']):+.3f}]; "
                    f"{rule_txt} rule"
                ),
            }
        )

    return {"live_app": live_app, "research": research}

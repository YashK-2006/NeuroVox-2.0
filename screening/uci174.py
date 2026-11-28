"""Fit and evaluate the UCI 174 research candidate or explain one local WAV."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import parselmouth
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase9.acoustics import Retake, analyze, decode

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datsets/uci-parkinsons-174/parkinsons.data"
REPORT = ROOT / "reports/uci174"
PRIVATE = Path.home() / ".local/share/neurovox"
FEATURES = [
    # App name, app units, UCI column, multiplier to app units.
    ("Jitter", "%", "MDVP:Jitter(%)", 100),
    ("Jitter (absolute)", "µs", "MDVP:Jitter(Abs)", 1e6),
    ("Shimmer", "%", "MDVP:Shimmer", 100),
    ("HNR", "dB", "HNR", 1),
]
NAMES = [name for name, _, _, _ in FEATURES]


def verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source checksum for {path.name}")
    return data


def read_training():
    verified(SOURCE, "a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5")
    raw = pd.read_csv(SOURCE)
    parts = raw.name.str.extract(r"^(phon_R\d+_S\d+)_(\d+)$")
    if parts.isna().any().any() or not raw.name.is_unique:
        raise ValueError("Unresolved recording identity")
    rows = pd.DataFrame({"speaker": parts[0], "take": parts[1].astype(int), "status": raw.status})
    for name, _, column, factor in FEATURES:
        rows[name] = raw[column] * factor
    if (not rows.groupby("speaker").status.nunique().eq(1).all()
            or not np.isfinite(rows[NAMES]).all().all() or rows[NAMES].duplicated().any()):
        raise ValueError("Inconsistent labels, nonfinite inputs or duplicate feature vectors")
    return rows.sort_values(["speaker", "take"])


def fit(rows):
    speakers = rows.drop_duplicates("speaker")
    weight = 1 / rows.groupby("speaker").speaker.transform("size")
    class_counts = speakers.status.value_counts()
    balanced = weight * len(speakers) / (2 * rows.status.map(class_counts))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    return model.fit(rows[NAMES], rows.status, standardscaler__sample_weight=weight,
                     logisticregression__sample_weight=balanced)


def cross_validate(rows):
    primary = rows.drop_duplicates("speaker")
    outputs = []
    folds = StratifiedKFold(8, shuffle=True, random_state=174)
    for fold, (train, test) in enumerate(folds.split(primary, primary.status), 1):
        training = rows[rows.speaker.isin(primary.iloc[train].speaker)]
        held = primary.iloc[test].copy()
        if set(training.speaker) & set(held.speaker):
            raise ValueError("Speaker overlap")
        model = fit(training)
        held["score"] = model.decision_function(held[NAMES])
        held["majority"] = int(training.drop_duplicates("speaker").status.mean() >= 0.5)
        held["fold"] = fold
        outputs.append(held)
    predictions = pd.concat(outputs)
    if not predictions.speaker.is_unique or set(predictions.speaker) != set(rows.speaker):
        raise ValueError("Incomplete out-of-fold predictions")
    return predictions


def export(model):
    scaler, head = model.steps[0][1], model.steps[1][1]
    return {"source": "UCI 174", "features": NAMES, "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": head.coef_[0].tolist(),
            "intercept": float(head.intercept_[0]), "threshold": 0.0}


def score_wav(blob, model):
    if model["features"] != NAMES:
        raise ValueError("Incompatible model schema")
    try:
        measurement = analyze(decode(blob))
        values = {(r["name"], r["unit"]): r["value"] for r in measurement["rows"]}
        vector = [values[name, unit] for name, unit, _, _ in FEATURES]
        if not np.isfinite(np.asarray(vector, dtype=float)).all():
            raise Retake("A required acoustic measurement is undefined.")
    except (Retake, parselmouth.PraatError) as exc:
        return {"decision": "insufficient recording quality", "reason": str(exc)}
    terms = (np.asarray(vector) - model["mean"]) / model["scale"] * model["coef"]
    score = float(model["intercept"] + terms.sum())
    return {"decision": "PD" if score >= model["threshold"] else "HC",
            "score": score, "threshold": model["threshold"], "intercept": model["intercept"],
            "start": measurement["start"], "end": measurement["end"],
            "values": dict(zip(NAMES, vector, strict=True)),
            "points": dict(zip(NAMES, terms.tolist(), strict=True))}


def telephone_test(model):
    source = ROOT / "datsets/figshare-and-bigvsan"
    roster = PRIVATE / "figshare-only/v1/test_decisions.csv"
    verified(roster, "323852fd5dea20574b7eb4f3a980da7117d205707f9ce871d090b5543fa0b95c")
    old = pd.read_csv(roster)
    outputs = []
    with ZipFile(source / "HC_AH.zip") as archive:
        for item in old.to_dict("records"):
            blob = (archive.read(item["member"]) if item["group"] == "HC"
                    else (source / "PD_AH" / item["member"]).read_bytes())
            if sha256(blob).hexdigest() != item["sha256"]:
                raise ValueError("Frozen Figshare WAV checksum mismatch")
            result = score_wav(blob, model)
            if "score" in result and item["reason"] == "usable":
                np.testing.assert_allclose([result["values"][k] for k in NAMES],
                                           [item[k] for k in NAMES], rtol=1e-9)
            outputs.append({"speaker": item["healthCode"], "status": int(item["group"] == "PD"),
                            "previous": item["decision"], **result})
    return pd.DataFrame(outputs)


def metrics(rows, decisions):
    out = {}
    rates = []
    for label, cls in [(0, "HC"), (1, "PD")]:
        group = decisions[rows.status == label]
        scored = group[group.isin(["HC", "PD"])]
        correct = int(scored.eq(cls).sum())
        size = len(scored)
        interval = list(binomtest(correct, size).proportion_ci()) if size else None
        rate = correct / size if size else None
        rates.append(rate)
        out[cls] = dict(total=len(group), scored=size, correct=correct, wrong=size-correct,
                        abstained=len(group)-size, correct_rate=rate, exact_95=interval)
    out["balanced_accuracy_scored"] = float(np.mean(rates)) if None not in rates else None
    return out


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def build():
    rows = read_training()
    held = cross_validate(rows)
    held["decision"] = np.where(held.score >= 0, "PD", "HC")
    model = fit(rows)
    bundle = export(model)
    # Round-trip the portable coefficients and check every UCI score against sklearn.
    bundle = json.loads(json.dumps(bundle))
    numeric = (rows[NAMES].to_numpy() - bundle["mean"]) / bundle["scale"]
    np.testing.assert_allclose(numeric @ bundle["coef"] + bundle["intercept"],
                               model.decision_function(rows[NAMES]), rtol=0, atol=1e-12)
    phones = telephone_test(bundle)
    summary = {"training_rows": len(rows), "speaker_codes": len(held),
               "cross_validation_fits": held.fold.nunique(), "full_data_fits": 1,
               "uci174": metrics(held, held.decision),
               "majority_baseline": metrics(held, held.majority.map({1: "PD", 0: "HC"})),
               "telephone_uci174": metrics(phones, phones.decision),
               "telephone_figshare": metrics(phones, phones.previous)}
    dest = PRIVATE / "uci174/v1"
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    held.to_csv(dest / "out_of_fold.csv", index=False)
    phones.to_csv(dest / "telephone_transfer.csv", index=False)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "model.json", bundle)
    write_json(REPORT / "evaluation.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("build")
    actions.add_parser("score").add_argument("wav", type=Path)
    args = parser.parse_args()
    if args.action == "build":
        os.umask(0o077)
        build()
    else:
        model = json.loads((REPORT / "model.json").read_text())
        print(json.dumps(score_wav(args.wav.read_bytes(), model), indent=2))


if __name__ == "__main__":
    main()

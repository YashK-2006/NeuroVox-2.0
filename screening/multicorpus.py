"""Run with python -m screening.multicorpus from the repository root."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase9.acoustics import SETTINGS, Retake, analyze, decode
from shortvoice.acoustics import extract as short_extract

PRIVATE = Path.home() / ".local/share/neurovox"
OUT = PRIVATE / "multicorpus-v1"
PUBLIC = Path("reports/multicorpus")
ITALY = Path("datsets/italian/Italian Parkinson's Voice and Speech")
FIG = Path("datsets/figshare-and-bigvsan")
SHORT = PRIVATE / "short-voice/run"
FIELDS = ["Jitter", "Shimmer", "HNR"]
SEED = 42


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def manifest():
    italian = (
        pd.read_csv(PRIVATE / "italian/long_voice_v1/manifest.csv")
        .query("eligible")
        .copy()
    )
    italian["primary"] = (italian.visit_order == 1) & (italian["take"] == 2)
    fig = pd.read_csv(PRIVATE / "figshare-only/v1/features_and_split.csv").rename(
        columns={"healthCode": "speaker"}
    )
    with ZipFile(FIG / "Demographics_age_sex.xlsx") as z:
        strings = [
            "".join(e.itertext()).strip()
            for e in ET.fromstring(z.read("xl/sharedStrings.xml"))
        ]
        rows = ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        demo = [
            [
                strings[int(c.findtext("{*}v"))]
                if c.get("t") == "s"
                else c.findtext("{*}v")
                for c in row[:4]
            ]
            for row in rows[1:]
        ]
    demo = pd.DataFrame(demo, columns=["speaker", "label", "age", "sex"])
    fig = fig.merge(demo, validate="one_to_one")
    fig["male"] = fig.sex.map({"M": 1, "F": 0})
    short = pd.read_csv(SHORT / "eligible.csv")
    short["primary"] = short["take"].eq(1)
    records = pd.concat(
        [
            italian.assign(corpus="Italian"),
            fig.assign(corpus="Figshare", primary=True),
            short.assign(corpus="PC-GITA"),
        ],
        ignore_index=True,
    )
    records["age"] = pd.to_numeric(records.age, errors="coerce")
    records["y"] = records.group.eq("PD").astype(int)
    assert (
        records.groupby("speaker")[["partition", "corpus", "group"]]
        .nunique()
        .max()
        .max()
        == 1
    )
    assert records.groupby("speaker").primary.sum().max() == 1
    return records[
        [
            "corpus",
            "speaker",
            "group",
            "partition",
            "member",
            "primary",
            "clip",
            "age",
            "male",
            "y",
        ]
    ]


def audio(r):
    if r.corpus == "Italian":
        return (ITALY / r.member).read_bytes()
    if r.corpus == "PC-GITA":
        return (SHORT / "wav" / (r.clip + ".wav")).read_bytes()
    if r.group == "HC":
        if (FIG / r.member).is_file():
            return (FIG / r.member).read_bytes()
        with ZipFile(FIG / "HC_AH.zip") as z:
            return z.read(r.member)
    return (FIG / "PD_AH" / Path(r.member).name).read_bytes()


def features(blob, short):
    sample = decode(blob)
    if short:
        row, _ = short_extract(sample)
    else:
        result = analyze(sample)
        row = {v["name"]: v["value"] for v in result["rows"]}
        row["used_s"] = result["end"] - result["start"]
    keys = FIELDS + (["Pitch"] if short else [])
    if any(pd.isna(row[k]) or not np.isfinite(row[k]) for k in keys):
        raise Retake("Undefined required acoustic measurement")
    return {k: row[k] for k in [*keys, "used_s"]}


def wav_score(bundle, blob):
    row = features(blob, bundle["short"])
    return bundle["pipeline"].predict_proba(pd.DataFrame([row])[bundle["fields"]])[0, 1]


def fit(pipe, d, fields):
    weights = 1 / d.groupby("speaker").speaker.transform("size")
    args = {name + "__sample_weight": weights for name in pipe.named_steps}
    return clone(pipe).fit(d[fields], d.y, **args)


def statistic(y, score, threshold, baseline):
    keep = np.isfinite(score)
    pred = score >= threshold
    pos, neg = y == 1, y == 0
    tp, tn = (keep & pred & pos).sum(), (keep & ~pred & neg).sum()
    fp, fn = (keep & pred & neg).sum(), (keep & ~pred & pos).sum()

    def ratio(a, b):
        return a / b if b else np.nan

    se, sp = ratio(tp, tp + fn), ratio(tn, tn + fp)
    auc = ap = np.nan
    if np.unique(y[keep]).size == 2:
        # Tied scores receive half credit in ROC AUC.
        a, b = score[keep & pos], score[keep & neg]
        auc = (a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()
        order = np.argsort(-score[keep], kind="stable")
        truth, ranked = y[keep][order], score[keep][order]
        ends = np.r_[np.where(np.diff(ranked))[0], len(ranked) - 1]
        hits = truth.cumsum()[ends]
        ap = (np.diff(np.r_[0, hits]) * hits / (ends + 1)).sum() / len(a)
    return {
        "accuracy": ratio(tp + tn, keep.sum()),
        "balanced_accuracy": (se + sp) / 2,
        "sensitivity": se,
        "specificity": sp,
        "precision": ratio(tp, tp + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "roc_auc": auc,
        "average_precision": ap,
        "PD_flagged": ratio(tp, pos.sum()),
        "HC_cleared": ratio(tn, neg.sum()),
        "PD_coverage": ratio(tp + fn, pos.sum()),
        "HC_coverage": ratio(tn + fp, neg.sum()),
        "paired_accuracy_gain": ratio(
            tp + tn - (keep & (y == baseline)).sum(), keep.sum()
        ),
        "paired_BA_gain": (se + sp) / 2 - 0.5,
    }


def evaluate(d, threshold, baseline):
    y, s = d.y.to_numpy(), d.score.to_numpy()
    rng = np.random.default_rng(SEED)
    values = statistic(y, s, threshold, baseline)
    samples = []
    for _ in range(2000):
        idx = np.concatenate(
            [rng.choice(ix, len(ix)) for ix in [np.flatnonzero(y == g) for g in [0, 1]]]
        )
        samples.append(statistic(y[idx], s[idx], threshold, baseline))
    ci = pd.DataFrame(samples).quantile([0.025, 0.975])
    counts = {}
    for group, x in d.groupby("group"):
        counts[group] = {
            "PD": int((x.score >= threshold).sum()),
            "HC": int((x.score < threshold).sum()),
            "abstain": int(x.score.isna().sum()),
        }
    return {
        "counts": counts,
        "metrics": {k: [v, *ci[k].tolist()] for k, v in values.items()},
    }


def save_json(path, obj):
    path.write_text(pd.Series(obj).to_json(indent=2, force_ascii=False))


def run_arm(name, d, fields):
    train = d.query("partition=='train' and reason=='usable'")
    validation = d.query("partition=='validation' and primary and reason=='usable'")
    labels = train.drop_duplicates("speaker")
    folds = list(
        StratifiedKFold(3, shuffle=True, random_state=SEED).split(labels, labels.y)
    )
    log, candidates = [], []
    for family, grid in [
        (
            "logistic",
            [
                make_pipeline(StandardScaler(), LogisticRegression(C=c))
                for c in [0.1, 1, 10]
            ],
        ),
        (
            "forest",
            [
                make_pipeline(
                    RandomForestClassifier(
                        n_estimators=100, max_depth=h, random_state=SEED
                    )
                )
                for h in [2, 4]
            ],
        ),
    ]:
        cv = []
        for pipe in grid:
            rates = []
            for a, b in folds:
                tr = train[train.speaker.isin(labels.iloc[a].speaker)]
                te = train[train.speaker.isin(labels.iloc[b].speaker)]
                pred = fit(pipe, tr, fields).predict_proba(te[fields])[:, 1]
                grouped = (
                    te.assign(score=pred).groupby("speaker")[["y", "score"]].mean()
                )
                rates.append(balanced_accuracy_score(grouped.y, grouped.score >= 0.5))
            cv.append(np.mean(rates))
        best = fit(grid[int(np.argmax(cv))], train, fields)
        scores = best.predict_proba(validation[fields])[:, 1]
        for t in [0.5, 0.4, 0.6]:
            candidates.append(
                (balanced_accuracy_score(validation.y, scores >= t), best, t, family)
            )
        log.append({"family": family, "fold_means": cv})
    _, model, t, family = max(candidates, key=lambda x: x[0])
    bundle = {
        "pipeline": model,
        "threshold": t,
        "fields": fields,
        "short": name == "short",
    }
    modelpath = OUT / (name + "-evaluated.joblib")
    joblib.dump(bundle, modelpath)
    test = d.query("partition=='test'").copy()
    usable = test.reason.eq("usable")
    test.loc[usable, "score"] = model.predict_proba(test.loc[usable, fields])[:, 1]
    test.to_csv(OUT / (name + "-test.csv"), index=False)
    primary = test[test.primary].copy()
    assert len(primary) == test.speaker.nunique()
    prior = d.query("partition=='train'").drop_duplicates("speaker").y.mean()
    baseline = int(prior > 0.5)
    result = {
        "family": family,
        "threshold": t,
        "prior": prior,
        "cv": log,
        "validation_candidates": [(x[3], x[2], x[0]) for x in candidates],
        "acoustic_selection_fits": 17,
        "train_people": train.speaker.nunique(),
        "train_takes": len(train),
    }
    dem = (
        d.query("partition=='train'")
        .drop_duplicates("speaker")
        .dropna(subset=["age", "male"])
    )
    if dem.y.nunique() == 2:
        demo = fit(
            make_pipeline(StandardScaler(), LogisticRegression()), dem, ["age", "male"]
        )
        ok = primary[["age", "male"]].notna().all(axis=1)
        primary["demo"] = np.nan
        primary.loc[ok, "demo"] = demo.predict_proba(primary.loc[ok, ["age", "male"]])[
            :, 1
        ]
        result["demographic"] = evaluate(
            primary.assign(score=primary.demo), 0.5, baseline
        )
        result["demographic_training_people"] = len(dem)
    result["primary"] = {
        c: evaluate(x, t, baseline)
        for c, x in [("overall", primary), *primary.groupby("corpus")]
    }
    means = test.groupby(
        ["corpus", "speaker", "group", "y"], as_index=False
    ).score.mean()
    result["multiple"] = {
        c: evaluate(x, t, baseline)
        for c, x in [("overall", means), *means.groupby("corpus")]
    }
    rpt = (
        test[usable]
        .assign(pred=test.loc[usable, "score"] >= t)
        .groupby("speaker")
        .pred.agg(["size", "nunique"])
    )
    result["repeat_disagree_total"] = [
        int((rpt["nunique"] > 1).sum()),
        int((rpt["size"] > 1).sum()),
    ]
    result["hashes"] = {
        p.name: digest(p.read_bytes())
        for p in [
            modelpath,
            OUT / (name + "-test.csv"),
            OUT / "split.csv",
            PUBLIC / "protocol.md",
            PUBLIC / "features.json",
        ]
    }
    metrics = PUBLIC / (name + "-evaluation.json")
    save_json(metrics, result)
    allrows = d[d.reason == "usable"]
    final = dict(bundle, pipeline=fit(model, allrows, fields))
    path = OUT / (name + "-all-data.joblib")
    joblib.dump(final, path)
    example = next(test[usable].itertuples())
    for p, b in [(modelpath, bundle), (path, final)]:
        actual = wav_score(joblib.load(p), audio(example))
        expected = b["pipeline"].predict_proba(test.loc[[example.Index], fields])[0, 1]
        assert np.isclose(actual, expected, rtol=0, atol=1e-12)
    save_json(
        PUBLIC / (name + "-refit.json"),
        {
            "speakers": allrows.speaker.nunique(),
            "takes": len(allrows),
            "model_sha256": digest(path.read_bytes()),
            "evaluation_sha256": digest(metrics.read_bytes()),
            "reload_verified": True,
        },
    )


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    d = manifest()
    d.to_csv(OUT / "split.csv", index=False)
    rows = []
    for r in d.itertuples():
        blob = audio(r)
        data, rate = sf.read(BytesIO(blob), always_2d=True)
        signal = digest(str((rate, data.shape)).encode() + data.astype("<f8").tobytes())
        try:
            row = dict(features(blob, r.corpus == "PC-GITA"), reason="usable")
        except Retake as exc:
            row = {"reason": str(exc)}
        rows.append(dict(row, decoded_hash=signal, duration=len(data) / rate))
    d = d.join(pd.DataFrame(rows))
    assert d.decoded_hash.is_unique
    d.to_csv(OUT / "measurements.csv", index=False)
    save_json(
        PUBLIC / "features.json",
        {"settings": SETTINGS, "app": FIELDS, "short": FIELDS + ["Pitch"]},
    )
    d.assign(usable=d.reason.eq("usable")).groupby(
        ["corpus", "group", "partition", "reason"]
    ).size().to_csv(PUBLIC / "flow.csv")
    for name, subset, fields in [
        ("app", d[d.corpus != "PC-GITA"], FIELDS),
        ("short", d[d.corpus == "PC-GITA"], FIELDS + ["Pitch"]),
    ]:
        run_arm(name, subset, fields)


if __name__ == "__main__":
    main()

"""Development only. Final test outcomes are consumed separately by evaluation.py."""

from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shortvoice.acoustics import CORE
from shortvoice.common import PRIVATE, PUBLIC, ROOT, digest, save, setup


def load():
    x = pd.read_csv(PRIVATE / "features.csv")
    meta = pd.read_csv(PRIVATE / "encoder_intervals.csv")
    emb = np.load(PRIVATE / "embeddings.npy")
    assert meta["clip"].equals(x["clip"]) and len(emb) == len(x)
    ef = [f"embedding_{i:03d}" for i in range(emb.shape[1])]
    d = pd.concat([x, meta.drop(columns="clip"), pd.DataFrame(emb, columns=ef)], axis=1)
    assert d.groupby("speaker").partition.nunique().eq(1).all()
    return d, ef


def repeat_stats(d, name):
    med = []
    for _, s in d.groupby("speaker")[name]:
        pairs = [abs(a - b) for a, b in combinations(s.dropna(), 2)]
        if pairs:
            med.append(np.median(pairs))
    return np.asarray(med)


def select(d):
    rows = []
    keep = []
    for name in CORE:
        deltas = repeat_stats(d, name)
        s = d[name]
        iqr = s.quantile(0.75) - s.quantile(0.25)
        delta = float(np.median(deltas)) if len(deltas) else np.nan
        reason = "retained"
        if s.notna().mean() < 0.8:
            reason = "availability below 80%"
        elif len(deltas) < d.speaker.nunique() / 2 or not delta <= iqr:
            reason = "insufficient repeat support or difference above IQR"
        elif (
            name == "NHR"
            and "HNR" in keep
            and abs(s.corr(d.HNR, method="spearman")) >= 0.90
        ):
            reason = "redundant with retained HNR"
        if reason == "retained":
            keep.append(name)
        rows.append(
            {
                "feature": name,
                "valid": int(s.count()),
                "takes": len(s),
                "repeat_speakers": len(deltas),
                "median_abs_repeat_delta": delta,
                "clip_iqr": iqr,
                "decision": reason,
            }
        )
    return keep, rows


def scorable(d, features, arm):
    valid = np.isfinite(d[features]).sum(axis=1)
    minimum = len(features) if arm == "B" else max(2, (len(features) + 1) // 2)
    return valid >= minimum


def weights(d):
    return 1 / d.groupby("speaker").speaker.transform("size").to_numpy()


def fit(train, features, arm):
    t = train.loc[scorable(train, features, arm)]
    w = weights(t)
    p = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(C=1, max_iter=3000, random_state=42)),
        ]
    )
    p.fit(t[features], t.group.eq("PD"), scale__sample_weight=w, logit__sample_weight=w)
    return p, t


def scores(d, pipeline, features, arm):
    ok = scorable(d, features, arm)
    z = pd.Series(np.nan, index=d.index)
    if ok.any():
        z.loc[ok] = pipeline.decision_function(d.loc[ok, features])
    return z


def speaker_scores(d, z):
    return (
        d[["speaker", "group"]]
        .assign(score=z)
        .groupby(["speaker", "group"], as_index=False)
        .score.mean()
        .dropna()
    )


def metric(d, threshold):
    return balanced_accuracy_score(d.group.eq("PD"), d.score > threshold)


def run():
    setup()
    d, ef = load()
    t = d.query("partition=='train'")
    v = d.query("partition=='validation'")
    people = t[["speaker", "group"]].drop_duplicates()
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    log = []
    for fold, (a, b) in enumerate(folds.split(people, people.group)):
        train = t[t.speaker.isin(people.iloc[a].speaker)]
        valid = t[t.speaker.isin(people.iloc[b].speaker)]
        assert set(train.speaker).isdisjoint(valid.speaker)
        for arm, features in [("A", select(train)[0]), ("B", ef)]:
            p, used = fit(train, features, arm)
            sv = speaker_scores(valid, scores(valid, p, features, arm))
            log.append(
                {
                    "stage": "grouped_cv",
                    "fold": fold + 1,
                    "model": arm,
                    "fit_speakers": used.speaker.nunique(),
                    "fit_clips": len(used),
                    "features": len(features),
                    "evaluation_speakers": len(sv),
                    "threshold": 0.0,
                    "balanced_accuracy": metric(sv, 0),
                }
            )
    chosen, selections = select(t)
    pd.DataFrame(selections).to_csv(PUBLIC / "selection.csv", index=False)
    bundle = {}
    config = {}
    for arm, features in [("A", chosen), ("B", ef)]:
        p, used = fit(t, features, arm)
        sv = speaker_scores(v, scores(v, p, features, arm))
        thresholds = (
            [0.0, -0.5, 0.5]
            if sv.groupby("group").size().reindex(["HC", "PD"], fill_value=0).min()
            >= 10
            else [0.0]
        )
        th = max(thresholds, key=lambda q: metric(sv, q))
        config[arm] = {
            "inputs": features,
            "threshold": th,
            "fit_speakers": int(used.speaker.nunique()),
            "fit_clips": len(used),
            "fit_class_speakers": used.groupby("group").speaker.nunique().to_dict(),
            "fit_class_clips": used.group.value_counts().to_dict(),
        }
        bundle[arm] = {"pipeline": p, "features": features, "threshold": th}
        log.append(
            {
                "stage": "validation",
                "fold": 0,
                "model": arm,
                "fit_speakers": used.speaker.nunique(),
                "fit_clips": len(used),
                "features": len(features),
                "evaluation_speakers": len(sv),
                "threshold": th,
                "balanced_accuracy": metric(sv, th),
            }
        )
    dummy = DummyClassifier(strategy="prior", random_state=42).fit(
        np.ones((len(people), 1)), people.group.eq("PD")
    )
    bundle["dummy"] = dummy
    pp = PRIVATE / "frozen.joblib"
    joblib.dump(bundle, pp)
    reloaded = joblib.load(pp)
    for arm in ["A", "B"]:
        k = bundle[arm]
        kk = reloaded[arm]
        np.testing.assert_equal(
            scores(v, k["pipeline"], k["features"], arm).values,
            scores(v, kk["pipeline"], kk["features"], arm).values,
        )
    pd.DataFrame(log).to_csv(PUBLIC / "training_log.csv", index=False)
    save(
        PRIVATE / "freeze.json",
        {
            "models": config,
            "aggregation": "mean take log-odds",
            "seed": 42,
            "C": 1,
            "protocol_hash": digest(
                (ROOT / "docs/short_voice_protocol.md").read_bytes()
            ),
            "bundle_sha256": digest(pp.read_bytes()),
            "split_hash": digest((PRIVATE / "speaker_split.csv").read_bytes()),
            "dummy_class_prior": dummy.class_prior_.tolist(),
        },
    )
    print(pd.DataFrame(log).tail(2).to_string(index=False))


if __name__ == "__main__":
    run()

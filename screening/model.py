"""Grouped selection and fully paired uncertainty at both output levels."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from screening.corpus import SEED
from screening.features import INPUTS


def fit_models(rows, c):
    y = rows.group.eq("PD").astype(int)
    weights = 1 / rows.groupby("participant").participant.transform("size")
    x = rows[INPUTS]
    dummy = DummyClassifier(strategy="prior", random_state=SEED).fit(
        x, y, sample_weight=weights
    )
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=c, random_state=SEED, max_iter=3000)
    )
    model.fit(
        x,
        y,
        standardscaler__sample_weight=weights,
        logisticregression__sample_weight=weights,
    )
    return {"dummy": dummy, "logistic": model}


def scores(models, rows):
    out = rows[["path", "participant", "group"]].copy()
    out["y"] = out.group.eq("PD").astype(int)
    if len(rows):
        out["dummy"] = models["dummy"].predict_proba(rows[INPUTS])[:, 1] - 0.5
        out["logistic"] = models["logistic"].decision_function(rows[INPUTS])
    else:
        out["dummy"] = out["logistic"] = pd.Series(dtype=float)
    return out


def select(rows):
    people = rows[["participant", "group"]].drop_duplicates().sort_values("participant")
    if people.groupby("group").size().reindex(["PD", "HC"], fill_value=0).min() < 5:
        raise ValueError(
            "Five usable development participants per class required for registered CV"
        )
    assignment = {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, val) in enumerate(folds.split(people, people.group)):
        assignment.update(dict.fromkeys(people.participant.iloc[val], fold))
    log = []
    for c in (0.01, 0.1, 1.0, 10.0):
        oof = []
        for fold in range(5):
            val = rows.participant.map(assignment).eq(fold)
            pred = scores(fit_models(rows[~val], c), rows[val])
            oof.append(pred)
        grouped = participant_scores(pd.concat(oof))
        stats = metrics(grouped.y.to_numpy(), grouped.logistic.to_numpy())
        log.append(
            {"C": c, "oof_participant_balanced_accuracy": stats["balanced_accuracy"]}
        )
    best = max(log, key=lambda r: r["oof_participant_balanced_accuracy"])
    return (
        fit_models(rows, best["C"]),
        best["C"],
        pd.DataFrame(log),
        people.assign(fold=people.participant.map(assignment)),
    )


def participant_scores(frame):
    return frame.groupby(["participant", "y"], as_index=False)[
        ["dummy", "logistic"]
    ].mean()


def metrics(y, score):
    positive = score >= 0
    pos, neg = y == 1, y == 0
    tp, fn = int(positive[pos].sum()), int((~positive[pos]).sum())
    tn, fp = int((~positive[neg]).sum()), int(positive[neg].sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    auc = roc_auc_score(y, score) if pos.any() and neg.any() else np.nan
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2,
        "roc_auc": auc,
    }


def evaluate(recordings, draws=2000):
    people = participant_scores(recordings)
    rng = np.random.default_rng(SEED)
    groups = [people.participant[people.y == y].to_numpy() for y in (0, 1)]
    samples = []
    if min(map(len, groups)) >= 2:
        samples = [
            np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
            for _ in range(draws)
        ]
    rows = []
    for level, frame in (("recording", recordings), ("participant", people)):
        y = frame.y.to_numpy()
        by_id = frame.reset_index(drop=True).groupby("participant").indices
        points = {}
        distributions = {}
        for name in ("dummy", "logistic"):
            s = frame[name].to_numpy()
            m = metrics(y, s)
            points[name] = m
            distributions[name] = []
            for ids in samples:
                idx = np.concatenate([by_id[k] for k in ids])
                distributions[name].append(metrics(y[idx], s[idx]))
            for metric, value in m.items():
                ci = [np.nan, np.nan]
                if samples and metric not in ("tn", "fp", "fn", "tp"):
                    ci = np.quantile(
                        [v[metric] for v in distributions[name]], [0.025, 0.975]
                    )
                rows.append(
                    {
                        "level": level,
                        "model": name,
                        "metric": metric,
                        "value": value,
                        "lo": ci[0],
                        "hi": ci[1],
                    }
                )
        paired = [
            a["balanced_accuracy"] - b["balanced_accuracy"]
            for a, b in zip(
                distributions["logistic"], distributions["dummy"], strict=True
            )
        ]
        ci = np.quantile(paired, [0.025, 0.975]) if paired else [np.nan, np.nan]
        rows.append(
            {
                "level": level,
                "model": "logistic - dummy",
                "metric": "balanced_accuracy_gain",
                "value": points["logistic"]["balanced_accuracy"]
                - points["dummy"]["balanced_accuracy"],
                "lo": ci[0],
                "hi": ci[1],
            }
        )
    return pd.DataFrame(rows)


def gate(counts, table):
    reasons = []
    for r in counts.itertuples():
        if r.usable_participants < 10:
            reasons.append(f"{r.group}: fewer than 10 usable test speakers")
        for kind in ("participants", "recordings"):
            n = getattr(r, "candidate_" + kind)
            if not n or getattr(r, "usable_" + kind) / n < 0.8:
                reasons.append(f"{r.group}: usable {kind} below 80%")
    for level in ("participant", "recording"):
        rows = table[table.level.eq(level)].set_index(["model", "metric"])
        for metric in ("sensitivity", "specificity"):
            if not rows.loc[("logistic", metric), "value"] >= 0.7:
                reasons.append(f"{level}: {metric} missed or unestimable")
        if not rows.loc[("logistic - dummy", "balanced_accuracy_gain"), "lo"] > 0:
            reasons.append(f"{level}: paired lower bound did not exceed zero")
    return reasons

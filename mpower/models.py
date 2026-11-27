"""Speaker-weighted development, locked scoring, and stratified cluster intervals."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from screening.features import INPUTS
from screening.model import fit_models

from .cohort import ID, SEED

NAMES = ("dummy", "acoustic", "age_sex")


def demography(rows, median):
    age = pd.to_numeric(rows.age, errors="coerce")
    return np.column_stack(
        [age.fillna(median), age.isna(), rows.sex.eq("male"), rows.sex.eq("female")]
    )


def score(name, package, rows):
    if not len(rows):
        return np.array([])
    model = package["estimator"]
    if name == "dummy":
        return model.predict_proba(rows[INPUTS])[:, 1] - 0.5
    x = rows[INPUTS] if name == "acoustic" else demography(rows, package["age_median"])
    return model.decision_function(x)


def fit(train, val):
    if set(train[ID]) & set(val[ID]):
        raise ValueError("Train/validation participant overlap")
    for block in (train, val):
        if set(block.group) != {"PD", "control"}:
            raise ValueError(
                "Both classes need usable training and validation recordings"
            )
    train = train.rename(columns={ID: "participant"})
    demo = train.drop_duplicates("participant")
    ages = pd.to_numeric(demo.age, errors="coerce").dropna()
    median = float(ages.median()) if len(ages) else 0.0
    x = demography(demo, median)
    chosen, best, log = {}, {}, []
    for c in (0.01, 0.1, 1.0, 10.0):
        acoustic = fit_models(train, c)
        demo_fit = make_pipeline(
            StandardScaler(), LogisticRegression(C=c, random_state=SEED, max_iter=3000)
        ).fit(x, demo.group.eq("PD").astype(int))
        choices = {
            "dummy": {"estimator": acoustic["dummy"]},
            "acoustic": {"estimator": acoustic["logistic"]},
            "age_sex": {"estimator": demo_fit, "age_median": median},
        }
        for name, package in choices.items():
            if name == "dummy" and c != 0.01:
                continue
            pred = (
                val[[ID, "group"]]
                .assign(s=score(name, package, val))
                .groupby([ID, "group"], as_index=False)
                .s.mean()
            )
            y = pred.group.eq("PD")
            for threshold in (0.0,) if name == "dummy" else (0.0, -0.5, 0.5, -1.0, 1.0):
                positive = pred.s >= threshold
                ba = float((positive[y].mean() + (~positive[~y]).mean()) / 2)
                log.append(
                    {
                        "model": name,
                        "C": c if name != "dummy" else None,
                        "threshold": threshold,
                        "validation_BA": ba,
                    }
                )
                if name not in best or ba > best[name]:
                    best[name] = ba
                    chosen[name] = dict(
                        package, threshold=threshold, C=c if name != "dummy" else None
                    )
    return chosen, pd.DataFrame(log)


def predictions(models, frame):
    out = frame[[ID, "group", "day", "recordId", "medTimepoint", *INPUTS]].copy()
    for name, package in models.items():
        out[name] = score(name, package, frame)
    return out


class MetricPlan:
    """Pre-sort tied scores once. A bootstrap draw changes only speaker multiplicities."""

    def __init__(self, y, scores, threshold, codes):
        self.y = y
        self.pos = scores >= threshold
        self.codes = codes
        self.w = 1 / np.bincount(codes)[codes]
        self.bins = np.unique(scores, return_inverse=True)[1]
        self.k = self.bins.max() + 1 if len(self.bins) else 0

    def compute(self, multiples):
        w = self.w * multiples[self.codes]
        y, pos = self.y, self.pos
        tn, fp, fn, tp = [w[z].sum() for z in (~y & ~pos, ~y & pos, y & ~pos, y & pos)]
        sens = tp / (tp + fn) if tp + fn else np.nan
        spec = tn / (tn + fp) if tn + fp else np.nan
        wp, wn = [
            np.bincount(self.bins[mask], weights=w[mask], minlength=self.k)
            for mask in (y, ~y)
        ]
        auc = (
            np.dot(wp, wn.cumsum() - 0.5 * wn) / (wp.sum() * wn.sum())
            if wp.sum() * wn.sum()
            else np.nan
        )
        return np.array([sens, spec, (sens + spec) / 2, auc, tn, fp, fn, tp])


def evaluate(pred, models, draws=2000):
    grouped = pred.groupby([ID, "group"], as_index=False)[list(NAMES)].mean()
    people = grouped[ID].tolist()
    strata = [np.flatnonzero(grouped.group.to_numpy() == s) for s in ("control", "PD")]
    rng = np.random.default_rng(SEED)
    bootstrap = []
    if all(len(s) >= 2 for s in strata):
        for _ in range(draws):
            sampled = np.concatenate(
                [rng.choice(s, len(s), replace=True) for s in strata]
            )
            bootstrap.append(np.bincount(sampled, minlength=len(people)))
    rows = []
    keys = [
        "sensitivity",
        "specificity",
        "balanced_accuracy",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    for level, frame in (("participant", grouped), ("single_recording", pred)):
        codes = pd.Categorical(frame[ID], categories=people).codes.astype(int)
        y = frame.group.eq("PD").to_numpy()
        points, reps = {}, {}
        for n in NAMES:
            scores = frame[n].to_numpy(dtype=float)
            t = models[n]["threshold"]
            plan = MetricPlan(y, scores, t, codes)
            point = plan.compute(np.ones(len(people)))
            dist = np.array([plan.compute(m) for m in bootstrap])
            points[n], reps[n] = point, dist
            for j, k in enumerate(keys):
                lo, hi = (
                    np.quantile(dist[:, j], [0.025, 0.975])
                    if len(dist)
                    else (np.nan, np.nan)
                )
                rows.append([level, n, k, point[j], lo, hi])
            for correct, k in zip(
                (
                    ~y & (scores < t),
                    ~y & (scores >= t),
                    y & (scores < t),
                    y & (scores >= t),
                ),
                keys[4:],
            ):
                rows.append([level, n, k + "_raw", int(correct.sum()), np.nan, np.nan])
        for ref in ("dummy", "age_sex"):
            lo, hi = (
                np.quantile(reps["acoustic"][:, 2] - reps[ref][:, 2], [0.025, 0.975])
                if bootstrap
                else (np.nan, np.nan)
            )
            rows.append(
                [
                    level,
                    "acoustic minus " + ref,
                    "balanced_accuracy_gain",
                    points["acoustic"][2] - points[ref][2],
                    lo,
                    hi,
                ]
            )
    return pd.DataFrame(
        rows, columns=["level", "model", "metric", "estimate", "ci_low", "ci_high"]
    )

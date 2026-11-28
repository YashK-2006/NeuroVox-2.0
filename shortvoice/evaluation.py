"""Score locked models. Bootstrap speakers jointly for the paired comparison."""

import json

import joblib
import numpy as np
import pandas as pd

from shortvoice.common import PRIVATE, PUBLIC, ROOT, digest, save, setup
from shortvoice.model import load, scores

METRICS = ["sensitivity", "specificity", "balanced_accuracy", "auc"]


def summarize(scored, th):
    # One row per take or per speaker. Integrate take outcomes within each
    # speaker first, including the PD/HC pairwise ordering probability for AUC.
    groups = [
        list(g.groupby("speaker").score) for _, g in scored.groupby("group", sort=True)
    ]
    if len(groups) != 2:
        raise ValueError("Independent intervals require both scored classes")
    hc, pd_ = groups
    spec = np.array([(s <= th).mean() for _, s in hc])
    sens = np.array([(s > th).mean() for _, s in pd_])
    wins = np.zeros((len(pd_), len(hc)))
    for i, (_, p) in enumerate(pd_):
        for j, (_, h) in enumerate(hc):
            diff = p.to_numpy()[:, None] - h.to_numpy()
            wins[i, j] = np.mean((diff > 0) + 0.5 * (diff == 0))
    rng = np.random.default_rng(42)

    def counts(n):
        return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, 2000)]) / n

    wp, wh = counts(len(pd_)), counts(len(hc))
    se, sp = wp @ sens, wh @ spec
    return np.column_stack(
        [se, sp, (se + sp) / 2, np.einsum("ij,ij->i", wp @ wins, wh)]
    )


def run():
    setup()
    f = json.loads((PRIVATE / "freeze.json").read_text())
    path = PRIVATE / "frozen.joblib"
    assert f["bundle_sha256"] == digest(path.read_bytes()) and f[
        "protocol_hash"
    ] == digest((ROOT / "docs/short_voice_protocol.md").read_bytes())
    assert f["split_hash"] == digest((PRIVATE / "speaker_split.csv").read_bytes())
    bundle = joblib.load(path)
    d, _ = load()
    t = d.query("partition=='test'").copy()
    for arm in ["A", "B"]:
        k = bundle[arm]
        t[arm] = scores(t, k["pipeline"], k["features"], arm)
    t.to_csv(
        PRIVATE / "test_predictions.csv",
        columns=[
            "clip",
            "speaker",
            "group",
            "A",
            "B",
            "start_sample",
            "end_sample",
            "encoder_start",
            "encoder_end",
        ],
        index=False,
    )
    matched = (
        t.A.notna()
        & t.B.notna()
        & (t.encoder_start == t.start_sample)
        & (t.encoder_end == t.end_sample)
    )
    rows = []
    paired = {}
    conflict = []
    recovery = []
    prior = float(bundle["dummy"].class_prior_[1])
    dummy = np.log(prior / (1 - prior))
    for arm in ["A", "B"]:
        threshold = bundle[arm]["threshold"]
        for group, sub in t.groupby("group"):
            recovered = sub[sub.A.isna()]
            available = recovered.B.dropna()
            correct = int(
                ((available > bundle["B"]["threshold"]) == (group == "PD")).sum()
            )
            if arm == "B":
                recovery.append(
                    {
                        "group": group,
                        "A_unscored": len(recovered),
                        "B_recovered": len(available),
                        "correct": correct,
                        "incorrect": len(available) - correct,
                        "still_unavailable": len(recovered) - len(available),
                    }
                )
        ok = t[t[arm].notna()].copy()
        mult = ok.groupby("speaker").filter(lambda v: len(v) > 1).copy()
        varying = (
            mult.assign(decision=mult[arm] > threshold)
            .groupby(["group", "speaker"])
            .decision.nunique()
        )
        for g in ["HC", "PD"]:
            vg = varying[varying.index.get_level_values("group") == g]
            conflict.append(
                {
                    "model": arm,
                    "group": g,
                    "multiple_usable": len(vg),
                    "conflicting": int((vg > 1).sum()),
                }
            )
        for cohort, subset in [("own", ok), ("matched", t[matched])]:
            takes = subset[["speaker", "group", arm]].rename(columns={arm: "score"})
            for level, x in [
                (
                    "speaker",
                    takes.groupby(["speaker", "group"], as_index=False).score.mean(),
                ),
                ("take", takes),
            ]:
                for label, data, th in [
                    (arm, x, threshold),
                    ("dummy", x.assign(score=dummy), 0.0),
                ]:
                    z = summarize(data, th)
                    if cohort == "matched" and label == arm:
                        paired[arm, level] = z
                    y = data.group.eq("PD")
                    p = data.score > th
                    row = {
                        "model": label,
                        "cohort": cohort,
                        "eligibility_model": arm,
                        "level": level,
                        "tn": int((~y & ~p).sum()),
                        "fp": int((~y & p).sum()),
                        "fn": int((y & ~p).sum()),
                        "tp": int((y & p).sum()),
                    }
                    for g in ["HC", "PD"]:
                        all_g = t[t.group == g]
                        n = len(all_g) if level == "take" else all_g.speaker.nunique()
                        k = int((data.group == g).sum())
                        row.update(
                            {
                                g + "_eligible": n,
                                g + "_scored": k,
                                g + "_unscored": n - k,
                                g + "_coverage": k / n,
                            }
                        )
                    for idx, metric in enumerate(METRICS):
                        row[metric] = z[0, idx]
                        row[metric + "_lo"], row[metric + "_hi"] = np.quantile(
                            z[1:, idx], [0.025, 0.975]
                        )
                    rows.append(row)
    pd.DataFrame(rows).to_csv(PUBLIC / "performance.csv", index=False)
    comparisons = []
    for level in ["speaker", "take"]:
        delta = paired["B", level] - paired["A", level]
        for i, metric in enumerate(METRICS):
            lo, hi = np.quantile(delta[1:, i], [0.025, 0.975])
            comparisons.append(
                {
                    "level": level,
                    "metric": metric,
                    "B_minus_A": delta[0, i],
                    "lo": lo,
                    "hi": hi,
                }
            )
    pd.DataFrame(comparisons).to_csv(PUBLIC / "paired.csv", index=False)
    pd.DataFrame(recovery).to_csv(PUBLIC / "recovery.csv", index=False)
    pd.DataFrame(conflict).to_csv(PUBLIC / "disagreement.csv", index=False)
    # Pick the scored clip nearest the median A score without using its label.
    ix = (t.A - t.A.median()).abs().idxmin()
    a = bundle["A"]
    pipe = a["pipeline"]
    xx = t.loc[[ix], a["features"]]
    contributions = pipe[:-1].transform(xx)[0] * pipe[-1].coef_[0]
    intercept = float(pipe[-1].intercept_[0])
    logit = float(t.loc[ix, "A"])
    assert np.isclose(contributions.sum() + intercept, logit, atol=1e-12, rtol=0)
    pd.DataFrame(
        {"feature": a["features"], "log_odds_contribution": contributions}
    ).to_csv(PUBLIC / "contributions.csv", index=False)
    save(
        PUBLIC / "explanation.json",
        {
            "intercept": intercept,
            "log_odds": logit,
            "threshold": a["threshold"],
            "error": float(abs(contributions.sum() + intercept - logit)),
            "selection": "nearest median acoustic test log-odds; ties in manifest order",
        },
    )
    print(
        pd.DataFrame(rows)
        .query("cohort=='own' and level=='speaker'")
        .loc[:, ["model", "tp", "fn", "tn", "fp", "balanced_accuracy", "auc"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()

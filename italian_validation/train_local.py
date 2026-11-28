"""Fit a separate Italian head after the frozen external evaluation has been sealed."""

import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from mpower.cohort import ID, split
from shortvoice.common import ROOT, save
from shortvoice.model import fit, scores
from italian_validation.freeze import FEATURES, WORK, file_hash, locked
from italian_validation.report import select_first, metrics
from italian_validation.run import PREP, SCORED, verify_score

LOCAL = WORK / "local_training"
PUBLIC = ROOT / "reports/italian_training"
PLAN = ROOT / "docs/italian_local_training.md"


def run():
    locked()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    _, external = verify_score()
    visits = pd.read_csv(PREP / "speaker_visits.csv")
    roster = visits.loc[
        visits.group.isin(["HC", "PD"]), ["speaker", "group"]
    ].drop_duplicates()
    assign = split(roster.rename(columns={"speaker": ID})).rename(
        columns={ID: "speaker"}
    )
    x = pd.read_csv(PREP / "features.csv", keep_default_na=False).merge(
        assign, on=["speaker", "group"], validate="many_to_one"
    )
    for name in FEATURES:
        x[name] = pd.to_numeric(x[name], errors="coerce")
    assert (
        x.groupby("speaker").partition.nunique().eq(1).all()
        and assign.speaker.is_unique
    )
    train = x[x.partition.eq("train") & x.reason.eq("")]
    ps = assign[assign.partition.eq("train")]
    prior = DummyClassifier(strategy="prior", random_state=42).fit(
        np.ones((len(ps), 1)), ps.group.eq("PD")
    )
    ref = pd.read_csv(
        SCORED / "scores.csv", converters={"score": lambda v: float(v) if v else np.nan}
    )
    ref = select_first(visits[visits.group.isin(["HC", "PD"])], ref)
    ref = ref.loc[ref.visit_order.eq(1), ["speaker", "score"]].rename(
        columns={"score": "original"}
    )
    if not LOCAL.exists():
        p, used = fit(train, FEATURES, "A")
        with TemporaryDirectory(dir=WORK) as tmp:
            stage = Path(tmp) / "local_training"
            stage.mkdir()
            assign.to_csv(stage / "split.csv", index=False)
            joblib.dump(
                dict(features=FEATURES, pipeline=p, prior=prior, threshold=0.0),
                stage / "italian_acoustic.joblib",
            )
            freeze = dict(
                protocol_sha256=file_hash(PLAN),
                features=FEATURES,
                threshold=0.0,
                seed=42,
                C=1.0,
                fit_takes=len(used),
                fit_speakers=used.speaker.nunique(),
                class_speakers=used.groupby("group").speaker.nunique().to_dict(),
                external_predictions_sha256=external["predictions_sha256"],
                external_registration_sha256=external["registration_sha256"],
                split_sha256=file_hash(stage / "split.csv"),
                bundle_sha256=file_hash(stage / "italian_acoustic.joblib"),
            )
            save(stage / "freeze.json", freeze)
            stage.rename(LOCAL)
    freeze = json.loads((LOCAL / "freeze.json").read_text())
    path = LOCAL / "italian_acoustic.joblib"
    assert (
        file_hash(PLAN) == freeze["protocol_sha256"]
        and file_hash(path) == freeze["bundle_sha256"]
        and file_hash(LOCAL / "split.csv") == freeze["split_sha256"]
    )
    assert (
        freeze["external_registration_sha256"] == external["registration_sha256"]
        and freeze["external_predictions_sha256"] == external["predictions_sha256"]
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(LOCAL / "split.csv"), assign.reset_index(drop=True)
    )
    bundle = joblib.load(path)
    selected = (
        x[x.visit_order.eq(1) & x["take"].eq(1)]
        .sort_values("reason")
        .drop_duplicates("speaker")
    )
    targets = assign[assign.partition.isin(["validation", "test"])].merge(
        selected,
        on=["speaker", "group", "partition"],
        how="left",
        validate="one_to_one",
    )
    ok = targets.reason.eq("")
    targets["score"] = np.nan
    targets.loc[ok, "score"] = scores(
        targets.loc[ok], bundle["pipeline"], FEATURES, "A"
    )
    targets = targets.merge(ref, on="speaker", validate="one_to_one")
    scored = targets.score.notna()
    prob = bundle["prior"].predict_proba(np.ones((scored.sum(), 1)))[:, 1]
    targets["dummy"] = np.nan
    targets.loc[scored, "dummy"] = np.log(prob / (1 - prob))
    np.testing.assert_array_equal(targets.original.notna(), scored)
    if (LOCAL / "decisions.csv").exists():
        existing = pd.read_csv(
            LOCAL / "decisions.csv",
            converters={
                k: lambda v: float(v) if v else np.nan
                for k in ["score", "dummy", "original"]
            },
        )
        np.testing.assert_array_equal(
            existing[["score", "dummy", "original"]].to_numpy(),
            targets[["score", "dummy", "original"]].to_numpy(),
        )
    targets[["speaker", "group", "partition", "score", "dummy", "original"]].to_csv(
        LOCAL / "decisions.csv", index=False
    )
    rows = []
    for part, g in targets.groupby("partition"):
        for key, label in [
            ("score", "Italian acoustic"),
            ("dummy", "Italian training prior"),
            ("original", "Frozen PC-GITA (cached)"),
        ]:
            rows.append({**metrics(g, key, True), "model": label, "partition": part})
    results = pd.DataFrame(rows)
    results.to_csv(PUBLIC / "performance.csv", index=False)
    counts = assign.groupby(["partition", "group"]).size().rename("speakers").to_frame()
    counts["takes"] = x.groupby(["partition", "group"]).size()
    counts.to_csv(PUBLIC / "split.csv")
    assert file_hash(SCORED / "scores.csv") == external["predictions_sha256"]
    save(
        PUBLIC / "verification.json",
        {
            **freeze,
            "speaker_partition_overlap": 0,
            "frozen_external_predictions_intact": True,
            "validation_and_test_first_takes_only": True,
            "no_features_from_test_used_in_fit": True,
            "uci_unlock": "unset",
        },
    )
    test = results.query("partition=='test' and model=='Italian acoustic'").iloc[0]
    table = "\n".join(
        f"| {r.partition} | {r.model} | {r.scored}/{r.eligible} | {r.tn}/{r.fp}/{r.fn}/{r.tp} | {r.sensitivity:.1%} | {r.specificity:.1%} | {r.balanced_accuracy:.1%} ({r.balanced_accuracy_lo:.1%}–{r.balanced_accuracy_hi:.1%}) | {r.auc:.3f} |"
        for r in results.itertuples()
    )
    (
        PUBLIC / "report.md"
    ).write_text(f"""# Italian-trained acoustic classifier • Exploratory internal evaluation

A separate logistic regression was fitted on **{freeze["fit_takes"]} real Italian sustained /a/ takes from {freeze["fit_speakers"]} linked speakers** ({freeze["class_speakers"]["PD"]} PD and {freeze["class_speakers"]["HC"]} older controls). The median imputer, standardization and logistic head were fitted on the Italian training partition using pitch, local jitter, local shimmer, and HNR. Each speaker had total weight one. All takes and visits belonging to that key stayed in the same partition. The fixed zero log-odds cutoff was registered before fitting.

| Partition | Model | Scored / eligible | TN/FP/FN/TP | Sensitivity | Specificity | Balanced accuracy (95% CI) | ROC AUC |
|---|---|---|---|---:|---:|---:|---:|
{table}

The Italian-trained model identified {int(test.tp)} of {int(test.tp + test.fn)} PD speakers and {int(test.tn)} of {int(test.tn + test.fp)} controls on its local test partition. The prior baseline reflects the composition of the Italian training speakers. The original PC-GITA scores in the table come from the previously sealed external decisions. Both comparisons use the same first take and eligible speakers within a partition. Intervals resample speakers by diagnosis with seed 42 and 2,000 draws. Small classes produce coarse uncertainty estimates; perfect classification in such a class gives a degenerate percentile interval.

The recorded sample rates differ by group. Older-control takes were recorded at {", ".join(str(int(rate)) for rate in sorted(x.loc[x.group.eq("HC"),"rate"].unique()))} Hz; PD takes include {", ".join(str(int(rate)) for rate in sorted(x.loc[x.group.eq("PD"),"rate"].unique()))} Hz. All clips were converted to the common analysis rate before measuring them. Differences in acquisition could still influence the learned features. These results do not isolate a biological cause.

This is internal performance within one Italian acquisition corpus. The complete cohort had already been used to report the frozen PC-GITA model's external performance when this follow-up was requested. These speakers were withheld from the Italian fit, but this follow-up is exploratory. Validation on new independently collected speakers is still outstanding. The app continues to display screening unavailable.

[Split counts](split.csv) · [Performance table](performance.csv) · [Training receipt](verification.json) · [Training protocol and command](../../docs/italian_local_training.md) · [Original external evaluation](../italian_validation/report.md)
""")
    print(
        f"Verified separate Italian fit: {freeze['fit_takes']} takes, {freeze['fit_speakers']} training speakers. Internal test BA {test.balanced_accuracy:.3f}."
    )


if __name__ == "__main__":
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()

"""Aggregate the immutable scores from the external cohort."""

import os

os.environ["MPLBACKEND"] = "Agg"
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from shortvoice.common import save
from shortvoice.evaluation import summarize
from italian_validation.freeze import OUT, WORK, file_hash


def select_first(visits, scores):
    first = (
        scores[scores["take"].eq(1)]
        .sort_values(["visit", "reason"])
        .drop_duplicates("visit")
    )
    result = visits[["speaker", "visit", "group", "visit_order"]].merge(
        first,
        on=["speaker", "visit", "group", "visit_order"],
        how="left",
        validate="one_to_one",
    )
    result["reason"] = result.reason.fillna("missing_VA1")
    return result


def metrics(all_people, field, cluster_ci):
    x = all_people[all_people[field].notna()].copy()
    x["score"] = x[field]
    pd_case = x.group.eq("PD")
    positive = x.score.gt(0)
    tn, fp, fn, tp = [
        int(v.sum())
        for v in [
            ~pd_case & ~positive,
            ~pd_case & positive,
            pd_case & ~positive,
            pd_case & positive,
        ]
    ]
    se = tp / (fn + tp) if fn + tp else np.nan
    sp = tn / (tn + fp) if tn + fp else np.nan
    auc = roc_auc_score(pd_case, x.score) if pd_case.nunique() == 2 else np.nan
    row = dict(
        model="frozen_acoustic" if field == "score" else "training_prior",
        eligible=len(all_people),
        scored=len(x),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        sensitivity=se,
        specificity=sp,
        balanced_accuracy=(se + sp) / 2,
        auc=auc,
    )
    if cluster_ci and pd_case.nunique() == 2:
        assert x.speaker.is_unique
        draws = summarize(x, 0.0)
        mid = draws[0]
        np.testing.assert_allclose(mid, [se, sp, (se + sp) / 2, auc], atol=1e-12)
        for i, k in enumerate(
            ["sensitivity", "specificity", "balanced_accuracy", "auc"]
        ):
            row[k + "_lo"], row[k + "_hi"] = np.clip(
                np.quantile(draws[1:, i], [0.025, 0.975]), 0, 1
            )
    return row


def consensus(scores, label):
    out = []
    for g in ["PD", "HC"]:
        rows = scores[scores.group.eq(g) & scores.score.notna()].copy()
        stats = (
            rows.assign(decision=rows.score.gt(0))
            .groupby("speaker")
            .decision.agg(["size", "nunique"])
        )
        assess = stats[stats["size"] >= 2]
        yes = int(assess["nunique"].gt(1).sum())
        out.append(
            dict(
                scope=label,
                group=g,
                with_two_or_more=len(assess),
                changed=yes,
                change_fraction=yes / len(assess) if len(assess) else np.nan,
            )
        )
    return out


def publish(reg, receipt):
    visits = pd.read_csv(WORK / "prepared/speaker_visits.csv")
    feats = pd.read_csv(WORK / "prepared/features.csv")
    d = pd.read_csv(WORK / "scored/scores.csv", keep_default_na=False)
    for k in ["score", "dummy_score"]:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    eligible = visits[visits.group.isin(["PD", "HC"])]
    first = select_first(eligible, d)
    people = first[first.visit_order.eq(1)]
    assert people.speaker.is_unique
    coverage = []
    reasons = []
    for g, x in people.groupby("group"):
        n = int(x.score.notna().sum())
        coverage.append(
            dict(
                group=g,
                eligible=len(x),
                scored=n,
                no_score=len(x) - n,
                coverage=n / len(x),
            )
        )
        if n == len(x):
            reasons.append(dict(group=g, reason="no abstentions", speakers=0))
        else:
            for reason, k in x.loc[x.score.isna(), "reason"].value_counts().items():
                reasons.append(dict(group=g, reason=reason, speakers=k))
    cov = pd.DataFrame(coverage).set_index("group")
    cov.to_csv(OUT / "coverage.csv")
    pd.DataFrame(reasons).to_csv(OUT / "no_score_reasons.csv", index=False)
    inv = []
    for g, v in visits.groupby("group"):
        x = feats[feats.group.eq(g)]
        inv.append(
            dict(
                group=g,
                all_tasks_wavs=reg["all_wavs_by_cohort"][g],
                visit_folders=len(v),
                linked_speakers=v.speaker.nunique(),
                sustained_a=len(x),
                speakers_with_a=x.speaker.nunique(),
                VA1=int(x["take"].eq(1).sum()),
                VA2=int(x["take"].eq(2).sum()),
            )
        )
    inventory = pd.DataFrame(inv).set_index("group")
    inventory.to_csv(OUT / "inventory.csv")
    fmt = feats.groupby(
        ["group", "take", "condition", "rate", "channels", "subtype"], dropna=False
    ).duration.agg(["size", "count", "min", "median", "max"])
    fmt.rename(
        columns={
            "size": "takes",
            "count": "decoded_durations",
            "min": "min_s",
            "median": "median_s",
            "max": "max_s",
        }
    ).to_csv(OUT / "recording_conditions.csv")
    models = pd.DataFrame(
        [metrics(people, k, True) for k in ["score", "dummy_score"]]
    ).set_index("model")
    models.to_csv(OUT / "performance.csv")
    folder = pd.DataFrame(
        [metrics(first, k, False) for k in ["score", "dummy_score"]]
    ).set_index("model")
    folder.to_csv(OUT / "visit_sensitivity.csv")
    repeats = pd.DataFrame(
        consensus(d, "all_distinct_takes")
        + consensus(d[d.visit_order.eq(1)], "first_visit_only")
    )
    repeats.to_csv(OUT / "repeatability.csv", index=False)
    for_plot = models.loc["frozen_acoustic"]
    fig, ax = plt.subplots(figsize=(5.1, 4.1), layout="constrained")
    matrix = np.array([[for_plot.tn, for_plot.fp], [for_plot.fn, for_plot.tp]], int)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(
            j,
            i,
            str(value),
            ha="center",
            va="center",
            fontsize=21,
            color="white" if value > matrix.max() / 2 else "#17212d",
        )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Older control", "Parkinson’s"],
        yticklabels=["Older control", "Parkinson’s"],
        xlabel="Predicted class",
        ylabel="Source diagnosis",
        title="Italian cohort · first sustained /a/ per person",
    )
    fig.text(
        0.53,
        0.005,
        f"No score: {cov.at['HC', 'no_score']} older controls, {cov.at['PD', 'no_score']} Parkinson’s speakers",
        ha="center",
        fontsize=9,
    )
    ax.set_xlabel("Predicted class", labelpad=10)
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.94))
    fig.savefig(OUT / "confusion.png", dpi=160)
    plt.close(fig)
    write_report(reg, models, folder, inventory, cov, repeats, feats, reasons)
    save(
        OUT / "verification.json",
        dict(
            **receipt,
            registration_verified=True,
            features_and_model_frozen=True,
            seed=42,
            primary_speaker_keys_unique=True,
            primary_speakers=len(people),
            external_data_source="public mirror",
            published_files={
                p.name: file_hash(p)
                for p in sorted(OUT.iterdir())
                if p.suffix in {".md", ".png", ".csv"}
            },
            baseline_scored_same_cohort=True,
        ),
    )


def verify(reg, receipt):
    meta = json.loads((OUT / "verification.json").read_text())
    assert all(meta[k] == v for k, v in receipt.items())
    for name, sha in meta["published_files"].items():
        assert file_hash(OUT / name) == sha, name
    cov = pd.read_csv(OUT / "coverage.csv")
    assert (cov.scored + cov.no_score == cov.eligible).all()
    for r in pd.read_csv(OUT / "performance.csv").itertuples():
        assert r.tn + r.fp + r.fn + r.tp == cov.scored.sum() == r.scored
    assert (
        sum(reg["all_wavs_by_cohort"].values())
        == pd.read_csv(OUT / "inventory.csv").all_tasks_wavs.sum()
    )
    print("Verified the frozen registration, cached decisions and aggregate outputs.")


def write_report(reg, models, folder, inventory, cov, repeats, features, reasons):
    a = models.loc["frozen_acoustic"]
    prior = models.loc["training_prior"]
    v = folder.loc["frozen_acoustic"]
    errors = reg["duplicate_audit"]
    hist = reg["compared_corpora"]
    paired = repeats.query("scope=='first_visit_only'").set_index("group")
    all_rep = repeats.query("scope=='all_distinct_takes'").set_index("group")
    row = lambda x: (
        f"| {int(x.tn)} | {int(x.fp)} | {int(x.fn)} | {int(x.tp)} | {x.sensitivity:.1%} | {x.specificity:.1%} | {x.balanced_accuracy:.1%} ({x.balanced_accuracy_lo:.1%}–{x.balanced_accuracy_hi:.1%}) | {x.auc:.3f} |"
    )
    origin = (
        "https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/tree/"
        + reg["mirror_revision"]
    )
    cov_lines = "\n".join(
        f"| {g} | {r.eligible} | {r.scored} | {r.no_score} | {r.coverage:.1%} |"
        for g, r in cov.iterrows()
    )
    inv_lines = "\n".join(
        f"| {g} | {r.all_tasks_wavs} | {r.visit_folders} | {r.linked_speakers} | {r.VA1} | {r.VA2} |"
        for g, r in inventory.iterrows()
    )
    s = features.groupby("group").duration
    reason_text = ", ".join(
        f"{r['group']} {r['reason']} ({r['speakers']})" for r in reasons
    )
    text = f"""# One Italian /a/ per speaker • Frozen NeuroVox external validation

The acoustic classifier scored **{int(a.scored)} of {int(a.eligible)} eligible linked speakers**. It identified **{int(a.tp)} of {int(a.tp + a.fn)} scored Parkinson’s speakers** and **{int(a.tn)} of {int(a.tn + a.fp)} scored older controls**. Balanced accuracy was **{a.balanced_accuracy:.1%}** (speaker-bootstrap 95% interval **{a.balanced_accuracy_lo:.1%}–{a.balanced_accuracy_hi:.1%}**). The frozen training-prior baseline achieved **{prior.balanced_accuracy:.1%}** on the same speakers.

## Source and participant accounting

The source is Giovanni Dimauro and Francesco Girardi’s *Italian Parkinson's Voice and Speech*, DOI 10.21227/aw6b-tg17, distributed under CC BY 4.0. IEEE DataPort requested sign-in for the archive. This experiment uses the complete ZIP from an attributed public mirror. The {reg["bytes"]:,}-byte download matched its pinned SHA-256, `{reg["source_sha256"]}`, and the archive name and rounded size on DataPort. The publisher did not expose a checksum for independent byte verification. The bundled task dictionaries identify VA1 and VA2 as the two sustained /a/ trials. [IEEE dataset](https://doi.org/10.21227/aw6b-tg17) · [Pinned mirror]({origin}) · [Collection protocol](https://doi.org/10.1109/ACCESS.2017.2762475)

| Released cohort | All-task WAVs | Visit folders | Linked speakers | First /a/ files | Second /a/ files |
|---|---:|---:|---:|---:|---:|
{inv_lines}

HC denotes the source’s older healthy controls, YHC its young controls. The primary comparison uses HC and PD. The {inventory.at["PD", "visit_folders"]} PD folders yielded {inventory.at["PD", "linked_speakers"]} PD speaker keys under the prespecified linkage. Among repeated PD identities, {reg["exact_code_links"]} matched the same source person code ignoring case and {reg["reordered_code_links"]} additionally required matching the same code letters in a different order. In each linked pair the person-folder label and two-digit year/sex code also matched and the visits were on different dates. An independent patient crosswalk was unavailable. The visit-folder sensitivity below makes the impact of this assumption visible. [Inventory](inventory.csv)

The source protocol specifies a first maximal sustained phonation and a second approximately five-second phonation. Actual /a/ file durations were {s.min()["HC"]:.2f}–{s.max()["HC"]:.2f} s for older controls and {s.min()["PD"]:.2f}–{s.max()["PD"]:.2f} s for PD. The file headers and take-specific durations are tabulated by class, task condition, sample rate and channels. The PD acquisition study reports treatment at the cohort level; the audio inventory cannot establish on/off medication timing or microphone identity per take. Acquisition differences can affect performance. [Recording conditions and durations](recording_conditions.csv)

We checked exact file bytes, decoded audio, and canonical analysis windows. Across candidate /a/ files there were {errors["file_hash_duplicate_copies"]} duplicate byte copies, {errors["signal_hash_duplicate_copies"]} duplicate decoded copies and {errors["window_hash_duplicate_copies"]} duplicate window copies. {errors["conflicting_speakers"]} speakers had cross-speaker audio conflicts. {errors["previous_overlap_speakers"]} speakers matched previously used audio. The reference inventory included {hist["PC_GITA_real"]} real PC-GITA takes, {hist["Figshare_real"]} real Figshare takes and original hashes for {hist["generated"]} generated files. Exact-match checks cannot establish a person's identity across unrelated datasets or rule out all edited copies.

## Frozen evaluation

One VA1 was selected from the earliest visit before scoring. Each eligible speaker remained in the coverage denominator. The signal was converted to the original 24 kHz rate without gain normalization. A 0.48-second window was centered on the earliest longest original voiced run, with edges clamped to the recording. The frozen tracker then selected the voiced interval inside that window. At least two of the four registered acoustic inputs were required. The frozen median imputer, scaler, logistic coefficients and strict zero log-odds threshold came from commit `f712b2b`. Only the previously fitted training prior was used for the comparator. [Registered protocol](../../docs/italian_validation_protocol.md) · [Pre-scoring hashes and parameters](registration.json)

| Group | Eligible | Scored | No score | Coverage |
|---|---:|---:|---:|---:|
{cov_lines}

Abstention audit: {reason_text}. [Reasons](no_score_reasons.csv)

| Model | TN | FP | FN | TP | Sensitivity | Specificity | Balanced accuracy (95% CI) | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Frozen acoustic {row(a)}
| Training prior {row(prior)}

Confidence intervals resample scored speakers within each diagnosis (2,000 draws, seed 42). AUC uses the continuous score, so it can differ from performance at the frozen operating threshold. {int(a.fn)} PD speakers were missed and {int(a.fp)} older controls screened positive. [Performance and intervals](performance.csv)

![Confusion matrix for the first Italian /a/](confusion.png)

## Repeated takes and linkage sensitivity

Across all distinct scored takes, decisions changed for **{int(all_rep.changed.sum())}/{int(all_rep.with_two_or_more.sum())}** speakers with repeat data. This comprised {int(all_rep.at["PD", "changed"])}/{int(all_rep.at["PD", "with_two_or_more"])} PD speakers and {int(all_rep.at["HC", "changed"])}/{int(all_rep.at["HC", "with_two_or_more"])} older controls. Comparing only VA1 and VA2 from each speaker’s first visit gave {int(paired.changed.sum())}/{int(paired.with_two_or_more.sum())} changes. Stability is conditional on having repeated, scorable recordings. [Repeatability](repeatability.csv)

Counting each nominal visit folder separately gave {int(v.scored)}/{int(v.eligible)} scored visits and {v.balanced_accuracy:.1%} balanced accuracy. These repeated visits reused the saved decisions and are descriptive. No independent-speaker confidence interval is assigned to that view. [Visit-folder sensitivity](visit_sensitivity.csv)

This is a corpus-transfer test of a classifier trained on short Colombian Spanish vowel recordings. The sample is small, speaker linkage is inferred, and these Italian study recordings were collected under controlled conditions. The results cannot establish microphone performance in a prospective screening population. Live screening remains disabled.

[Verification receipt](verification.json) · [Commands and private file map](../../docs/italian_validation_run.md)
"""
    (OUT / "report.md").write_text(text)

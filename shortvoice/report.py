"""Generate shareable tables, figures, interpretation and model card from the run."""

import json
import os

os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shortvoice.acoustics import CORE
from shortvoice.audit import chart
from shortvoice.common import PRIVATE, PUBLIC, REV, setup


def read(name):
    return pd.read_csv(PUBLIC / (name + ".csv"))


def obj(name):
    return json.loads((PUBLIC / (name + ".json")).read_text())


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(map(str, r)) + " |"
            for r in [headers, ["---"] * len(headers), *rows]
        ]
    )


def ci(r, key):
    return f"{r[key]:.3f} ({r[key + '_lo']:.3f}–{r[key + '_hi']:.3f})"


def figures(own, con):
    _, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for ax, (_, r) in zip(
        axes, own.query("level=='speaker' and model!='dummy'").iterrows()
    ):
        mx = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(mx, cmap="Blues", vmin=0, vmax=max(r.PD_eligible, r.HC_eligible))
        for i, j in np.ndindex(2, 2):
            ax.text(
                j,
                i,
                str(mx[i, j]),
                ha="center",
                va="center",
                fontsize=18,
                color="white" if mx[i, j] > 8 else "black",
            )
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Control", "PD"],
            yticklabels=["Control", "PD"],
            xlabel="Predicted group",
            ylabel="Actual group",
            title=f"{r.model} · unscored HC {r.HC_unscored}, PD {r.PD_unscored}",
        )
    chart("confusion")
    _, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, level in zip(axes, ["speaker", "take"]):
        sub = own.query("model!='dummy' and level==@level")
        for i, (_, r) in enumerate(sub.iterrows()):
            for j, g in enumerate(["HC", "PD"]):
                x = j * 3 + i
                n = r[g + "_eligible"]
                k = r[g + "_scored"]
                ax.bar(
                    x,
                    k / n,
                    width=0.8,
                    color=["#236f92", "#d2843c"][i],
                    label=r.model if j == 0 else None,
                )
                ax.text(x, k / n + 0.02, f"{k}/{n}", ha="center", fontsize=8)
        ax.set(
            xticks=[0.5, 3.5],
            xticklabels=["Control", "PD"],
            ylim=(0, 1.18),
            ylabel="Fraction scored",
            title="Coverage per " + level,
        )
        ax.legend(ncols=2, loc="lower center")
    chart("coverage")
    _fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    ax.barh(
        con.feature,
        con.log_odds_contribution,
        color=np.where(con.log_odds_contribution > 0, "#bb652b", "#236f92"),
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set(
        title="Acoustic contributions for the median-score example",
        xlabel="Signed log-odds contribution     ← Control     |     PD →",
    )
    chart("contributions")


def run():
    setup()
    inv = obj("inventory")
    fmt = read("inventory_formats")
    split = read("split")
    perf = read("performance")
    own = perf.query("cohort=='own'").drop_duplicates(["model", "level"])
    paired = read("paired")
    rr = read("repeatability")
    rr = rr.query("group=='combined'").set_index("feature").loc[CORE]
    qual = read("signal_quality").set_index("group")
    dur = read("durations").set_index("group").loc["all"]
    valid = read("availability").query("scope=='all_clips'")
    freeze = json.loads((PRIVATE / "freeze.json").read_text())
    en = obj("encoder")
    con = read("contributions")
    exp = obj("explanation")
    dis = read("disagreement")
    rec = read("recovery")
    windows = read("matched_windows")
    ex = read("extremes")
    rho = read("correlations").set_index("feature").at["HNR", "NHR"]
    figures(own, con)
    a = own.query("model=='A' and level=='speaker'").iloc[0]
    b = own.query("model=='B' and level=='speaker'").iloc[0]
    pair = paired.query("level=='speaker' and metric=='balanced_accuracy'").iloc[0]
    trained = freeze["models"]["A"]
    retained = ", ".join(trained["inputs"])
    hc, pd_ = fmt.query("source_type=='generated'").distinct_audio.tolist()
    n = int(dur.clips)
    persons = int(split.speakers.sum())
    s_test = int(split.query("partition=='test'").speakers.sum())
    takes = int(split.query("partition=='test'").takes.sum())
    short = (
        read("natural_short_intervals").query("partition=='test'").set_index("group")
    )
    pilot = pd.read_csv(PRIVATE / "pilot.csv")
    cmin = con.loc[con.log_odds_contribution.idxmin()]
    cmax = con.loc[con.log_odds_contribution.idxmax()]
    speaker_table = table(
        [
            "View",
            "Model",
            "Scored / eligible",
            "TN / FP / FN / TP",
            "Sensitivity (95% CI)",
            "Specificity (95% CI)",
            "Balanced accuracy (95% CI)",
            "AUC (95% CI)",
        ],
        [
            [
                r.level,
                {
                    "A": "Praat + logistic",
                    "B": "WavLM + logistic",
                    "dummy": "Training prior",
                }[r.model],
                f"{r.HC_scored + r.PD_scored}/{r.HC_eligible + r.PD_eligible}",
                f"{r.tn} / {r.fp} / {r.fn} / {r.tp}",
                *[
                    ci(r, key)
                    for key in [
                        "sensitivity",
                        "specificity",
                        "balanced_accuracy",
                        "auc",
                    ]
                ],
            ]
            for _, r in own.sort_values(["level", "model"]).iterrows()
        ],
    )
    body = [
        f"""# NeuroVox 2.0 • Short sustained /a/ experiment

All {n} original recordings yielded pitch, local jitter, local shimmer, HNR and NHR. On {s_test} previously unseen corpus speakers, the acoustic model reached {a.balanced_accuracy:.1%} balanced accuracy and frozen WavLM reached {b.balanced_accuracy:.1%}. The acoustic result has a wide speaker-bootstrap interval ({a.balanced_accuracy_lo:.1%}–{a.balanced_accuracy_hi:.1%}). Most clips contained {dur.voiced_median:.2f} s of continuous voicing. The result specifically for naturally occurring 0.20–0.30 s intervals remains uncertain.

## Audio and independence

The original snapshot and the three nested ZIPs matched the published project checksums. We read loose WAVs and ZIP members, excluded AppleDouble sidecars, checked raw SHA-256 and hashed channel-preserving decoded samples together with sample rate and channel count. Of {inv["occurrences"]:,} file occurrences, {inv["exact_duplicate_occurrences"]:,} were exact copies. There were {inv["header_only_duplicates"]} additional same-signal/different-header copies and {inv["unresolved"]} unresolved distinct waveforms. The archive in the synthetic folder has the same SHA-256 as the real PD archive.

The real archives contain {persons} cohort-prefixed speaker IDs. Each label is supported by its source archive and the filename cohort token. Each speaker token has separately numbered takes of vowel /a/, consistent with the original corpus protocol. The extract has no independent identity crosswalk or clinical chart linkage. No other vowels or tasks occurred among the real files. The tagged generated assets contain {hc:,} control-like and {pd_:,} PD-like clips, although the Zenodo text describes 1,000 per group. Their filenames reference source takes and synthesis iterations. Only real recordings entered either model. [Release](https://zenodo.org/records/17753641) · [Generated assets](https://github.com/ardominguezm/parkinson-tda-rmt-spectral/releases/tag/v1.0.0-synthetic-data) · [Original PC-GITA protocol](https://aclanthology.org/L14-1549/)

{table(["Partition", "Class", "Speakers", "Distinct takes"], split.itertuples(index=False, name=None))}

The prior Figshare test evaluated a different corpus. It assessed the live duration gate on these PC-GITA archives but did not fit or test a short-clip PC-GITA head. No existing PC-GITA speaker split was found. The private manifest uses the complete cohort-prefixed token to disambiguate overlapping numbers. The fixed split preceded the pilot. [Inventory and hashes](inventory.json) · [Audio formats](inventory_formats.csv) · [Registered protocol](../../docs/short_voice_protocol.md)

## What the signal supported

The natural 0.20–0.30 s test subset had {int(short.at["PD", "takes"])} takes from {int(short.at["PD", "speakers"])} PD speaker(s) and {int(short.at["HC", "takes"])} from controls. Balanced accuracy for that duration band is therefore undefined. [Counts by split and class](natural_short_intervals.csv)

All originals were mono signed 16-bit PCM at 24 kHz, with {fmt.iloc[0].samples:,} samples each. File duration was {dur.file_min:.2f} s. Detected continuous voicing ranged from {dur.voiced_min:.2f} to {dur.voiced_max:.2f} s (median {dur.voiced_median:.2f} s); {int(dur.voiced_at_max)}/{n} reached the maximum. Only {int(dur.from_020_to_030)} original takes fell between 0.20 and 0.30 s inclusive, and {int(dur.below_020)} fell below 0.20 s. The frame detector needs signal on both sides of its pitch estimate, so the file can contain periodic sound beyond the selected frame boundaries.

![File duration versus longest voiced duration](durations.png)

The live app calls `phase9.acoustics.prepare` after decoding. It tests both file duration and the longest Praat-voiced run against MIN_VOICED before the vowel check. The offline path uses the release task annotation, bypasses the live quality gates, and calls the original `measure` with explicit sample boundaries. The group measurement routine can raise before returning partial results; independent recovery preserves finite features when that happens. The private feature table records the actual input duration per measurement and diagnostic frame, pulse and pair counts. The reported duration is the supplied interval; individual Praat algorithms use different internal frames and eligible periods. [Measurement schema and settings](schema.md)

{table(["Measure", "Control takes defined", "PD takes defined", "Repeat speakers (development)", "Median absolute take difference", "Difference / clip IQR"], [[name, *[f"{r.valid_clips}/{r.clips}" for r in valid.query("feature==@name").itertuples()], int(rp.repeat_speakers), f"{rp.median_abs_diff:.4g} {rp.unit}", f"{rp.delta_over_iqr:.2f}"] for name, rp in rr.iterrows()])}

Pitch had the smallest typical take difference relative to its population spread. Jitter and shimmer were more variable; for percentage-valued features, differences are percentage points. HNR and NHR moved strongly in opposite directions (development Spearman ρ = {rho:.3f}). NHR uses a framewise inverse ratio and remains measurable. The training-only stability and redundancy rule retained {retained}. WavLM received exactly the same voiced intervals on all matched takes.

![Availability by development group and voiced duration](availability.png)

Each populated cell shows defined takes over eligible takes. The small denominators in the shortest bins limit conclusions about very brief voice. Availability by admissible period-pair count and the number of speakers contributing at least one valid value are in [availability.csv](availability.csv).

![Differences across repeated takes](repeatability.png)

Each speaker contributed one median absolute pair difference across their takes. The differences measure same-corpus repeat variability; longer recordings from other visits or devices could behave differently. [All measures and quartiles](repeatability.csv)

The training pilot covered {len(pilot)} original takes. All five core features were defined on {int(pilot[CORE].notna().all(axis=1).sum())}. The first pilot take in each group gives the following measured values.

{table(["Class", "Voiced s", "Pitch (Hz)", "Jitter (%)", "Shimmer (%)", "HNR (dB)", "NHR (ratio)"], [[r["group"], f"{r.voiced_s:.2f}", *[f"{r[k]:.4g}" for k in CORE]] for _, r in pilot.groupby("group").head(1).iterrows()])}

The marked pulses were inspected against the selected waveform and voiced frames. Every real clip supplied the core measures, so there is no unsuccessful real extraction to illustrate. The unsuccessful control in the figure is constructed silence. The shortest real example shown would trigger a live retake.

![Original samples, selected intervals, pulse marks and silence control](waveforms.png)

Development controls had median level {qual.loc["HC", "median_dbfs"]:.1f} dBFS, versus {qual.loc["PD", "median_dbfs"]:.1f} dBFS for PD. The live low-level criterion flagged {int(qual.loc["HC", "below_minus50"])} control and {int(qual.loc["PD", "below_minus50"])} PD development takes. There were {int(qual.near_clipping.sum())} clipped development recordings by the app rule. Development controls had {int(qual.loc["HC", "min_pairs"])}–{int(qual.loc["HC", "max_pairs"])} admissible successive period pairs per take and PD had {int(qual.loc["PD", "min_pairs"])}–{int(qual.loc["PD", "max_pairs"])}. Every core measurement was available even in the sparsest observed bands. The upper 1% of jitter ranged from {ex.query("feature=='Jitter' and tail=='top_1pct'").iloc[0].minimum:.2f}% to {ex.query("feature=='Jitter' and tail=='top_1pct'").iloc[0].maximum:.2f}%; {int(ex.query("feature=='Jitter' and tail=='top_1pct'").iloc[0].octave_like_jumps)} of those takes showed an octave-like frame jump somewhere in the file. This flags tracking for review, without establishing why a measurement is extreme. Level, duration, pulse counts, labels and identifiers were excluded as explicit predictors. An encoder can still respond to recording level or channel differences. [Extremes](extremes.csv) · [Quality diagnostics](signal_quality.csv)

## Centered crop sensitivity on development takes

{table(["Crop (s)", "Qualifying HC / PD", "Common HC / PD", "Median absolute change from full run, shimmer (HC / PD, pp)", "HNR (HC / PD, dB)"], [[f"{length:.2f}", " / ".join(str(int(n)) for n in x.query("feature=='Pitch'").qualifying), " / ".join(str(int(n)) for n in x.query("feature=='Pitch'").matched), *[" / ".join(f"{u:.2f}" for u in x.loc[x.feature == feat, "median_abs_diff_vs_full"]) for feat in ["Shimmer", "HNR"]]] for length, x in windows.groupby("crop_s")])}

Every crop comparison uses the same takes that qualified at the longest crop. Shorter excerpts can shift the estimate even within the same utterance. This analysis evaluates measurement sensitivity to cropping. A classifier restricted to 0.20–0.30 s on a sufficiently large independent speaker cohort remains unevaluated. [All crop results](matched_windows.csv)

## Training and final evaluation

Both L2 logistic heads fit {trained["fit_clips"]} real takes from {trained["fit_speakers"]} training speakers with equal total speaker weights. The acoustic fit used {len(trained["inputs"])} measurements. B used {en["dimensions"]} final-layer coordinates from frozen WavLM Base, averaged over {en["frame_range"][0]}–{en["frame_range"][1]} valid frames per take. Its {en["parameter_count"]:,} encoder parameters stayed frozen. The saved checkpoint requests 16 kHz with amplitude normalization disabled. A true-length forward pass removed transport padding before group normalization; the batch check gave a maximum difference of {en["batch_alone_max_abs_difference"]:.1g}. These embedding coordinates have no clinical feature names. [Pinned checkpoint](https://huggingface.co/microsoft/wavlm-base/tree/{REV})

The validation partition contained {int(split.query("partition=='validation'").speakers.sum())} speakers. Both fits retained the prespecified zero log-odds threshold. The five training-speaker folds and validation metrics are recorded in the [training log](training_log.csv). The saved freeze precedes final scoring. Speaker scores average log-odds across usable takes.

{speaker_table}

Both models scored all {s_test} eligible speakers and all {takes} eligible takes on identical intervals. Unscored speakers were HC {a.HC_unscored}, PD {a.PD_unscored} for A and HC {b.HC_unscored}, PD {b.PD_unscored} for B. WavLM recovered {int(rec.B_recovered.sum())} additional recordings. For each class, recovered-correct, recovered-incorrect and remaining unavailable were all zero. The training prior predicted control on ties. The intervals resample independent speakers, retaining each person's takes. Raw take confusion counts and speaker-weighted take metrics are both provided. [All cohorts and denominators](performance.csv) · [Recovery counts](recovery.csv)

![Class confusion and abstentions](confusion.png)

The acoustic model missed {a.fn} PD speakers and called {a.fp} controls positive. WavLM missed {b.fn} PD speakers and called {b.fp} controls positive. The paired WavLM-minus-acoustic difference in speaker balanced accuracy was {100 * pair.B_minus_A:.1f} percentage points (95% interval {100 * pair.lo:.1f} to {100 * pair.hi:.1f}). The interval permits an advantage in either direction. [Paired speaker and take comparisons](paired.csv)

![Model coverage by class and prediction level](coverage.png)

Every test speaker had sufficient evidence for both models under these offline rules. Replacing the 0.70 s gate recovered measurements equally across groups. Predictions across takes disagreed for {int(dis.query("model=='A'").conflicting.sum())}/{int(dis.query("model=='A'").multiple_usable.sum())} acoustic-model speakers and {int(dis.query("model=='B'").conflicting.sum())}/{int(dis.query("model=='B'").multiple_usable.sum())} WavLM speakers. This matters when someone submits a single “ah.” [Disagreements by class](disagreement.csv)

![Signed acoustic feature contributions](contributions.png)

For the scored take nearest the median acoustic score, {cmin.feature} moved the score toward control ({cmin.log_odds_contribution:+.4f} log-odds) and {cmax.feature} moved it toward PD ({cmax.log_odds_contribution:+.4f}). Adding the intercept {exp["intercept"]:+.4f} to all contributions reproduced the decision score {exp["log_odds"]:+.4f} to an absolute error of {exp["error"]:.2g}. These are fitted model contributions for this example. [Contribution table](contributions.csv)

## Implications

Short annotated vowels contain measurable acoustic information. The acoustic model showed modest within-corpus discrimination; WavLM brought no coverage gain here. The small number of short natural intervals, repeated-take disagreements, corpus-specific recording conditions, and limited test cohort constrain claims about screening. Prospective testing would need independent speakers recorded through the intended microphones, enough natural very short intervals in each class, and prespecified coverage, sensitivity and specificity. A probability would additionally require calibration and independent evaluation at single-recording level. Live screening remains unavailable.

[Model card](model_card.md) · [Verification](verification.json) · [Commands and private output map](../../docs/short_voice_run.md)
"""
    ]
    (PUBLIC / "report.md").write_text("\n".join(body))
    (
        PUBLIC / "model_card.md"
    ).write_text(f"""# Offline PC-GITA short-vowel research models

**Intended use.** Compare sustained-vowel representations in the shortened release. The positive class is a speaker labelled PD in the source corpus. No clinical diagnosis or live microphone decision is supported.

**Fits.** {trained["fit_speakers"]} training speakers, {trained["fit_clips"]} real takes. Model A uses {retained}; Model B uses {en["dimensions"]} frozen WavLM coordinates. Both heads use median imputation, standardization and L2 logistic regression. A requires at least two and at least half its selected inputs; B requires a finite pooled vector. Scores are uncalibrated log-odds. Thresholds are {freeze["models"]["A"]["threshold"]:g} and {freeze["models"]["B"]["threshold"]:g}. Speaker scores average usable take logits.

**Evaluation.** {s_test} test speakers, {takes} takes, {dur.file_min:.2f} s files. Speaker coverage A {a.HC_scored + a.PD_scored}/{s_test}, B {b.HC_scored + b.PD_scored}/{s_test}. Balanced accuracy A {ci(a, "balanced_accuracy")}, B {ci(b, "balanced_accuracy")}. Generative source derivatives were excluded. PD-labelled voices and control voices came from the same research corpus. The small test set, acquisition differences, unstable take decisions and absent external microphone calibration limit transfer. [Full metrics and limitations](report.md)
""")


if __name__ == "__main__":
    run()

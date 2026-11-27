"""Render the Phase 7 report from the same frames written to CSV."""
import os
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from phase2.dataset import ID

OUT = "reports/phase_07/"
FIG = "reports/figures/phase_07/"


def render(out, daily, patient, summary, log):
    figures = []
    full = summary.query("subset == 'all'").set_index("task")
    outer = log.query("stage == 'outer'")
    for task, label in (("T1","Current motor UPDRS"),("T2","Motor UPDRS change at about 28 days")):
        frame = patient[(patient.task==task) & (patient.subset=="all")].sort_values(ID)
        fig, axes = plt.subplots(2,1,figsize=(10,6.4), sharex=True, layout="constrained")
        x = range(len(frame))
        axes[0].scatter(x,frame.width,color="#24567c")
        axes[0].axhline(full.loc[task,"all_training_reference_width"],label="All-training reference",color="#444",ls="--")
        axes[0].legend(loc="best")
        axes[0].set_ylabel("Full width (UPDRS points)")
        axes[1].scatter(x,frame.coverage,color="#126b61")
        axes[1].axhline(.9,color="#444",ls="--",label="Nominal 90% target")
        axes[1].legend(loc="lower left")
        axes[1].set(ylim=(-.04,1.06), xlabel="Excluded training patient (ID)", ylabel="Eligible days covered",
                    xticks=list(x), xticklabels=frame[ID].astype(str))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        for ax in axes:
            ax.grid(axis="y",alpha=.25)
        fig.suptitle(f"{task} · {label}\nPatient-excluded range estimates and empirical coverage")
        fname=f"{task}_ranges.png"
        out.fig(FIG+fname,fig)
        plt.close(fig)
        figures.append(f"![{task} evaluated range widths and coverage by patient](../figures/phase_07/{fname})")
    lines=[]
    for row in summary.itertuples():
        lines.append(f"| {row.task} | {row.subset} | {row.patients} | {row.days} | {row.all_training_reference_width:.3f} | "
                     f"{row.evaluated_width_median:.3f} [{row.evaluated_width_min:.3f}, {row.evaluated_width_max:.3f}] | "
                     f"{row.patient_macro_coverage:.1%} | {row.min_patient_coverage:.1%}–{row.max_patient_coverage:.1%} |")
    t1,t2 = full.loc["T1"],full.loc["T2"]
    t2fits = outer[outer.task.eq("T2")]
    text = f"""# Phase 7 · Descriptive ranges in motor UPDRS points

For an eligible day of a new patient, the training errors give a reference range of prediction ±{t1.all_training_reference_radius:.3f} points for current severity (T1) and prediction ±{t2.all_training_reference_radius:.3f} points for approximately 28-day change (T2). Each training patient contributes the same total weight. Independent performance of the full-training predictor remains pending.

| Task | Eligible origins | Patients | Days | Reference width | Evaluated width, median [min, max] | Patient-average coverage | Patient coverage range |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

“All” includes every task-eligible day. “Exact28” restricts scoring to origins with a follow-up exactly 28 days later. The reference and evaluation ranges for this subset come from the original all-eligible calibration. Widths are full widths in motor UPDRS points. Coverage averages the fraction of days inside the evaluated range for each patient. [Task summaries](summary.csv) · [Patient counts, coverage and widths](patients.csv)

## How coverage was evaluated

We refitted the frozen preprocessing and ElasticNet separately for each task, once per excluded patient. Each point prediction used the other {int(outer.fit_patients.iloc[0])} patients. For the radius around that prediction, we built a separate calibration pool. Each patient in the pool contributed errors from a fit that excluded both them and the evaluation patient. Each patient's total error weight was equal regardless of their number of recording days. The radius was the weighted empirical 90th percentile of absolute errors. The endpoints include equality. The all-training reference radius uses the ordinary outer errors and has a separate role from the evaluated fold radii. [Daily predictions, errors and evaluated intervals](daily_errors.csv) · [Nested calibration errors](calibration_errors.csv) · [Fit log](fits.csv)

{figures[0]}

For T1 the central 90% of observed scores, weighted by patient, ran from {t1.observed_p05:.2f} to {t1.observed_p95:.2f} points. The reference interval spans {t1.all_training_reference_width:.2f} points. Each upper dot shows the width learned without the patient on the horizontal axis. Each lower dot shows that patient's observed coverage.

{figures[1]}

For T2 the central 90% of observed changes ran from {t2.observed_p05:+.2f} to {t2.observed_p95:+.2f} points. {int(t2fits.nonzero.eq(0).sum())} of {len(t2fits)} outer fits had zero nonzero coefficients and {int(t2fits.constant_on_evaluated_days.sum())} produced a single prediction across their excluded patient's eligible days. On a patient-weighted basis, {t2.macro_fraction_including_zero:.1%} of evaluated ranges included zero. An interval that spans zero leaves the direction of the change unresolved. [Frozen configuration and protocol](../../docs/phase7_protocol.md)

## Limits and verification

These figures estimate marginal coverage of a single observed eligible day in a similar patient population. They give no guaranteed 90% coverage for a new patient, for an individual's entire trajectory or for every subgroup. Only {int(t1.patients)} independent training patients contributed. Fit folds overlap, calibration models use one fewer patient than each outer model, and the frozen configuration was chosen previously using this training cohort. The refit and calibration results are conditional on that choice. Interpolated motor scores, irregular follow-up and overlapping forecast windows further limit clinical interpretation. Clinical usefulness would require independent evaluation and a justified tolerance for error in points.

Reproduce with `env -u PHASE8_UNLOCK .venv/bin/python run_phase7.py` in the pinned Phase 5 environment. CSVs have one provenance line before the header. The receipt records the training-only and integrity checks, and publication requires two byte-identical builds. [Verification](verification.json) · [Artifact checksums](artifacts.json)
"""
    out.md(OUT+"report.md",text)

"""Render figures and the report from the same numeric tables exported to CSV."""
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.dataset import ID, FEATURES

OUT = "reports/phase_06/"
FIG = "reports/figures/phase_06/"


def interval_plot(ax, frame, estimate, lower, upper, color):
    y = np.arange(len(frame))
    ax.hlines(y, frame[lower], frame[upper], color=color, lw=1.5)
    ax.scatter(frame[estimate], y, color=color, s=22, zorder=3)
    ax.set_yticks(y, frame.index)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.spines[["right","top"]].set_visible(False)


def report_and_figures(out, tables):
    icc = tables["icc"].set_index("measure")
    effects = tables["associations"].set_index(["task","feature"])
    patient = tables["patient_correlations"]
    checks = tables["frozen_models"].set_index("task")
    imp = tables["T1_group_importance"].sort_values("mean", ascending=False)
    global_shap = tables["T1_global_shap"]
    local = tables["T1_local_shap"]
    agreement = tables["T1_rank_agreement"].spearman
    log = tables["T1_fit_log"]
    n = patient.patient.nunique()
    clinical = icc.loc[["motor_UPDRS","change_motor_UPDRS"]]
    example_id = sorted(local[ID].unique())[n//2]
    example = local[local[ID].eq(example_id)].sort_values("day").iloc[0]
    example_values = example[global_shap.feature].astype(float)
    example_values = example_values.loc[example_values.abs().nlargest(5).index]
    colors = ["#225b77","#a64e26"]
    fig, ax = plt.subplots(figsize=(8,6.8), layout="constrained")
    interval_plot(ax, icc, "icc","icc_lo","icc_hi",colors[0])
    ax.set(xlabel="Fraction of variance between patients (ICC with 95% interval)", xlim=(-.03,1.03),
           title=f"Exploratory · daily measurements in {n} training patients")
    out.fig(FIG+"01_icc.png",fig)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,6.4), sharey=True,layout="constrained")
    for ax,task,color,title in zip(axes,("T1","T2"),colors,("T1 · detrended daily levels","T2 · trailing slope and future change")):
        interval_plot(ax,effects.loc[task],"mean_r","lo","hi",color)
        ax.axvline(0,color=".35",ls="--",lw=.9)
        ax.set(title=title,xlabel="Mean patient correlation (95% interval)", xlim=(-.55,.55))
    # Shared axes are inverted twice by the helper.
    axes[0].set_ylim(len(FEATURES)-.5,-.5)
    fig.suptitle("Exploratory within-patient associations")
    out.fig(FIG+"02_associations.png",fig)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,5),layout="constrained")
    top = global_shap.head(8).iloc[::-1]
    axes[0].barh(top.feature,top.mean_abs_shap,color=colors[0])
    axes[0].set(title="Largest mean absolute SHAP contributions",xlabel="Motor UPDRS points")
    axes[1].barh(imp.group,imp["mean"],color=colors[1])
    axes[1].hlines(imp.group, imp.p025, imp.p975, color="black", lw=1.3)
    axes[1].set(title="Joint permutation of each input group",xlabel="Increase in training MAE (motor UPDRS points)")
    fig.suptitle("Exploratory · frozen T1 model on its training cohort")
    out.fig(FIG+"03_t1_explanations.png",fig)
    plt.close(fig)

    selected = effects[effects.passes_q10]
    if len(selected):
        discoveries = ", ".join(f"{task} {name}" for task,name in selected.index)
    else:
        discoveries = "none"
    summary = []
    for name in ("Jitter(%)","Shimmer","HNR","NHR"):
        row = [name]
        for task in ("T1","T2"):
            measure = effects.loc[(task,name)]
            row.append(f"{measure.mean_r:+.3f} [{measure.lo:+.3f}, {measure.hi:+.3f}]")
            row.append(f"{measure.q_bh:.3f}")
        summary.append("| "+" | ".join(row)+" |")
    main_table = "\n".join(summary)
    def span(values):
        return str(values.min()) if values.min() == values.max() else f"{values.min()}–{values.max()}"

    counts_text = []
    for task in ("T1","T2"):
        eligible = effects.loc[task,"eligible"]
        pairs = effects.loc[task,"usable_pairs"]
        counts_text.append(f"{task} had {span(eligible)} eligible patients and "
                           f"{span(pairs)} paired days per feature.")
    ranks = global_shap.head(3)
    leaders = ", ".join(f"{r.feature} ({r.mean_abs_shap:.2f} points)" for r in ranks.itertuples())
    ex_text = ", ".join(f"{feature} {value:+.2f}" for feature,value in example_values.items())
    t2 = checks.loc["T2"]
    t1res = patient.query("task == 'T1' and feature == 'Jitter(%)' and reason == 'eligible'")
    within = icc.loc[FEATURES,"within_fraction"]
    shimmer = effects.loc[("T1","Shimmer")]
    exclusions = patient.query("task == 'T2' and feature == 'Shimmer' and reason != 'eligible'")
    excluded_text = ", ".join(f"ID {r.patient} ({r.pairs} pairs)" for r in exclusions.itertuples())
    report = f"""# Phase 6 · Do voice changes track motor-score changes within patients?

All findings are exploratory and use the {n} training patients. Across the {len(effects)} planned comparisons, {len(selected)} met the circular-shift and Benjamini–Hochberg threshold of q ≤ 0.10. {("These were " + discoveries + ". ") if len(selected) else ""}T1 measures co-movement around each patient's linear trend. T2 measures whether earlier acoustic change tracks subsequent change along the released motor-score curve.

## Where variation occurs

![Between-patient variance fractions and cluster intervals](../figures/phase_06/01_icc.png)

The one-way random-intercept ICC estimates the share of daily variation attributable to differences between patients. Horizontal lines give percentile intervals from {out.meta['config']['bootstrap_draws']:,} patient-cluster bootstrap draws. Across the voice measurements, the within-patient fraction ranged from {within.min():.1%} ({within.idxmin()}) to {within.max():.1%} ({within.idxmax()}). The motor score ICC was {clinical.iloc[0].icc:.3f}, versus {clinical.iloc[1].icc:.3f} for future change. A high ICC for levels can coexist with weak tracking of changes within an individual. [Variance components and intervals](icc.csv)

## Do the trajectories move together?

![Patient-average correlations with patient-cluster intervals](../figures/phase_06/02_associations.png)

Each dot averages patient-specific Pearson correlations with equal weight. T1 removes each patient's linear trend in elapsed time from both daily series. T2 uses the saved 28-day trailing slope and the matched future-minus-current score. A positive T2 correlation means more positive acoustic slopes coincided with larger subsequent changes in released UPDRS. {(' ').join(counts_text)} Counts include patients with at least 10 usable pairs and two varying series. Each interval resamples eligible patients. Adjusted p-values use independent circular label shifts within patients and account for all {len(effects)} tests together.

| Daily measure | T1 mean r [95% interval] | T1 BH q | T2 mean r [95% interval] | T2 BH q |
|---|---:|---:|---:|---:|
{main_table}

Jitter showed little day-to-day correspondence with motor severity after accounting for each patient's trend. Shimmer showed a weak inverse association. Its correlation was negative in {int(shimmer.negative)} patients and positive in {int(shimmer.positive)}, and its interval includes zero. Both noise measures, HNR and NHR, averaged close to zero on both tasks. For all four measures the interval for the association between the past voice slope and future score change includes zero.

Of {int(clinical.iloc[1].days)} training days with a matched T2 outcome, {int(effects.loc[("T2","Shimmer"),"usable_pairs"])} contributed to each slope comparison after requiring an available slope and sufficient pairs. The excluded patients were {excluded_text}. The association sample is smaller than the ICC sample because a T2 variance estimate only needs the outcome.

Patient-level directions and usable counts for every jitter and shimmer variant and the other measures are available alongside the results. A near-zero average can include patients with effects of opposite signs. [All planned associations](associations.csv) · [Patient-level correlations and exclusion reasons](patient_correlations.csv)

## What the frozen models use

The frozen T2 ElasticNet returned **{t2.minimum:.16f} points** on all {int(t2.training_days)} input days. Population prediction variance was **{t2.population_variance:g}** and {int(t2.nonzero_coefficients)} coefficients were nonzero. Its intercept accounts for every prediction. [Frozen model checks](frozen_models.csv)

![T1 SHAP and grouped permutation importance](../figures/phase_06/03_t1_explanations.png)

For T1, exact linear interventional SHAP expresses each prediction as the training background mean plus contributions in motor UPDRS points. Contributions include the feature's missing indicator. The largest mean absolute contributions were {leaders}. For the prespecified example, patient {example_id} on day {int(example.day)}, the prediction was {example.prediction:.2f} against a background of {example.base:.2f} points. The largest signed contributions were {ex_text}. [Local contributions](T1_local_shap.csv) · [Global contributions](T1_global_shap.csv) · [Linear SHAP method](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)

The largest increase in training MAE came from jointly shuffling **{imp.iloc[0].group}** ({imp.iloc[0]['mean']:+.3f} points). The black segments cover the middle 95% of the seeded shuffle results. These shuffles can break relationships across groups and mix patients. They describe how the fitted model used its training inputs. Across {len(log)} refits of the fixed configuration, feature-rank agreement had median Spearman {agreement.median():.3f} (range {agreement.min():.3f} to {agreement.max():.3f}, {agreement.count()} finite fold pairs). Shared fit patients across folds can raise apparent stability. Phase 5's voice procedure missed the registered baseline threshold. Attributions therefore describe model behavior with unestablished incremental predictive value. [Grouped permutation results](T1_group_importance.csv) · [Fold ranks](T1_fold_ranks.csv) · [Fold comparisons](T1_rank_agreement.csv) · [Refit log](T1_fit_log.csv)

## Interpretation and reproducibility

Home recordings occur on irregular days. An index shift preserves neighboring observations except at the wrap and can shift two patients' labels by very different amounts of calendar time. The shift test assumes approximate invariance to such rotations. Overlapping T2 horizons share parts of the same interpolated trajectory. The released daily scores blend neighboring clinic assessments, and linear detrending can leave a clinic-schedule bend or rounding noise. Among eligible patients the T1 detrended motor-score SD ranged from {t1res.outcome_sd.min():.5f} to {t1res.outcome_sd.max():.3f} points. Uncertainty includes only the available training patients. Circular shifts and pointwise bootstrap intervals answer different questions. The release cannot establish whether these associations hold for independently measured clinical change.

Run `env -u PHASE8_UNLOCK .venv/bin/python run_phase6.py` from the repository root with the Phase 5 environment. The command verifies the locally tagged amendment, training population, frozen inputs, model outputs and SHAP additivity, then compares two complete builds byte for byte before publication. The held-out partitions remain locked. [Registered plan](../../docs/phase6_amendment.md) · [Verification receipt](verification.json) · [Checksums](artifacts.json)
"""
    out.md(OUT+"report.md",report)

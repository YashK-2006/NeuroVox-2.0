"""Final report and plots generated from the registered comparisons."""
import os
os.environ["MPLBACKEND"]="Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT="reports/phase_08/"
FIG="reports/figures/phase_08/"


def render(out, tables, frozen, state):
    paired = tables["paired_comparisons"]
    primary = paired[paired.registered_comparator & paired.subset.eq("all")]
    ranges = tables["intervals"].query("subset == 'all'").set_index(["partition","task"])
    displays, interval_rows = [], []
    for r in primary.itertuples():
        i = ranges.loc[(r.partition,r.task)]
        displays.append(f"| {r.partition} | {r.task} | {r.patients} | {r.days} | {r.model_mae:.3f} | "
                        f"{r.comparator} {r.baseline_mae:.3f} | {r.mae_difference:+.3f} "
                        f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.relative_improvement:+.1%} | "
                        f"{'Pass' if r.passes_numeric_rule else 'Fail'} |")
        zero = f"{i.fraction_including_zero:.1%}" if r.task=="T2" else "—"
        interval_rows.append(f"| {r.partition} | {r.task} | {i.width:.3f} | {i.patient_macro_coverage:.1%} "
                             f"[{i.coverage_lo:.1%}, {i.coverage_hi:.1%}] | "
                             f"{i.worst_patient_coverage:.1%}–{i.best_patient_coverage:.1%} | {zero} |")
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.7),layout="constrained")
    for ax,task in zip(axes,("T2","T1")):
        group=primary[primary.task.eq(task)]
        y=np.arange(len(group))
        ax.axvline(0,color=".5",ls="--")
        ax.hlines(y,group.ci_low,group.ci_high,color="#215d79",lw=2)
        ax.scatter(group.mae_difference,y,color="#215d79",zorder=3)
        ax.set(yticks=y,yticklabels=group.partition,ylim=(len(y)-.5,-.5),title=f"{task} vs {group.comparator.iloc[0]}",
               xlabel="Frozen MAE minus baseline MAE (points)")
    fig.suptitle("Paired differences with 95% patient-cluster intervals")
    out.fig(FIG+"01_paired_mae.png",fig)
    plt.close(fig)
    people=tables["per_patient"]
    people=people[(people.model=="frozen")&(people.subset=="all")&(people.partition!="pooled")]
    fig,axes=plt.subplots(2,1,figsize=(10,5.4),sharex=True,layout="constrained")
    for ax,task in zip(axes,("T2","T1")):
        g=people[people.task.eq(task)].sort_values(["partition","patient"])
        x=np.arange(len(g))
        ax.axhline(.9,ls="--",color=".5",lw=1)
        ax.scatter(x,g.coverage,c=g.partition.map({"test":"#215d79","validation":"#ad592e"}))
        ax.set(ylim=(-.05,1.07),ylabel=f"{task} fraction covered",xticks=x,xticklabels=g.patient.astype(str))
    axes[-1].set_xlabel("Patient ID · blue = test, orange = validation")
    fig.suptitle("Coverage of the fixed Phase 7 ranges by held-out patient")
    out.fig(FIG+"02_patient_coverage.png",fig)
    plt.close(fig)
    test=primary[primary.partition=="test"].set_index("task")
    t1=test.loc["T1"]
    t2=test.loc["T2"]
    t1_verdict = ("met" if t1.passes_numeric_rule else "missed")+" the secondary decision threshold"
    t2_verdict = ("met" if t2.passes_numeric_rule else "missed")+" the primary decision threshold"
    metrics=tables["metrics"]
    undefined=metrics.loc[metrics.spearman.isna() & metrics.partition.eq("test") & metrics.subset.eq("all")]
    undef=", ".join(f"{r.task} {r.model}" for r in undefined.itertuples()) or "none"
    report=f"""# Phase 8 · Final evaluation on unseen patients

On the test patients the frozen T2 model {t2_verdict} against time alone. Its MAE difference was {t2.mae_difference:+.3f} points. The frozen T1 model {t1_verdict} against the training mean, with a difference of {t1.mae_difference:+.3f} points. Test is the designated evaluation cohort. Validation is an independent secondary check. Pooling both partitions gives a descriptive estimate.

| Partition | Task | Patients | Days | Frozen MAE | Comparator MAE | Paired difference [95% CI] | Relative improvement | Numerical rule |
|---|---|---:|---:|---:|---|---|---:|---|
{chr(10).join(displays)}

MAE pools eligible days. The paired difference uses frozen minus comparator MAE on the same days. The rule requires at least 5% relative improvement and a paired upper confidence limit below zero. The interval uses 2,000 seed-42 bootstrap draws of whole patients. Validation and pooled rule values show the same arithmetic and have descriptive status. The exact-28 subset and alternative legitimate comparators are exploratory. [All paired comparisons](paired_comparisons.csv) · [Metrics and finite bootstrap counts](metrics.csv) · [Per-patient errors and coverage](per_patient.csv)

![Paired differences in motor UPDRS points](../figures/phase_08/01_paired_mae.png)

The T2 ElasticNet has {np.count_nonzero(frozen['T2']['estimator'].coef_)} nonzero coefficients and predicts {float(frozen['T2']['estimator'].intercept_):+.6f} points for every input. Its error relative to time alone measures how this constant performed. It supplies no evidence that voice changed a progression prediction. The T1 result describes the exact serialized fit with the shared T2-selected configuration and task-specific coefficients. The Phase 5 T1 nested estimates describe a procedure selecting on T1 inside each outer split. Any advantage over a mean would describe the entire voice, time and demographic model. This comparison cannot isolate a causal effect or the contribution of voice alone.

## Fixed ranges in motor UPDRS points

| Partition | Task | Width | Patient-average coverage [95% cluster CI] | Individual coverage range | T2 fraction including zero |
|---|---|---:|---|---|---:|
{chr(10).join(interval_rows)}

The original full-precision training radius is centered on each frozen prediction. Coverage gives each patient equal weight, then each eligible day equal weight within that patient. The dashed line in the figure marks the nominal target. Inclusion of zero leaves the direction of change unresolved. [Fixed range results and denominators](intervals.csv)

![Coverage by patient for T1 and T2](../figures/phase_08/02_patient_coverage.png)

## Limits

The sample contains {int(t2.patients)} test patients and {int(ranges.loc[('validation','T2'),'patients'])} eligible validation patients for progression. Many days from the same person add little independent information about generalization. In particular, intervals from four validation clusters are unstable and can collapse at a boundary. Spearman correlation is undefined for constant predictions or outcomes. Undefined full-test Spearman entries were {undef}. R² and rank correlation can also be unstable in small samples. Bootstrap intervals exclude undefined draws and condition on the fixed predictors. Descriptive coverage gives no guaranteed patient-specific coverage.

Motor labels between clinic assessments are linear interpolations. The progression target describes a change along that released trajectory over a matched 24–32 day horizon. Accuracy for independently assessed clinical change and screening performance remain unknown. [Registration](../../docs/phase8_protocol.md) · [Predictions and errors](predictions.csv) · [Verification receipt](verification.json) · [Artifact ledger](artifacts.json)
"""
    out.md(OUT+"report.md",report)

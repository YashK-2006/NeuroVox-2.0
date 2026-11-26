"""Training-CV materials and figures, rendered directly from the stored results."""
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
import platform
import numpy as np
import pandas as pd

from phase2.dataset import FILE, HASHES, ID, ROOT, SEED
from phase3.artifacts import Artifacts, digest
from .baselines import METHODS, TASKS
from .data import LEDGER
from .metrics import METRICS, N_BOOT, best_baseline

OUT = "reports/phase_04/"
FIG = "reports/figures/phase_04/"
DIAGNOSTIC = "not deployable: interpolated labels embed future clinic information"
DISPLAY = {"mean":"Fit mean","zero":"Zero change","time":"Time only","static_time":"Static + time",
           "C1":"C1 · past slope","C2":"C2 · previous score"}
COLORS = {"mean":"#586977","zero":"#98713c","time":"#247389","static_time":"#c25c43"}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


class Outputs(Artifacts):
    def __init__(self, root):
        self.root = Path(root)
        self.rows = {}
        self.meta = {"git_revision":"refs/tags/phase-04^{commit}", "protocol_commit":git("rev-parse","protocol-v1"),
                     "protocol_sha256":digest(ROOT/"docs/evaluation_protocol.md"),
                     "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in
                                      [ROOT/"run_phase4.py", *sorted((ROOT/"phase4").glob("*.py"))]},
                     "data_sha256":HASHES[FILE], "manifest_sha256":digest(ROOT/"split_manifest.csv"),
                     "train_table_sha256":json.loads((ROOT/LEDGER).read_text())["artifacts"]["data/processed/phase_03/train.csv"]["sha256"],
                     "python":platform.python_version(),"libraries":{p:version(p) for p in ["numpy","pandas","matplotlib","Pillow"]},
                     "config":{"seed":SEED,"outer_folds":5,"repeats":3,"patient_bootstrap":N_BOOT,
                               "interval":"95% percentile", "backend":"Agg","partition":"train",
                               "task_definitions":TASKS,"legitimate_methods":METHODS,"configuration_source":"docs/evaluation_protocol.md"}}
        self.metadata_text = json.dumps(self.meta,sort_keys=True,separators=(",",":"))

    def finalize(self):
        files = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file():
                name = path.relative_to(self.root).as_posix()
                files[name] = {"sha256":digest(path)}
                if name in self.rows:
                    files[name]["rows"] = self.rows[name]
        self.json(OUT+"artifacts.json",{"files":files})


def interval(row, metric):
    def number(x):
        return f"{x:.3f}" if np.isfinite(x) else "undefined"
    return f"{number(row[metric])} [{number(row[metric+'_lo'])}, {number(row[metric+'_hi'])}]"


def score_table(scores):
    lines = ["| Task | Cohort | Baseline | Days | MAE [95% CI] | RMSE [95% CI] | R² [95% CI] | Spearman [95% CI] | Patient-macro MAE [95% CI] |",
             "|---|---|---|---:|---|---|---|---|---|"]
    for _,r in scores.sort_values(["task","subset","model"],ascending=[False,True,True]).iterrows():
        lines.append("| "+" | ".join([r.task,r.subset,DISPLAY[r.model],str(r.origins),*[interval(r,m) for m in METRICS]])+" |")
    return "\n".join(lines)


def figures(out, patients, oof):
    fig, axes = plt.subplots(2,1,figsize=(12,7.5),layout="constrained")
    for ax,task in zip(axes,TASKS):
        p = patients[patients.task.eq(task) & patients.subset.eq("all")]
        for offset, method in zip(np.linspace(-.24,.24,len(METHODS[task])),METHODS[task]):
            m = p[p.model.eq(method)].sort_values(ID)
            x = np.arange(len(m))
            ax.scatter(x+offset,m.mae,label=DISPLAY[method],s=22,color=COLORS[method])
        ax.set(xticks=x,xticklabels=m[ID],xlabel="Training patient ID",ylabel="Patient MAE (UPDRS points)",
               title=f"{task} · all eligible origins")
        ax.legend(ncol=4,fontsize=8)
        ax.grid(axis="y",alpha=.18)
    out.fig(FIG+"01_patient_mae.png", fig)
    plt.close(fig)
    time = oof[oof.model.eq("time")]
    fig, axes = plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,task in zip(axes,TASKS):
        p = time[time.task.eq(task)]
        ax.scatter(p.observed,p.predicted,s=10,alpha=.23,color=COLORS["time"])
        limits = [min(p.observed.min(),p.predicted.min()),max(p.observed.max(),p.predicted.max())]
        ax.plot(limits,limits,ls="--",color="#5b6267",lw=1,label="Perfect agreement")
        ax.set(xlabel="Observed (UPDRS points)",ylabel="Predicted (UPDRS points)",aspect="equal",
               title=f"{task} · time only")
        ax.legend(fontsize=8)
    out.fig(FIG+"02_time_predictions.png",fig)
    plt.close(fig)
    p = oof[oof.task.eq("T2")]
    signed = p.predicted-p.observed
    bins = np.linspace(signed.min(),signed.max(),30)
    fig, axes = plt.subplots(2,2,sharex=True,sharey=True,figsize=(9,6),layout="constrained")
    for ax,method in zip(axes.flat,METHODS["T2"]):
        ax.hist(signed[p.model.eq(method)],bins=bins,color=COLORS[method],edgecolor="white",lw=.4)
        ax.axvline(0,ls="--",lw=1,color="black")
        ax.set(xlabel="Predicted minus observed change (points)",ylabel="Out-of-fold predictions",title=DISPLAY[method])
    out.fig(FIG+"03_progression_errors.png",fig)
    plt.close(fig)


def report(out, benchmark):
    def read(name):
        return pd.read_csv(out.root/(OUT+name+".csv"),skiprows=1)
    scores,ceiling,patients,oof = map(read,["baselines","ceiling_references","patient_errors","oof_predictions"])
    figures(out,patients,oof)
    winners = {task:best_baseline(scores,task) for task in TASKS}
    best = {t:scores[scores.task.eq(t)&scores.subset.eq("all")&scores.model.eq(m)].iloc[0] for t,m in winners.items()}
    n_subjects = oof[ID].nunique()
    exact = scores[scores.subset.eq("exact28")].origins.max()
    p = patients[patients.task.eq("T2")&patients.model.eq(winners["T2"])&patients.subset.eq("all")].set_index(ID)
    time = scores[scores.model.eq("time")&scores.subset.eq("all")].set_index("task")
    tz = oof[oof.task.eq("T2") & oof.model.eq("zero")]
    errors = tz.predicted-tz.observed
    c = ceiling[ceiling.subset.eq("all")].set_index("task")
    text = f"""# Phase 4 · Training-patient baselines

T2 is the primary task. Its best eligible baseline was **{DISPLAY[winners['T2']]}**, with pooled CV MAE {interval(best['T2'],'mae')} points. For secondary T1 the comparator was **{DISPLAY[winners['T1']]}**, with MAE {interval(best['T1'],'mae')}. The relative-improvement threshold and paired interval for voice added value await future voice predictions.

## Evaluation

The registered protocol was committed at `{out.meta['protocol_commit']}` before Phase 4 metrics were computed. Each of {n_subjects} training patients appeared in one evaluation fold per repeat. The all-origin analysis contains {best['T2'].origins} T2 and {best['T1'].origins} T1 patient-days. The exact-28 sensitivity scores the same fitted models on {exact} origins. Rows have three out-of-fold predictions each. Intervals use {N_BOOT:,} patient-cluster draws, carrying the patient's rows and repeats together. Constant predictions have undefined Spearman correlation. Finite draw counts accompany each metric in the CSV. [Protocol](../../docs/evaluation_protocol.md) · [Folds](folds.csv) · [Runs and fitted parameters](runs.csv)

## Legitimate baselines

{score_table(scores)}

Mean and zero use fit-fold target mean and fixed zero, respectively. Time only and static + time use fold-fitted linear regressions. Zero-change applies to T2. Pooled R² below zero means greater squared error than the constant pooled observed mean for that cohort. Patient-macro MAE gives each contributing patient equal weight. The paired differences file uses the prespecified full-cohort winner for each task and identical patient resamples on aligned predictions. [Numeric metrics and CIs](baselines.csv) · [Paired MAE differences](paired_baseline_differences.csv)

## Label-informed ceiling references · {DIAGNOSTIC}

{score_table(ceiling)}

C1 extrapolates the last two strictly earlier observed scores over 28 days. C2 carries forward the last strictly earlier score. Their full-cohort coverage is {c.loc['T2','origins']} of {best['T2'].origins} eligible T2 days and {c.loc['T1','origins']} of {best['T1'].origins} eligible T1 days. Missing past visits cause the difference in denominators. These calculations have privileged access to the released curve and are excluded from comparator selection. [Reference metrics](ceiling_references.csv) · [Reference coverage and predictions](ceiling_oof.csv)

## Patient-level error and prediction patterns

![Patient MAE by baseline](../figures/phase_04/01_patient_mae.png)

Each point is one training patient's mean absolute out-of-fold error across available origins and repeats. For the leading T2 baseline the range is {p.mae.min():.3f} points (ID {p.mae.idxmin()}) to {p.mae.max():.3f} (ID {p.mae.idxmax()}). A pooled MAE alone hides that patient-to-patient variation. [Per-patient errors](patient_errors.csv)

![Predicted and observed scores](../figures/phase_04/02_time_predictions.png)

Each point is a time-only prediction for an unseen training patient in its outer fold. Time-only pooled R² was {time.loc['T2','r2']:.3f} for T2 and {time.loc['T1','r2']:.3f} for T1. The diagonal shows the spread of observed outcomes that a prediction based solely on recruitment time would need to reproduce.

![Distribution of signed errors](../figures/phase_04/03_progression_errors.png)

All panels use the same bins on the full T2 cohort. A negative error means the baseline underpredicted the released change. For zero-change the middle half of errors runs from {errors.quantile(.25):.3f} to {errors.quantile(.75):.3f} points. Absolute errors determine the primary metric, while the signed distribution shows the direction of misses. [Out-of-fold predictions](oof_predictions.csv)

## Verification and limitations

The causal audit rebuilt all {benchmark['training_days']} training days under {benchmark['scenarios_per_day']} raw-data perturbations per day and compared all {benchmark['registered_features']} registered features byte for byte. The archived timed run took {benchmark['runtime_seconds']:.3f} seconds, including input loading. Reruns print their live timings. The guard tests use synthetic paths and never open either real holdout table. [Benchmark](../../docs/phase_04_causality_benchmark.json) · [Checks](verification.json)

Only {n_subjects} patients support inference. Weekly recordings and repeated predictions share patient information. The bootstrap describes conditional uncertainty for these out-of-fold predictions and keeps the winning comparator fixed; it omits refitting and winner-selection uncertainty. Released labels are linear blends between clinical assessments. T2 measures motion along that curve and can cross a bend. Reference accuracy can follow directly from interpolation, and these data cannot verify accuracy for independently observed clinical change. Validation and test remain reserved for Phase 8. [Phase 5 checklist](phase_05_checklist.md)

## Reproduction

From the repository root with the pinned requirements installed, run `MPLBACKEND=Agg .venv/bin/python run_phase4.py`. The command verifies the protocol Git blob, checks the training input, executes the regression and causal checks and rebuilds all Phase 4 outputs twice. Generated CSVs carry a provenance line. Read them with `pd.read_csv(path, skiprows=1)`. [Output inventory and SHA-256 checksums](artifacts.json)
"""
    out.md(OUT+"report.md",text)
    out.md(OUT+"phase_05_checklist.md","""# Phase 5 checklist

- Freeze the model-family grids, inner grouped folds, seed streams, tie breaks and run budget before fitting.
- Reuse the outer assignments, task cohorts and registered feature sets. Fit imputation and scaling inside each inner training fold. Preserve native missing values for LightGBM.
- Compare the inner-selected REDUCED voice + time + static procedure to the fixed legitimate task comparator. Log every attempt. Report the relative MAE improvement and paired patient-bootstrap interval, with exploratory comparisons labelled separately.
- Keep ceiling references and candidate anchors outside all model inputs and decision logic. Independent clinic visits would be required for a verified real-visit sensitivity analysis.
- Preserve locked holdouts and report negative results. Obtain authorization before starting Phase 5.
""")

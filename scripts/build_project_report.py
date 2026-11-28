"""Compile the cumulative Markdown report and charts solely from saved project artifacts."""
import os
os.environ["MPLBACKEND"] = "Agg"

from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures/project_report"
SOURCES = {}


def read_bytes(name):
    payload = (ROOT/name).read_bytes()
    SOURCES[name] = sha256(payload).hexdigest()
    return payload


def js(name):
    return json.loads(read_bytes(name))


def csv(name):
    from io import BytesIO
    payload=read_bytes(name)
    return pd.read_csv(BytesIO(payload),skiprows=int(payload.startswith(b"# ")))


def table(frame):
    def fmt(v):
        if pd.isna(v):
            return "—"
        if isinstance(v,(float,np.floating)):
            return f"{v:.4g}"
        return str(v).replace("|","/")
    return "\n".join(["| "+" | ".join(frame.columns)+" |","| "+" | ".join(["---"]*len(frame.columns))+" |",
                      *["| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None)]])


def ci(row, field="mae"):
    return f"{row[field]:.4f} [{row[field+'_lo']:.4f}, {row[field+'_hi']:.4f}]"


def metric_table(frame):
    return table(pd.DataFrame([{
        "Task":r.task,"Cohort":r.subset,"Procedure":r.model,"Origins":r.origins,
        "MAE [95% CI]":ci(r), "RMSE":f"{r.rmse:.4f}", "R²":f"{r.r2:.4f}",
        "Spearman":f"{r.spearman:.4f}" if pd.notna(r.spearman) else "undefined",
        "Patient-macro MAE":f"{r.patient_macro_mae:.4f}"
    } for _,r in frame.iterrows()]))


def picture(path,caption):
    return f"![{caption}]({path})\n\n*{caption}*"


def main():
    split=csv("reports/phase_02/split_summary.csv")
    p2=js("reports/phase_02/verification.json")
    acoustic=csv("reports/phase_02/acoustic_summary.csv")
    spread=csv("reports/phase_02/within_day_ranges.csv").set_index("Unnamed: 0")
    coverage=csv("reports/phase_02/patient_coverage.csv")
    days=csv("reports/phase_02/recording_days.csv")
    corr=csv("reports/phase_02/acoustic_spearman.csv").set_index("Unnamed: 0")
    p3=csv("reports/phase_03/partition_counts.csv")
    p3sum=js("reports/phase_03/train_summary.json")
    p3check=js("reports/phase_03/verification.json")
    target_stats=csv("reports/phase_03/train_target_distributions.csv")
    missing=csv("reports/phase_03/train_missingness.csv")
    anchor=csv("reports/phase_03/train_anchor_by_patient.csv")
    identities=csv("reports/phase_03/train_acoustic_identities.csv")
    registry=csv("data/processed/phase_03/features_registry.csv")
    baseline=csv("reports/phase_04/baselines.csv")
    ceiling=csv("reports/phase_04/ceiling_references.csv")
    p4check=js("reports/phase_04/verification.json")
    timing=js("docs/phase_04_causality_benchmark.json")
    sets=js("reports/phase_04/feature_sets.json")
    scores=csv("reports/phase_05/metrics.csv")
    decision=csv("reports/phase_05/decision.csv")
    pair_patient=csv("reports/phase_05/paired_patient_errors.csv")
    log=csv("reports/phase_05/fit_log.csv")
    frozen=js("models/phase_05/frozen_config.json")
    fit_summary=js("models/phase_05/fit_summary.json")
    ex=csv("reports/phase_05_extension/decision.csv")
    ex_scores=csv("reports/phase_05_extension/metrics.csv")
    ex_log=csv("reports/phase_05_extension/fit_log.csv")
    ex_check=js("reports/phase_05_extension/verification.json")
    provenance=js("data/raw/provenance.json")
    phase5check=js("reports/phase_05/verification.json")
    original_grid=phase5check["provenance"]["config"]["grid"]
    primary="REDUCED_voice_time_static"
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    date=datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %B %Y")
    meta=dict(source_commit=revision,raw_sha256=provenance["sha256"],seed=timing["seed"],
              library_versions={name:version(name) for name in ("numpy","pandas","matplotlib","Pillow")},
              generator_sha256=digest_file(Path(__file__)),
              calculation="Render saved training results; do not fit models or access holdout measurements")
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for ax,task in zip(axes,["T2","T1"]):
        selected=decision[decision.task.eq(task)].iloc[0]
        b=baseline[baseline.task.eq(task)&baseline.subset.eq("all")&baseline.model.eq(selected.baseline)].iloc[0]
        voice=scores[scores.task.eq(task)&scores.subset.eq("all")&scores.model.eq(primary)].iloc[0]
        expanded=ex_scores[ex_scores.task.eq(task)&ex_scores.subset.eq("all")&ex_scores.model.eq(primary)].iloc[0]
        for y,(row,label,color) in enumerate(zip([b,voice,expanded],
                ["Registered baseline","Original voice search","Expanded voice search"],
                ["#435e70","#207d89","#b25b37"])):
            ax.errorbar(row.mae,y,xerr=[[row.mae-row.mae_lo],[row.mae_hi-row.mae]],fmt="o",capsize=5,color=color)
            ax.text(row.mae,y+.15,f"{row.mae:.4f}",ha="center",fontsize=9)
        ax.set(yticks=[0,1,2],yticklabels=["Registered baseline","Original voice search","Expanded voice search"],
               xlabel="MAE (motor UPDRS points) · lower is better",title=f"{task} · full training CV",
               ylim=(-.4,2.6))
        ax.grid(axis="x",alpha=.18)
    fig.suptitle("Voice-model results against the registered comparators",fontsize=15)
    fig.savefig(FIG/"01_model_comparison.png",dpi=170,metadata={"Description":json.dumps(meta)})
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.5,4.8),layout="constrained")
    for ax,task in zip(axes,["T2","T1"]):
        ax.axvline(0,color="#666",ls="--",lw=1)
        for y,(frame,label) in enumerate([(decision,"Original"),(ex,"Expanded")]):
            r=frame[frame.task.eq(task)].iloc[0]
            ax.errorbar(r.mae_difference,y,xerr=[[r.mae_difference-r.ci_low],[r.ci_high-r.mae_difference]],
                        fmt="o",capsize=5,color=["#207d89","#b25b37"][y])
        ax.set(yticks=[0,1],yticklabels=["Original search","Expanded search"],ylim=(-.5,1.5),
               xlabel="Voice MAE minus baseline MAE (points)",title=f"{task} · paired 95% patient-bootstrap CI")
        ax.grid(axis="x",alpha=.18)
    fig.savefig(FIG/"02_paired_differences.png",dpi=170,metadata={"Description":json.dumps(meta)})
    plt.close(fig)

    split_display=split.rename(columns={"partition":"Partition","patients":"Patients","recordings":"Recordings",
        "patients_pct":"Patients (%)","recordings_pct":"Recordings (%)"}).round(2)
    acoustic_display=acoustic[["feature","family","valid","median","iqr","p01","p99","tukey_flags"]].rename(
        columns={"feature":"Measurement","family":"Family","valid":"Valid rows","median":"Median","iqr":"IQR",
                 "p01":"P1","p99":"P99","tukey_flags":"Review flags"})
    features=registry.groupby("group",sort=False).size().rename("Columns").reset_index().rename(columns={"group":"Group"})
    all_baseline=baseline[baseline.subset.eq("all")]
    all_scores=scores[scores.subset.eq("all")]
    ablation=all_scores.pivot(index="model",columns="task",values="mae").reset_index().rename(columns={"model":"Procedure"})
    extension=ex_scores[ex_scores.subset.eq("all")].pivot(index="model",columns="task",values="mae").reset_index().rename(columns={"model":"Procedure"})
    decisions=[]
    for label,frame in [("Original",decision),("Expanded",ex)]:
        for _,r in frame.iterrows():
            decisions.append({"Search":label,"Task":r.task,"Comparator":r.baseline,
                "Relative improvement":f"{r.relative_improvement*100:+.2f}%",
                "Voice − baseline MAE":f"{r.mae_difference:+.4f}",
                "Paired 95% CI":f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]","Passes rule":"Yes" if r.adds_value else "No"})
    grid=pd.DataFrame([{"Family":f,"Registered settings":json.dumps(p,sort_keys=True)} for f,p in original_grid])
    tags=["phase-03","protocol-v1","phase-04","phase-05","phase5-search-v2","phase5-extension"]
    history=pd.DataFrame([{"Milestone":tag,"Commit":subprocess.check_output(["git","rev-parse",tag],cwd=ROOT,text=True).strip()[:7]} for tag in tags])
    primary_scores=scores[scores.model.eq(primary)&scores.subset.eq("all")].set_index("task")
    d=decision.set_index("task")
    e=ex.set_index("task")
    af=acoustic.set_index("feature")
    patient_findings=[]
    for task,g in pair_patient.groupby("task",sort=False):
        patient_findings.append(
            f"For {task}, {int(g.mae_difference.lt(0).sum())} of {g['subject#'].nunique()} patients had lower MAE with the original selected voice procedure. "
            f"Its patient-macro MAE was {g.mae.mean():.4f} points. The patient errors ranged from {g.mae.min():.3f} "
            f"to {g.mae.max():.3f} points.")
    config=frozen["options"]
    example=p2["example_ids_in_coverage_order"]
    snapshot=[]
    for label,frame in [("Registered baseline",baseline),("Original voice procedure",scores),("Expanded voice procedure",ex_scores)]:
        for task in ["T2","T1"]:
            name=d.loc[task,"baseline"] if label=="Registered baseline" else primary
            r=frame[frame.task.eq(task)&frame.model.eq(name)&frame.subset.eq("all")].iloc[0]
            snapshot.append(dict(Task=task,Procedure=label,MAE=f"{r.mae:.4f}",CI=f"[{r.mae_lo:.4f}, {r.mae_hi:.4f}]"))
    report=f"""# Project Report — Draft

## Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson’s Disease Using Voice Biomarkers

**NeuroVox 2.0 · B.Tech major project · Electronics and Communication Engineering · SRM Institute of Science and Technology**

**Team** — GVS Keerthana, K Yash Karthik, and P Bala Pramod  
**Supervisor** — Dr. R. Srinath, Assistant Professor, Department of ECE  
**Report date** — {date}  
**Scope** — Work completed through Phase 5 and the registered exploratory expansion  
**Source revision** — `{revision}`

The team and supervisor details follow the supplied Review-0 presentation. This draft consolidates the completed data and machine-learning work. Scientific results below come from saved analysis outputs. Images show the training cohort except for aggregate partition counts. The prototype application, hardware integration, explanation analysis, uncertainty calibration and final holdout evaluation remain planned work.

## Abstract

This project investigates whether repeated acoustic measurements from patients with early Parkinson’s disease can estimate current motor severity and predict the change in motor severity approximately one month ahead. The selected data source is the UCI Parkinsons Telemonitoring release, containing {p2['input_recordings']:,} voice-recording rows from {p2['distinct_assigned_patients']} patients. The measurements are precomputed acoustic biomarkers, and the released clinical scores are linearly interpolated. Whole patients were assigned to training, test and validation partitions to support assessment on unseen individuals.

The completed implementation preserves the raw release, records its checksum, audits the training recordings, constructs patient-day observations, creates cutoff-safe voice features and evaluates baseline and voice models using nested patient-grouped cross-validation. The training cohort contains {p2['exploratory_patient_days']} patient-days, of which {int(p3.loc[p3.partition.eq('train'),'matched'].iloc[0])} have an eligible progression target. Ridge, ElasticNet, Random Forest and LightGBM were compared with a fixed search budget. The original voice selection procedure had T2 MAE {d.loc['T2','voice_mae']:.4f} points, compared with {d.loc['T2','baseline_mae']:.4f} for the registered time-only baseline. The subsequent expanded search had T2 MAE {e.loc['T2','voice_mae']:.4f}. Both searches failed the preregistered improvement rule.

The current contribution is a reproducible data-preparation and evaluation system with a documented negative result. The evidence does not establish that the tested voice models add predictive value for unseen patients under this protocol. Interpolated outcomes and the small number of independent patients are central limits on interpretation.

## Contents

1. [Research purpose and Phase 1](#phase-1--research-definition-and-review-0)
2. [Phase 2 — Dataset audit and exploration](#phase-2--dataset-ingestion-partitioning-and-exploration)
3. [Phase 3 — Prediction table and targets](#phase-3--patient-day-table-targets-and-causal-features)
4. [Phase 4 — Evaluation protocol and baselines](#phase-4--evaluation-protocol-and-baselines)
5. [Phase 5 — Models, ablations and frozen fits](#phase-5--voice-models-ablations-and-freeze)
6. [Expanded search](#phase-5-extension--expanded-exploratory-search)
7. [Software, verification and reproducibility](#software-verification-and-reproducibility)
8. [Limitations and remaining phases](#limitations-and-remaining-phases)

## Phase 1 — Research definition and Review-0

### Motivation and research questions

The Review-0 presentation established a longitudinal severity-estimation problem. Voice production involves coordinated control of timing, amplitude and harmonic structure. Acoustic measures of those properties provide a possible route to tracking patient variation over time. The project therefore asks whether a patient's observed voice measurements and their history contain useful information about motor symptom severity.

Two tasks were defined. **T1, current severity**, estimates the motor UPDRS score on the prediction day. **T2, progression**, estimates the difference between a future motor score approximately 28 days later and the current day's score. Positive T2 values indicate an increase in the released motor score. T2 became the primary outcome in the frozen evaluation protocol, with T1 secondary.

### Data and methodology choices

The selected cohort is the UCI Parkinsons Telemonitoring dataset. Each record links a patient identifier and recruitment-relative time with demographics, motor and total UPDRS, and acoustic measurements. The scope of the implemented modelling work is numerical feature analysis. These released measurements support model development without performing new waveform extraction.

The original proposal also identified explanations, confidence intervals, a web application and low-cost hardware as later deliverables. Those aims motivated an interpretable and reproducible pipeline, but their implementation depends on subsequent phases. In particular, the completed research does not establish compatibility between UCI's precomputed measurements and features extracted from a live microphone.

Three rules guided the implementation. All records from a patient stay within one partition. Features at a prediction cutoff use only information available through that cutoff. Interpolated clinical labels are excluded from deployable predictor inputs, including their historical values, because they can contain information from a later clinic assessment. Subject identifiers are used for grouping and auditing.

### Phase 1 outcome

Phase 1 produced the problem definition, project title, two target tasks, dataset choice, evaluation principles and proposed architecture through the Review-0 presentation. The phase definition follows the user's project context and presentation. The implemented evaluation details were subsequently fixed in the Phase 4 protocol. [Frozen protocol](docs/evaluation_protocol.md)

## Phase 2 — Dataset ingestion, partitioning and exploration

### Source verification and provenance

The workflow ingested the official UCI archive and preserved `parkinsons_updrs.data` and its companion names file byte-for-byte. The actual release matched the expected recording and patient totals. Its CSV has the identifier, time, demographics, clinical outcomes and the acoustic columns documented in the project dictionary. The old names file's attribute-count header is inconsistent with the actual column list; the implementation validates the explicit released schema. [Data dictionary](data/data_dictionary.md)

| Provenance field | Recorded value |
|---|---|
| Dataset | {provenance['dataset']} |
| Creators | {provenance['creators']} |
| License | {provenance['license']} |
| File | `{provenance['filename']}` |
| Retrieved | {provenance['retrieved_at']} |
| Raw SHA-256 | `{provenance['sha256']}` |
| Archive SHA-256 | `{provenance['archive_sha256']}` |

The archived file is the authority for every downstream analysis. Ingestion checks the expected hashes and schema before proceeding. [Recorded provenance](data/raw/provenance.json) · [UCI dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

### Patient-level partition

Numerically sorted patient IDs were shuffled with NumPy PCG64 and seed {timing['seed']}. The requested whole-patient allocation was saved in `split_manifest.csv`. The manifest is deterministic, covers all input patients and maps every recording to one partition.

{table(split_display)}

{picture('reports/figures/phase_02/01_split.png','Figure 1. Patient and recording counts across the three partitions.')}

The recording percentages differ from patient percentages because individuals contribute different numbers of recordings. Subsequent exploratory distributions use training measurements only. Test and validation appear here through structural counts. [Split manifest](split_manifest.csv) · [Split summary](reports/phase_02/split_summary.csv)

### Data quality and repeated recordings

The training audit found {p2['train_quality']['missing']} missing cells, {p2['train_quality']['infinite']} infinite values and {p2['train_quality']['exact_extra']} extra exact full-row duplicates. It also found {p2['train_quality']['repeated_times']} repeated patient–timestamp combinations involving {p2['train_quality']['rows_at_repeated_times']:,} rows. Timestamp equality alone cannot identify two rows as the same audio recording, because the release lacks identifiers for the underlying audio takes.

Every training patient-day had multiple takes, with observed counts ranging from {days.recordings.min()} to {days.recordings.max()}. The median within-day range was {spread.loc['Jitter(%)','median_range']:.5f} for Jitter(%), {spread.loc['Shimmer','median_range']:.5f} for Shimmer and {spread.loc['HNR','median_range']:.3f} dB for HNR. In contrast, the maximum within-day motor-score range was {p3sum['max_within_day_motor_range']:.3f} points. These observations motivated patient-day medians and retained measures of take dispersion.

There are {p2['train_quality']['negative_time_rows']} training recordings with negative recruitment-relative time, from patient {p2['train_quality']['negative_time_ids'][0]}. Their origin is undocumented. The project retains them with an audit flag and uses the same elapsed-day rule throughout. [Quality checks](reports/phase_02/column_quality.csv) · [Within-day ranges](reports/phase_02/within_day_ranges.csv)

### Recording coverage

{picture('reports/figures/phase_02/02_coverage.png','Figure 2. Recording volume per training patient and the observed-day timeline.')}

Training patients contributed {coverage.recordings.min()}–{coverage.recordings.max()} recordings across {coverage.days.min()}–{coverage.days.max()} observed days. The median interval between observed days was {days.gap_days.median():.0f} days and the longest was {days.gap_days.max():.0f}. First-to-last observed spans ranged from {coverage.span_days.min()} to {coverage.span_days.max()} days. A long span therefore does not guarantee dense history. Later feature construction records the number of observed days in each window and leaves unsupported slopes missing. [Per-patient coverage](reports/phase_02/patient_coverage.csv)

### Motor-score structure

{picture('reports/figures/phase_02/03_motor_updrs.png','Figure 3. Recording-level motor UPDRS distribution and example daily trajectories, labelled as interpolated.')}

The score histogram is weighted by recording count. Example trajectories use daily medians. Their smooth segments follow the interpolation used in the release, and their visual smoothness cannot establish that motor symptoms themselves followed a smooth day-to-day course. The trajectories also show that score direction differs across patients. This matters when interpreting either a pooled average change or a model's forecast.

Examples were chosen using recording coverage before viewing their acoustic or clinical trends. Ranking used distinct observed days, then follow-up span and patient ID. The selected IDs were {', '.join(map(str,example))}. The same examples support the voice-trend figures.

### All acoustic measurements

The dataset contains jitter measures for vocal-cycle timing, shimmer measures for amplitude variation, NHR and HNR for noise and harmonic structure, and RPDE, DFA and PPE for additional signal properties. The analysis used the original numeric scales. Jitter(%) and Jitter(Abs) are labelled as file scale where serialization units could not be verified consistently.

{table(acoustic_display)}

The table gives valid recording counts, median, interquartile range, selected tail percentiles and Tukey review-flag counts for every acoustic variable. Flags indicate values outside the training quartiles by more than 1.5 IQRs. The raw measurements were retained. [Full acoustic summary](reports/phase_02/acoustic_summary.csv)

{picture('reports/figures/phase_02/04_acoustics.png','Figure 4. Cumulative distributions of all training recordings and equally weighted patient medians for every acoustic measurement.')}

Jitter and shimmer have long upper tails. Jitter(%) has median {af.loc['Jitter(%)','median']:.5f} and P99 {af.loc['Jitter(%)','p99']:.5f}; Shimmer has median {af.loc['Shimmer','median']:.5f} and P99 {af.loc['Shimmer','p99']:.5f}. HNR has median {af.loc['HNR','median']:.2f} dB and P1 {af.loc['HNR','p01']:.2f} dB.

The patient-median curves remove within-person variability and give each patient one observation. A separate equal-patient weighting of recording values yielded medians {af.loc['Jitter(%)','equal_patient_weight_median']:.5f}, {af.loc['Shimmer','equal_patient_weight_median']:.5f} and {af.loc['HNR','equal_patient_weight_median']:.2f} for representative jitter, shimmer and HNR. In this split, unequal recording volume had little effect on their distribution centers.

{picture('reports/figures/phase_02/05_acoustic_trends.png','Figure 5. Representative daily jitter, shimmer and HNR values, and differences from each example patient’s first observed day.')}

The traces fluctuate within patients, with different ranges and patterns across people. This figure was an exploratory first-day comparison. Phase 3 later adopted a baseline using the first three observed days, available only once those days had occurred. That change was motivated by sensitivity to a single initial measurement. Neither this plot nor the pooled correlation figure establishes a causal link between acoustic changes and motor progression.

{picture('reports/figures/phase_02/06_correlation.png','Figure 6. Spearman correlations over one acoustic median per training patient.')}

RAP and DDP, and APQ3 and DDA, produced identical patient rankings. HNR versus Shimmer had Spearman correlation {corr.loc['HNR','Shimmer']:.3f}. These are between-patient summaries of the whole observation period. They motivated later feature reduction, while model inputs were separately rebuilt at each prediction cutoff.

### Phase 2 deliverables

The phase produced the raw release and provenance, data dictionary, split manifest, quality tables, acoustic summaries, per-patient coverage, six PNG figures, an interpreted audit report and the initial Phase 3 checklist. The executable entry point is `run_phase2.py`. [Phase 2 audit](reports/phase_02/audit_report.md)

## Phase 3 — Patient-day table, targets and causal features

### Observation unit and target construction

A patient-day is defined as `floor(test_time)`, matching Phase 2. All takes in the half-open elapsed-day interval [d, d+1) are aggregated. The prediction cutoff is the end of that observed day. Each row retains daily acoustic medians, IQRs, take count, the median fractional test time, age, sex, source recording numbers and the within-day motor-score range.

T1 is the daily median motor UPDRS. For T2, the algorithm searches observed days for the same patient whose elapsed distance from the origin lies between 24 and 32 days inclusive. It selects the day closest to origin +28 and breaks ties with the earlier day. T2 equals the follow-up score minus the origin score. Each row records the chosen follow-up day, actual horizon, label endpoints and matching status.

Unmatched origins are retained. An end-of-follow-up reason applies when the last observation is before origin +24. A sampling-gap reason applies when later observations exist but none lie in the allowed window. These rows can still support T1.

{table(p3.rename(columns={'partition':'Partition','patients':'Patients','days':'Patient-days','matched':'T2 matches','end':'End of follow-up','gap':'Sampling gap','candidates':'Candidate anchors','confirmed':'Verified anchors'}))}

These holdout entries are construction counts. All target distributions and model performance reported below use training patients. [Partition counts](reports/phase_03/partition_counts.csv) · [Design decisions](docs/phase_03_design.md)

{picture('reports/figures/phase_03/01_targets.png','Figure 7. Training patient-day distributions of current motor severity and matched future-minus-current change.')}

{table(target_stats.round(4))}

These distributions weight each eligible patient-day once. Their interpretation differs from the recording-weighted Phase 2 histogram because multiple takes have now been aggregated.

{picture('reports/figures/phase_03/02_horizons.png','Figure 8. Actual elapsed horizon among matched training progression targets.')}

The horizon tolerance allows useful targets when recordings are irregular. The exact-28-day cohort contains {int(baseline.loc[baseline.task.eq('T2') & baseline.subset.eq('exact28'),'origins'].iloc[0])} training origins and was retained for a later sensitivity analysis, using the same fitted model predictions. Horizon itself is excluded from predictor inputs because it is determined by a future observation.

### Clinical-visit ambiguity

The original study assessed patients at baseline and approximately three and six months. The released table gives interpolated scores at home voice-recording times. It does not identify confirmed clinic encounters. First and last recording days, or a bend near the nominal clinic schedule, cannot verify an assessment on that particular day.

Phase 3 detects retrospective **candidate** anchors from daily label slope changes and recording boundaries. Adjacent changes are grouped, and the candidate is localized using the entering and exiting secants where possible. A fixed slope-change tolerance and schedule tolerance are recorded in the configuration. The detector does not force an expected count.

{picture('reports/figures/phase_03/03_timeline.png','Figure 9. A coverage-selected training patient’s interpolated motor trajectory with candidate anchors and nominal protocol dates.')}

The training cohort yielded {int(p3.loc[p3.partition.eq('train'),'candidates'].iloc[0])} candidate anchor days. Patients with no detected interior bend were {', '.join(map(str,anchor.loc[anchor.bends.eq(0),'subject#']))}. Every patient's real visit identification remains unverified. Candidate annotations and their descriptive histories are excluded from predictor groups because they are reconstructed from the completed label trajectory.

There are {p3sum['sensitivity_rows_nowcast_then_change']['candidate'][0]} candidate-day nowcasts and {p3sum['sensitivity_rows_nowcast_then_change']['candidate'][1]} consecutive-candidate changes. These are proxy sensitivity cohorts. The verified-visit cohorts contain {p3sum['sensitivity_rows_nowcast_then_change']['verified'][0]} nowcasts and {p3sum['sensitivity_rows_nowcast_then_change']['verified'][1]} changes that can be certified from the release. Their model errors and patient-level intervals are undefined. Consecutive-candidate change uses voice history ending at the later endpoint, making it a retrospective change-description task. [Anchor audit](reports/phase_03/train_anchor_by_patient.csv)

Under the nominal clinic schedule, a 28-day pair cannot have two real assessment endpoints. The matched training data contain {p3sum['t2_both_candidate_endpoints']} pairs with two candidate endpoints, and no pair can be certified as having two real endpoints. T2 therefore tests whether voice predicts change along the released interpolated trajectory, rather than directly observed clinical change between two monthly visits.

### Feature groups and missing history

{table(features)}

The voice-today group comprises daily acoustic medians, within-day IQRs and take count. Voice-history features use a patient's first three observed daily medians for a frozen acoustic baseline, trailing medians over the registered windows, and ordinary-least-squares slopes over elapsed days. The baseline deviation remains missing before the third observation. A trailing slope requires at least three valid observed days.

Windows are defined as (t−w, t], including the origin and excluding the lower bound. This avoids future observations and handles irregular time gaps explicitly. The same patient's history is available within that patient's partition. Patient identifiers and source rows remain audit keys.

The registry separately specifies static, time and clinical-history groups. Independently verified clinical measurements are unavailable, so clinical-history entries remain missing. No imputation or standardization is fitted in Phase 3. [Feature registry](data/processed/phase_03/features_registry.csv)

{table(missing.round(3))}

Missing history has a different meaning from a missing raw recording value. It indicates that the requested time window or baseline is not yet supported. Phase 4 and Phase 5 fit handling for these cells inside their training folds.

### Acoustic identity check

{table(identities)}

The exact-decimal check found small discrepancies from the threefold RAP/DDP and APQ3/DDA relationships at released precision. Their strong redundancy motivated the REDUCED feature set. All original measurements remain in the patient-day data so experiments can compare feature sets explicitly.

### Phase 3 deliverables

The final phase writes one CSV per partition, a feature registry, target-coverage tables, candidate and verified sensitivity cohorts, training distributions, three PNG figures, a design document and checksums. These supersede the preliminary Phase 3 tables, as recorded in the final design document. CSVs begin with a provenance line, so consumers skip that line before reading the header. [Phase 3 report](reports/phase_03/phase_03_report.md)

The saved verification status is **{p3check['synthetic_irregular_matching']}** for synthetic target matching, **{p3check['three_day_baseline_and_windows']}** for three-day baseline and window tests, and **{p3check['partition_and_phase2_reconciliation']}** for partition reconciliation. A brute-force reference checked {p3check['brute_force_training_targets']} training origins. Future-value perturbations and past-label perturbations left feature bytes {p3check['future_noise_feature_bytes']}; replacing holdout measurements left the train CSV bytes {p3check['holdout_replacement_train_csv_bytes']}. The full-run publication procedure requires two byte-identical builds. [Phase 3 verification](reports/phase_03/verification.json)

## Phase 4 — Evaluation protocol and baselines

### Protocol registration and holdout protection

The evaluation protocol was committed and tagged `protocol-v1` before Phase 4 metrics were computed. T2 is primary. The loader checks the Phase 3 artifact checksum and provenance before returning a table. It refuses test or validation access before reading the table unless `PHASE8_UNLOCK=1`. Training evaluation explicitly requests the training partition.

Repeated patient-grouped CV uses {timing['seed']} as the seed root, five outer folds and three repeats. Within each repeat every patient appears in one evaluation fold. A patient's other days never enter that fold's fit data. The same outer assignments are used across tasks and models.

### Preprocessing, metrics and decision rule

Linear models fit medians, missing indicators and standardization inside each fit fold. An entirely missing training column falls back to zero before creating indicators. Time-only uses fractional recruitment time. Static + time adds age and sex. Neither model uses clinical labels as inputs.

Performance is reported as pooled row-repeat MAE, RMSE, R², Spearman rank correlation and patient-macro MAE. Each origin has one out-of-fold prediction per repeat. Prediction errors are pooled across repeats, preserving the variability induced by fit-patient composition. Patient-cluster bootstrap intervals resample whole patients with all their rows and repeats. Paired comparisons use the same sampled patient multiplicities for both models. The recorded configuration uses {p4check['provenance']['config']['patient_bootstrap']:,} draws.

Voice adds value only when its pooled MAE is at least 5% lower than the best eligible baseline and the upper endpoint of the paired interval for voice MAE minus baseline MAE is below zero. This rule is applied independently to each task. Comparator selection is fixed from the observed full-cohort baseline errors. [Evaluation protocol](docs/evaluation_protocol.md)

### Baseline performance

The legitimate baselines are the fit-fold mean, time-only and static + time, with zero change added for T2. A low pooled MAE can coexist with substantial patient-to-patient error variation, which is why the project also reports macro averages and patient errors.

{metric_table(all_baseline)}

The table shows MAE confidence intervals and point estimates of the other metrics. The source CSV supplies intervals and finite-bootstrap counts for every metric. A constant zero prediction has undefined Spearman correlation. Negative R² indicates worse squared error than using the cohort's pooled observed mean.

The time-only and mean-change T2 errors are close. The frozen rule selects the lower unrounded MAE as the comparator, while the paired uncertainty does not establish a meaningful difference between them. [All baseline metrics](reports/phase_04/baselines.csv) · [Paired baseline differences](reports/phase_04/paired_baseline_differences.csv)

The exact-28-day sensitivity restricts evaluation to origins whose matched outcome occurs exactly at the nominal horizon. It uses the original out-of-fold predictions without fitting a new model or choosing another comparator. T1 is also evaluated on this origin subset for consistency.

{metric_table(baseline[baseline.subset.eq('exact28')])}

{picture('reports/figures/phase_04/01_patient_mae.png','Figure 10. Patient-level mean absolute error for the legitimate baselines in both tasks.')}

The plotted patient errors expose heterogeneity hidden by a pooled score. Some patients have consistently larger errors across baselines. Repeated predictions on the same patient increase precision about that patient's error pattern, but they do not increase the number of independent individuals.

{picture('reports/figures/phase_04/02_time_predictions.png','Figure 11. Time-only out-of-fold predictions against observed interpolated outcomes.')}

The narrow prediction bands indicate limited ability of recruitment time alone to reproduce the observed between-patient outcome spread. The diagonal is perfect agreement. T1 and T2 use different vertical ranges because severity levels and progression changes have different scales.

{picture('reports/figures/phase_04/03_progression_errors.png','Figure 12. Signed T2 errors from the legitimate baselines, using common histogram bins.')}

Signed error is predicted change minus observed change. Negative errors underpredict the released change. These distributions complement MAE by exposing direction and tails.

### Label-informed ceiling references

C1 extrapolates the last two strictly earlier released motor scores to a 28-day change. C2 carries the last strictly earlier score forward for T1. Their label access includes interpolation-derived information from future clinic assessments. They are labelled nondeployable and excluded from baseline selection and the voice decision.

{metric_table(ceiling)}

Their coverage is smaller because the earliest origins lack sufficient past observations. Their low errors illustrate predictability of the released clinical curve when earlier values of that same curve are available. Such performance cannot establish that voice predicts independently measured clinical change. [Ceiling references](reports/phase_04/ceiling_references.csv)

### Verification outcome

The full causal audit checked {timing['training_days']} training patient-days under {timing['scenarios_per_day']} perturbations per day and compared {timing['registered_features']} registered features byte-for-byte. It perturbed future acoustic and clinical values, earlier noncandidate labels, and all earlier labels. The archived audit duration was {timing['runtime_seconds']:.3f} seconds.

Additional checks verify disjoint patient splits, invariance of fit-fold preprocessing to evaluation-fold perturbations, toy metrics, reproducible patient bootstrap draws, separation of ceiling references, and fail-closed holdout access. The baseline log contains {p4check['run_log_rows']} evaluations. [Verification](reports/phase_04/verification.json) · [Timing record](docs/phase_04_causality_benchmark.json)

## Phase 5 — Voice models, ablations and freeze

### Nested model comparison

The original Phase 5 search registered the following candidate settings before fitting.

{table(grid)}

Ridge provides shrinkage for correlated predictors. ElasticNet combines L1 and L2 penalties and can set coefficients to zero. Random Forest averages bootstrap decision trees. LightGBM fits boosted trees and handles missing input values natively. Linear models use the fold-local imputation and standardization specified earlier. Random Forest uses fold-local median imputation and indicators.

Each outer fit partition is divided into three grouped inner folds. Candidates are ranked by pooled inner absolute error, with configuration-order ties. The selected family and configuration are then fitted using all outer fit patients and scored on the outer evaluation patients. Per-family winners generate additional exploratory predictions. Outer outcomes do not enter selection.

### Registered feature comparisons

| Feature set | Input columns | Content |
|---|---:|---|
| FULL | {len(sets['FULL'])} | Both voice groups, time, age and sex |
| REDUCED | {len(sets['REDUCED'])} | FULL with DDP and DDA families and their derivatives removed |
| COMPACT | {len(sets['COMPACT'])} | Selected jitter, shimmer, noise and nonlinear acoustic families, shared counts, time and static variables |

Additional ablations compare current voice, current voice with time, current plus historical voice, and current plus historical voice with time. All use REDUCED acoustic families. The primary procedure is REDUCED voice + time + static. [Ordered feature sets](reports/phase_05/features.json)

### Results

{table(ablation.round(4))}

These are full-cohort CV MAEs. Family-specific rows tune within that family. The combined procedure selects across families inside each outer fit partition. Its pooled score can exceed each individual family's pooled score because different inner folds can select different, imperfectly generalizing winners. The table cannot be used to redefine the registered primary comparison after observing results.

{metric_table(scores[scores.model.eq(primary)])}

The original voice procedure failed the registered comparison on both tasks. T2 errors were close to the baseline with a paired interval spanning zero. T1 had higher MAE and a paired interval favoring the mean baseline. These findings concern the evaluated procedures and cohort; they do not prove that every possible voice representation lacks useful information.

{picture('reports/figures/project_report/01_model_comparison.png','Figure 13. Saved full-cohort MAE estimates and patient-cluster intervals for the registered baseline, original voice procedure and expanded voice procedure.')}

This consolidated figure uses the saved metrics from each completed experiment. Interval overlap alone is not the decision test; the paired differences in Figure 14 account for the shared evaluation patients.

{picture('reports/figures/project_report/02_paired_differences.png','Figure 14. Paired differences in MAE between the voice procedures and their registered baseline, with patient-cluster 95% intervals.')}

Values left of zero favor voice. The rule also requires the prespecified relative improvement threshold. The T2 intervals span zero, while both T1 intervals lie above zero.

{table(pd.DataFrame(decisions))}

### Per-patient findings and final fits

{' '.join(patient_findings)}

The all-training primary-task search selected {frozen['family']} with alpha {config['alpha']} and L1 ratio {config['l1_ratio']}. One configuration was then used for separate final T1 and T2 fits, with task-specific targets and preprocessing.

The frozen T2 fit has {fit_summary['T2']['nonzero_coefficients']} nonzero coefficients and predicts {fit_summary['T2']['min_prediction']:+.4f} points for every input. Regularization removed all input-dependent variation from this fitted model. The frozen T1 fit has {fit_summary['T1']['nonzero_coefficients']} nonzero coefficients in the augmented design. Those coefficients include effects of the declared preprocessing and should not be interpreted as causal clinical effects.

T1 nested CV selected settings for T1 independently, while the final T1 fit shares the configuration selected on T2. Its nested result therefore evaluates a different selection procedure from that exact final refit. The saved models have no independent holdout performance estimate at this stage. [Frozen configuration](models/phase_05/frozen_config.json) · [Fit summary](models/phase_05/fit_summary.json)

The completed original experiment logged {len(log):,} fits and {int(log.warnings.astype('string').fillna('').ne('').sum())} warning-bearing fits. Serialization checks verified identical predictions after loading the saved bundles. [Run log](reports/phase_05/fit_log.csv) · [Verification](reports/phase_05/verification.json)

## Phase 5 extension — Expanded exploratory search

### Reason and scope

After inspecting the original negative results, the project ran a registered expanded search. The amendment increased the recorded configurations to {ex_check['configurations_per_family']['ridge']} per family and {ex_check['total_candidates']} overall. It broadened regularization strengths, feature subsampling, leaf sizes, boosting rounds and squared versus absolute-error objectives. The same patient assignments, REDUCED feature set, targets, inner-selection metric and baseline decision rule were used.

This is exploratory research following prior results. Its intervals do not adjust for the sequence of research decisions. The extension cannot be presented as an untouched confirmatory experiment. The recorded LightGBM list includes both default and explicitly named regression objectives for two otherwise matching settings; those entries are behaviorally equivalent, so the list size exceeds the count of distinct LightGBM algorithms. [Amendment v2](docs/evaluation_amendment_v2.md) · [Frozen expanded grid](phase5_extension/grid.py)

### Expanded results

{table(extension.round(4))}

The expanded selection procedure achieved T2 MAE {e.loc['T2','voice_mae']:.4f} and T1 MAE {e.loc['T1','voice_mae']:.4f}. T1 improved relative to the original voice procedure, while remaining worse than its registered baseline. T2 worsened. Neither task passed the joint relative-improvement and paired-interval requirement.

The expanded log contains {len(ex_log):,} fits. It records {int(ex_log.warnings.astype('string').fillna('').ne('').sum())} warning-bearing fit, an inner ElasticNet convergence warning on a configuration that was not selected for that outer fold. The repeated full search reproduced its result artifacts byte-for-byte during the executed verification. The expanded results were preserved without replacing the original frozen model bundles. [Extension report](reports/phase_05_extension/report.md) · [Expanded metrics](reports/phase_05_extension/metrics.csv) · [Run log](reports/phase_05_extension/fit_log.csv)

## Software, verification and reproducibility

### Implemented components

| Component | Purpose and entry point |
|---|---|
| Dataset ingestion and split | Verify official bytes, patient membership and seed-based manifest through `phase2/dataset.py` |
| Recording audit and plots | Generate coverage, acoustic and score analysis through `run_phase2.py` |
| Patient-day table | Aggregate takes and create histories, targets and audit annotations through `run_phase3.py` |
| Guarded loader | Validate provenance and table checksum, enforce partition lock through `phase4/data.py` |
| Evaluation primitives | Grouped folds, preprocessing, metrics, patient bootstrap and paired decision through `phase4/` |
| Baseline runner | Generate logged training-CV predictions and reports through `run_phase4.py` |
| Original nested search | Select voice models within grouped inner folds through `run_phase5.py` |
| Expanded search | Run the amended fixed grid through `run_phase5_extension.py` |
| Frozen predictions | Load the task bundle and call `phase5.models.predict_frozen` on its declared patient-day inputs |

The repository includes feature registries, ordered input lists, source hashes, model settings, preprocessing records, per-fit logs, per-patient errors, prediction rows, reports and PNG figures. Preprocessing logs link to individual fits by a stable key. Final models are stored as trusted local joblib bundles with their input order and training parameters.

### Versions and release history

{table(pd.DataFrame(list(phase5check['provenance']['libraries'].items()),columns=['Library','Recorded version']))}

The recorded model environment uses Python {phase5check['provenance']['python']}. The base requirements support data preparation and plotting. The Phase 5 requirements add the ML packages and their pinned versions. LightGBM also needs its platform OpenMP runtime.

{table(history)}

The protocol tag identifies the pre-metric baseline specification. The search amendment tag identifies the expanded-grid registration. Artifact ledgers associate the outputs with configuration, source code, dataset hashes and release revisions. The original released input and the patient manifest remain traceable.

### Reproducing completed work

From the project root, create a Python environment and install the recorded packages.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-phase5.txt
.venv/bin/python -m unittest discover -s tests
```

The phase runners reproduce their respective completed analyses. Use the bundled frozen inputs and Git tags when evaluating later phases.

```sh
MPLBACKEND=Agg .venv/bin/python run_phase2.py
MPLBACKEND=Agg .venv/bin/python run_phase3.py
MPLBACKEND=Agg .venv/bin/python run_phase4.py
MPLBACKEND=Agg .venv/bin/python run_phase5.py
MPLBACKEND=Agg .venv/bin/python run_phase5_extension.py
```

Generating this cumulative report requires only existing outputs.

```sh
.venv/bin/python scripts/build_project_report.py
```

The report builder verifies checksums of its referenced ledger-backed inputs, draws the two cumulative figures from saved metrics, checks image readability and validates relative file links. It does not refit the scientific models. The historical phase verification reports document their own model, split and causality checks. [Source and output manifest](reports/project_report_manifest.json)

## Limitations and remaining phases

### Scientific limits

**Independent sample size.** The modelling sample contains {int(split.loc[split.partition.eq('train'),'patients'].iloc[0])} independent training patients. Multiple days, multiple takes and repeated CV predictions do not create additional independent people. Complex model selection can be unstable at this scale.

**Interpolated outcomes.** The released UPDRS scores contain information from neighboring clinic assessments. T2 measures change along an interpolated trajectory. A horizon crossing a slope bend combines two interpolation segments. These labels cannot verify independently observed month-ahead clinical change.

**Unverified visits.** Candidate anchors are retrospective shape annotations. A verified clinical-history reference and real-visit sensitivity analysis require the original encounter data, which are absent from the release.

**Outcome-dependent availability.** T2 requires a later recording in the allowed window. End-of-follow-up and sampling gaps remove origins from that task, potentially changing which periods are represented.

**Measurement portability.** The model inputs are released UCI values. Live microphone extraction can differ in algorithms, units, recording quality and device characteristics. Compatibility must be established before a live-audio workflow can use these fits.

**Uncertainty and selection.** The patient bootstrap conditions on saved outer predictions and a fixed comparator. It does not refit the full search or account for all post-result research choices. The expanded search is explicitly exploratory.

**Observed result.** The completed voice procedures failed to beat the registered baselines. The project currently supports reproducible investigation and honest negative findings. Clinical utility and independent test performance remain unverified.

### Remaining project roadmap

| Phase | Planned outcome | Current status |
|---|---|---|
| 6 — Explainability | Global/local explanations, grouped permutation importance and fold stability | Pending; the constant frozen T2 model has no input-dependent prediction variation |
| 7 — Uncertainty | Patient-grouped prediction-interval calibration and coverage/width assessment | Pending |
| 8 — Final evaluation | One frozen evaluation on test and validation, reported separately and pooled | Pending; holdout performance is unmeasured |
| 9 — Software prototype | Profiles, recording history, causal feature generation and honest research-result display | Pending |
| 10 — Hardware | AudioSource integration and microphone/device verification | Pending hardware |
| 11 — Final academic materials | Final report, presentation, demonstration and release | Pending |

Later explanations must describe the predictive behavior actually found. Prediction-interval calibration must account for the small grouped sample. The final evaluation must preserve the frozen procedure and report outcomes regardless of direction. The eventual prototype must reflect the measured limitations and the compatibility gap between precomputed training measurements and live audio.

## Sources and project evidence

The Review-0 source is `Project_Review_0.pptx`, supplied from the neighboring `Major_Project/Reviews` directory. The report treats its architecture and claimed future functionality as proposal context. The current methodological specifications are the project design documents and the registered protocols.

The dataset citation is Athanasios Tsanas and Max Little, *Parkinsons Telemonitoring*, UCI Machine Learning Repository, DOI 10.24432/C5ZS3N. The study citation is Tsanas et al., *Accurate Telemonitoring of Parkinson’s Disease Progression by Noninvasive Speech Tests*. [UCI dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) · [Study record](https://pubmed.ncbi.nlm.nih.gov/19932995/)

The phase-specific reports provide the supporting artifact paths and details for the cumulative narrative. [Phase 2](reports/phase_02/audit_report.md) · [Phase 3](reports/phase_03/phase_03_report.md) · [Phase 4](reports/phase_04/report.md) · [Phase 5](reports/phase_05/report.md) · [Expanded search](reports/phase_05_extension/report.md)
"""
    (ROOT/"ProjectReport_draft.md").write_text(report,encoding="utf-8")
    links=re.findall(r'\]\(([^)]+)\)',report)
    for link in links:
        if link.startswith(("http","#")) or link=="reports/project_report_manifest.json":
            continue
        assert (ROOT/link).exists(),link
    images=re.findall(r'!\[[^\]]*\]\(([^)]+)\)',report)
    for image_path in images:
        read_bytes(image_path)
        with Image.open(ROOT/image_path) as im:
            im.load()
            assert min(im.size)>500
    for name in ["reports/phase_03/artifacts.json","reports/phase_04/artifacts.json","reports/phase_05/artifacts.json",
                 "reports/phase_05_extension/artifacts.json"]:
        ledger=js(name)
        for path,expected in ledger.get("artifacts",ledger.get("files",{})).items():
            if path in SOURCES:
                expected=expected.get("sha256") if isinstance(expected,dict) else expected
                assert SOURCES[path]==expected, path
    manifest=dict(source_commit=revision,date=date,seed=timing["seed"],data_sha256=provenance["sha256"],
                  source_sha256=SOURCES,config=dict(report_only=True,holdout_data_loaded=False,model_fitting=False),
                  library_versions=meta["library_versions"],
                  analysis_library_versions=phase5check["provenance"]["libraries"],
                  report_sha256=sha256(report.encode()).hexdigest(),generator_sha256=digest_file(Path(__file__)),
                  figures=images,checked_local_links=sum(not p.startswith(("http","#")) for p in links))
    (ROOT/"reports/project_report_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Created report with {len(report.split())} words, {len(images)} figures and {manifest['checked_local_links']} local links.")


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=="__main__":
    main()

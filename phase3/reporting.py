"""Training-only descriptive results and sensitivity cohorts."""
from decimal import Decimal
from statistics import median
import os
os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2.dataset import ID, FILE, RAW
from .config import CONFIG

DATA = "data/processed/phase_03/"
OUT = "reports/phase_03/"
FIG = "reports/figures/phase_03/"


def md_table(frame):
    return "\n".join(["| " + " | ".join(frame.columns) + " |",
                      "| " + " | ".join(["---"]*len(frame.columns)) + " |",
                      *["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False, name=None)]])


def identities(train_ids):
    pairs = [("Jitter:DDP","Jitter:RAP"), ("Shimmer:DDA","Shimmer:APQ3")]
    raw = pd.read_csv(RAW/FILE, dtype=str)
    raw = raw[raw[ID].astype(int).isin(train_ids)].copy()
    raw["day"] = np.floor(raw.test_time.astype(float)).astype(int)
    rows = []
    for a,b in pairs:
        decimal = raw[[a,b]].map(Decimal)
        grouped = decimal.groupby([raw[ID],raw.day]).agg(lambda s: median(s.tolist()))
        for granularity, frame in [("recording", decimal), ("patient_day",grouped)]:
            residual = (frame[a]-3*frame[b]).abs()
            rows.append((a,b,granularity,len(frame),int(residual.eq(0).sum()),str(residual.max())))
    return pd.DataFrame(rows,columns=["measure","reference","unit","n","exact_3x","max_abs_residual"])


def anchor_audit(events):
    summaries = []
    for subject, rows in events.groupby(level=ID):
        bends = rows[rows.kind.eq("bend")]
        flags = ["clinic records unavailable"]
        if len(bends) != 1:
            flags.append(f"{len(bends)} localized bends")
        if not rows.near_schedule.all():
            flags.append("off schedule")
        if (bends.last_vertex_day > bends.first_vertex_day).any():
            flags.append("multiple adjacent vertices")
        if bends.localization.eq("largest_change_fallback").any():
            flags.append("uncertain intersection")
        summaries.append((subject,len(rows),len(bends),",".join(map(str, rows.index.get_level_values("day"))),
                          ", ".join(flags)))
    return pd.DataFrame(summaries,columns=[ID,"candidates","bends","candidate_days","ambiguity"])


def sensitivity(store, table, registered):
    voice = registered.loc[registered.group.isin(["voice_today","voice_history"]), "name"].tolist()
    counts = {}
    for prefix, mask in [("candidate",table.is_candidate_anchor_day), ("verified",table.is_anchor_day.fillna(False))]:
        selected = table.loc[mask,["motor_UPDRS", *voice]]
        store.csv(OUT+prefix+"_nowcast.csv", selected, index=True)
        pairs = selected.rename(columns={"motor_UPDRS":"later_motor_UPDRS"}).copy()
        grouped = pairs.groupby(level=ID)
        pairs["earlier_motor_UPDRS"] = grouped.later_motor_UPDRS.shift()
        days = pairs.index.get_level_values("day").to_series(index=pairs.index)
        pairs["earlier_day"] = days.groupby(level=ID).shift().astype("Int64")
        pairs["elapsed_days"] = days - pairs.earlier_day
        pairs["change_motor_UPDRS"] = pairs.later_motor_UPDRS - pairs.earlier_motor_UPDRS
        pairs = pairs.loc[pairs.earlier_day.notna()].rename_axis(index={"day":"later_day"})
        store.csv(OUT+prefix+"_consecutive_changes.csv", pairs, index=True)
        counts[prefix] = (len(selected),len(pairs))
    return counts


def plots(store, table, example):
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax, col, title, unit in zip(axes,["motor_UPDRS","change_motor_UPDRS"],["Current severity","Matched progression"],
                                    ["Interpolated motor UPDRS (points)","Future minus current (points)"]):
        x = table[col].dropna()
        ax.hist(x,bins=22,color="#28627c",edgecolor="white")
        ax.axvline(x.median(),color="#b65422",label="Median")
        ax.set(xlabel=unit,ylabel="Training patient-days",title=f"{title} · {len(x)} origins")
        ax.legend()
    store.fig(FIG+"01_targets.png",fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5,4),layout="constrained")
    horizons = table.actual_horizon_days.dropna().astype(int)
    ax.hist(horizons,bins=np.arange(23.5,33.5),color="#277566",edgecolor="white")
    ax.set(xlabel="Actual follow-up horizon (days)",ylabel="Matched training origins",
           xticks=range(24,33),title=f"Timing of the {len(horizons)} matched follow-ups")
    store.fig(FIG+"02_horizons.png",fig)
    plt.close(fig)
    p = table.loc[example]
    fig, ax = plt.subplots(figsize=(9,4.3),layout="constrained")
    ax.plot(p.index,p.motor_UPDRS,"o-",ms=4,color="#28627c",label="Daily interpolated median")
    ax.scatter(p.index[p.is_candidate_anchor_day],p.loc[p.is_candidate_anchor_day,"motor_UPDRS"],
               s=90,marker="D",facecolors="none",edgecolors="#ab4820",linewidth=2,label="Candidate anchor",zorder=3)
    for day in CONFIG["nominal_visit_days"]:
        ax.axvline(day,ls=":",color="#777777",lw=1,label="Protocol schedule" if day==0 else None)
    ax.set(xlabel="Elapsed day since recruitment",ylabel="Interpolated motor UPDRS (points)",
           title=f"Training patient {example} · {len(p)} observed days")
    ax.legend()
    store.fig(FIG+"03_timeline.png",fig)
    plt.close(fig)


def report(store, tables, detail, reg, example, checks):
    count_rows = []
    for part, frame in tables.items():
        counts = frame.match_status.value_counts()
        count_rows.append((part,frame.index.get_level_values(ID).nunique(),len(frame),counts.get("matched",0),
                           counts.get("insufficient_followup",0),counts.get("sampling_gap",0),
                           frame.is_candidate_anchor_day.sum(),frame.is_anchor_day.fillna(False).sum()))
    counts = pd.DataFrame(count_rows,columns=["partition","patients","days","matched","end","gap","candidates","confirmed"])
    store.csv(OUT+"partition_counts.csv",counts)
    train = tables["train"]
    stats = []
    for col in ["motor_UPDRS","change_motor_UPDRS"]:
        x = train[col].dropna()
        stats.append((col,len(x),x.mean(),x.std(ddof=1),*x.quantile(CONFIG["percentiles"])))
    stats = pd.DataFrame(stats,columns=["target","n","mean","sd","min","p05","q1","median","q3","p95","max"])
    store.csv(OUT+"train_target_distributions.csv",stats)
    miss = []
    for group, specs in reg.groupby("group",sort=False):
        data = train[specs.name]
        missing = data.isna()
        miss.append((group,len(specs),data.size,missing.sum().sum(),missing.any(axis=1).sum(),100*missing.mean().mean()))
    miss = pd.DataFrame(miss,columns=["group","features","cells","missing_cells","days_with_missing","missing_pct"])
    store.csv(OUT+"train_missingness.csv",miss)
    horizon = train.actual_horizon_days.value_counts().sort_index().rename_axis("days").rename("origins").to_frame()
    store.csv(OUT+"train_horizons.csv",horizon,index=True)
    anchors = anchor_audit(detail)
    store.csv(OUT+"train_anchor_candidates.csv",detail,index=True)
    store.csv(OUT+"train_anchor_by_patient.csv",anchors)
    ids = set(train.index.get_level_values(ID))
    equal = identities(ids)
    store.csv(OUT+"train_acoustic_identities.csv",equal)
    sizes = sensitivity(store, train, reg)
    zero = train.change_motor_UPDRS.abs().mean()
    both = int((train.is_candidate_anchor_day & train.follow_up_is_candidate_anchor_day.fillna(False)).sum())
    summary = {"t2_zero_change_mae_points":zero,"max_within_day_motor_range":train.within_day_motor_range.max(),
               "t2_both_candidate_endpoints":both,"sensitivity_rows_nowcast_then_change":sizes}
    store.json(OUT+"train_summary.json", summary)
    plots(store, train, example)
    no_bends = anchors.loc[anchors.bends.eq(0),ID].tolist()
    off = detail.loc[~detail.near_schedule].index.get_level_values(ID).unique().tolist()
    m = train.loc[example]
    cand = m.index[m.is_candidate_anchor_day].tolist()
    change = stats.iloc[1]
    origin = stats.iloc[0]
    report = f"""# Phase 3 · Current severity and 28-day change

{md_table(counts)}

The last two columns count retrospective candidate days and independently confirmed visits. End means fewer than 24 days of further follow-up. Gap means there was later follow-up but no observed day in the eligible window. Every unmatched day remains available for T1. The maximum training within-day motor difference was {summary['max_within_day_motor_range']:.3f} points. [Partition counts](partition_counts.csv) · [Patient-day construction and decisions](../../docs/phase_03_design.md)

## Training target distributions

![T1 and T2 distributions](../figures/phase_03/01_targets.png)

The bars give each eligible patient-day one vote. Current severity has a median of {origin['median']:.2f} points. Matched changes have a median of {change['median']:.2f}, with the middle half between {change.q1:.2f} and {change.q3:.2f} points. Predicting zero change on every matched training row gives MAE **{zero:.4f} points**. This arithmetic reference describes the task scale. It uses only matched training labels.

{md_table(stats.round(4))}

![Follow-up horizon histogram](../figures/phase_03/02_horizons.png)

{horizon.loc[28,'origins']} of {horizon.origins.sum()} matched training origins land exactly 28 days ahead. The remaining matches span the permitted tolerance. Preserve actual horizon in later error analyses because the same daily slope produces different amounts of change at different horizons. [Horizon counts](train_horizons.csv)

## Candidate visits and sensitivity sets

![Training trajectory with candidate anchors](../figures/phase_03/03_timeline.png)

The middle-coverage Phase 2 example, patient {example}, has {len(m)} daily medians and candidates on days {', '.join(map(str,cand))}. The dotted lines show the protocol schedule. Only the home recording dates and released labels are observed. Every patient's actual assessment-day identification remains ambiguous. The detector found no bend for patient {", ".join(map(str,no_bends)) or "—"}. The following patients have at least one candidate outside the schedule tolerance of ±{CONFIG["schedule_tolerance"]} days: {", ".join(map(str,off)) or "none"}. [All patient counts and ambiguity reasons](train_anchor_by_patient.csv) · [Candidate locations and signed schedule offsets](train_anchor_candidates.csv)

Across training patients there are {sizes['candidate'][0]} candidate-day nowcasts and {sizes['candidate'][1]} consecutive-candidate changes. The latter use the later day's voice measurements and trailing history, so they describe change that has already elapsed. There are {sizes['verified'][0]} verifiable real-visit nowcasts and {sizes['verified'][1]} verifiable consecutive real-visit changes. Both verified cohort files carry their schemas. [Candidate nowcasts](candidate_nowcast.csv) · [Candidate changes](candidate_consecutive_changes.csv) · [Verified nowcasts](verified_nowcast.csv) · [Verified changes](verified_consecutive_changes.csv)

## Missing history and redundant measurements

{md_table(miss.round(3))}

Baseline deviations become available on the third observed day. A 28-day slope requires three valid days in that window. Clinical-history features require independently documented assessments. The blank cells preserve these distinctions for later grouped experiments. [Registry](../../data/processed/phase_03/features_registry.csv)

{md_table(equal)}

The residual is the absolute difference from three times the reference on the released numeric scale. Rounding leaves small discrepancies. All variants remain available. [Exact decimal checks](train_acoustic_identities.csv)

## Limitations

The study collected clinic scores at baseline and approximately three and six months. Under that schedule a 28-day pair cannot span two real visits. The matched training rows contain {both} pairs with two candidate endpoints and zero pairs with two **verified** real endpoints. Individual clinic encounter records were not released, so the true visit status of a given recording day cannot be certified. T2 tests whether voice predicts change along the interpolated slope between real assessments. An interval crossing a bend combines portions of two slopes. These data cannot validate daily symptom fluctuations or month-ahead change measured directly at two clinic visits. [Study protocol](https://www.cabdyn.ox.ac.uk/complexity_PDFs/Network%20Journal%20Club%20PDFs/athanasios.pdf) · [UCI release](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

Slope-change detection uses the completed label trajectory. First and last recording days can also miss visits. Candidate annotations and their histories are retrospective audit fields. Including them as inputs would compromise the prediction cutoff. Both UPDRS columns and all candidate-derived fields are excluded from voice predictors. Confirmed clinical values remain unavailable. Follow-up gaps and repeated outcomes within patients also limit interpretation of the pooled distributions.

## Verification and handoff

The perturbation suite checked every registered feature at {checks['random_training_cutoffs_each_perturbation']} seeded training cutoffs per scenario, including rerunning the detector. The suite compared every training target to exhaustive matching, reconciled all partitions with Phase 2, and replaced held-out measurements in a temporary raw file. [Test results](verification.json) · [Artifact checksums](artifacts.json) · [Phase 4 checklist](phase_04_checklist.md)
"""
    store.md(OUT+"phase_03_report.md",report)
    store.md(OUT+"phase_04_checklist.md","""# Phase 4 handoff

- [ ] Write the evaluation protocol before fitting. Preserve the patient manifest, target rules, interpolated-label limitation and voice group allowlist.
- [ ] Predeclare repeated five-fold patient-grouped CV with three repeats derived from seed 42. Fit every preprocessing step within its training fold.
- [ ] Register training-mean, zero-change and time-only baselines. Confirmed clinical anchors are unavailable. Record persistence and clinical trends as unavailable unless independent visit records become available. Exclude retrospective proxy histories from models.
- [ ] Register MAE as primary, RMSE, R² and Spearman as secondary, patient-level bootstrap confidence intervals and the prespecified voice-added-value decision rule. Specify which confidence interval width governs the comparison before observing model results.
- [ ] Log every run. Use validation for smoke checks only and reserve the single final test evaluation for Phase 8.
""")

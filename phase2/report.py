"""Render the narrative and linked figures from the verified release."""
from .dataset import ID, REPORT, REP
from .figures import NAMES


def image(i, alt):
    return f"![{alt}](../figures/phase_02/{NAMES[i-1]}.png)"


def write_report(summary, train, days, patients, examples, acoustics, daily, spread, corr, quality):
    rows = "\n".join(f"| {key.title()} | {r.patients:.0f} | {r.patients_pct:.2f}% | {r.recordings:,.0f} | {r.recordings_pct:.2f}% |"
                     for key, r in summary.iterrows())
    example_rows = []
    for subject in examples:
        selected = daily.loc[subject]
        row = [str(subject), str(len(selected))]
        for feature in REP:
            x = selected[feature]
            row.append(f"{x.min():.5g}–{x.max():.5g}")
        example_rows.append("| " + " | ".join(row) + " |")
    jitter, shimmer, hnr = [acoustics.loc[f] for f in REP]
    motor = train.motor_UPDRS
    gaps = days.dropna(subset=["gap_days"])
    largest = gaps.loc[gaps.gap_days.idxmax()]
    shortest = patients.span_days.idxmin()
    low, middle, high = examples
    text = f"""# Phase 2 · Voice biomarkers and motor severity

The official release contains **{len(train) + summary.loc[['test','validation'], 'recordings'].sum():,} recordings from 42 patients**, matching both UCI cohort counts. The training partition contains **{len(train):,} recordings from {len(patients)} patients on {len(days)} patient-days**. Repeated takes vary appreciably within a day. A patient-day is the proposed unit for a prediction made after that day's recordings. [Dataset provenance](../../data/raw/provenance.json) · [Data dictionary](../../data/data_dictionary.md)

## Figure 1 · Split overview

{image(1, 'Patient and recording counts by partition')}

| Partition | Patients | Share of patients | Recordings | Share of recordings |
|---|---:|---:|---:|---:|
{rows}

The bars count unique IDs and their assigned recordings. Assigning whole patients gives training {summary.loc['train','patients_pct']:.2f}% of patients and {summary.loc['train','recordings_pct']:.2f}% of recordings because individuals contribute different numbers of takes. The seed-42 shuffle assigns all 42 IDs once and maps every row. Only these structural counts use test and validation. Preserve the manifest for Phase 3. [Patient assignments](../../split_manifest.csv) · [Counts and percentages](split_summary.csv)

## Figure 2 · Recording volume and coverage

{image(2, 'Training patients ordered by volume, with a mark for every observed day')}

Each mark is one observed elapsed day. Day *d* includes times from *d* up to but excluding *d* + 1. Six recordings from ID 42 have negative recruitment-relative time and fall on day −5. Their origin is undocumented. Retain them and record any choice about pre-recruitment history in Phase 3.

Individuals contribute {patients.recordings.min()}–{patients.recordings.max()} recordings ({100*patients.recordings.min()/len(train):.1f}–{100*patients.recordings.max()/len(train):.1f}% each) across {patients.days.min()}–{patients.days.max()} distinct days. ID {shortest} has the shortest first-to-last observed span at {patients.loc[shortest,'span_days']} days. Across {len(gaps)} intervals between successive observed days, the median is {gaps.gap_days.median():.0f} days. The longest is {largest.gap_days:.0f} days for ID {int(largest[ID])}, from day {int(largest.day-largest.gap_days)} to {int(largest.day)}. A long follow-up span can still contain large gaps. Track the age of the latest observation and count eligible days in each history window. [Per-patient counts, span, and gaps](patient_coverage.csv) · [Day-level counts and gaps](recording_days.csv)

**Example selection.** Before inspecting voice or scores, rank training IDs by distinct days, then first-to-last integer-day span, then numeric ID, all ascending. Choose ranks 1, 13, and 25. IDs {low}, {middle}, and {high} represent sparse, middle, and dense coverage within this training cohort. Figures 3 and 5 use daily medians and break connecting lines across gaps longer than 14 days.

## Recording quality and within-day variation

The 22 training columns contain {quality['missing']} missing cells and {quality['infinite']} infinities. There are {quality['exact_extra']} extra exact full-row duplicates. {quality['rows_at_repeated_times']:,} rows share one of {quality['repeated_times']} patient–timestamp combinations with another row. Timestamp collisions alone cannot establish whether two rows represent the same recording. The release contains precomputed measurements and gives no audio identifiers for resolving these collisions. [Column ranges and quality counts](column_quality.csv)

All {len(days)} patient-days contain multiple takes ({days.recordings.min()}–{days.recordings.max()} per day). Across those days the median within-day maximum minus minimum is {spread[REP[0]].median():.5f} for Jitter(%) on file scale, {spread.Shimmer.median():.5f} for Shimmer, and {spread.HNR.median():.3f} dB for HNR. The largest same-day spread in interpolated motor score is {spread.motor_UPDRS.max():.3f} points. Retain raw takes and use a daily median for each measurement and score at an end-of-day cutoff. Keep take counts and dispersion for auditing day reliability. [Within-day range summaries for all measurements and both scores](within_day_ranges.csv)

## Figure 3 · Interpolated motor UPDRS

{image(3, 'Histogram of recording-level motor scores and three daily trajectories')}

The histogram counts training recordings. The median score is {motor.median():.2f} points (middle half {motor.quantile(.25):.2f}–{motor.quantile(.75):.2f}). In the daily examples ID {middle} rises from {daily.loc[middle,'motor_UPDRS'].iloc[0]:.2f} to {daily.loc[middle,'motor_UPDRS'].iloc[-1]:.2f} points, while ID {low} falls from {daily.loc[low,'motor_UPDRS'].iloc[0]:.2f} to {daily.loc[low,'motor_UPDRS'].iloc[-1]:.2f}. UCI constructed both UPDRS columns by linear interpolation. The resulting smooth segments can span many recording days between clinical assessments. A 28-day change target will inherit that smoothing, limiting what can be inferred about day-to-day symptom fluctuations. [UCI variable descriptions](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

## Figure 4 · Distributions of all 16 precomputed acoustic measurements

{image(4, 'Cumulative distributions of all recordings and of one median per patient')}

Read horizontally at 0.5 to find a median. Each blue curve weights recordings equally, and each orange step gives one patient's median equal weight. The jitter, shimmer, and NHR panels use logarithmic horizontal scales to show long upper tails. Jitter(%) has median {jitter['median']:.5f}, 99th percentile {jitter.p99:.5f}, and maximum {jitter.maximum:.5f}. Shimmer rises from a median of {shimmer['median']:.5f} to {shimmer.p99:.5f} at the 99th percentile. HNR has a longer lower tail, with a first percentile of {hnr.p01:.2f} dB and a median of {hnr['median']:.2f} dB.

Patient medians remove within-person dispersion as well as giving each person one observation. For HNR their middle half is {hnr.patient_median_q1:.2f}–{hnr.patient_median_q3:.2f} dB, compared with {hnr.q1:.2f}–{hnr.q3:.2f} dB for recordings. To isolate the effect of recording volume, give each patient's recordings a combined weight of one. The resulting recording medians are {jitter.equal_patient_weight_median:.5f} for Jitter(%), {shimmer.equal_patient_weight_median:.5f} for Shimmer, and {hnr.equal_patient_weight_median:.2f} dB for HNR. Unequal recording counts have little effect on the centers of these three features in this split.

The summary gives valid counts, missing or non-finite counts, minima, maxima, P1, quartiles, IQR, and P99 for every feature by family. Flag values outside the training quartiles by more than 1.5 IQRs for review. NHR has {int(acoustics.loc['NHR','tukey_flags'])} flags and DFA has {int(acoustics.loc['DFA','tukey_flags'])}. A flag identifies a distribution tail. All values remain available, and any transformation requires evaluation within grouped training folds. [Acoustic summary](acoustic_summary.csv) · [Flagged recording numbers and values](acoustic_review_flags.csv) · [Patient medians](patient_acoustic_medians.csv)

## Figure 5 · Within-patient acoustic changes

{image(5, 'Observed daily jitter, shimmer and HNR alongside changes from first observed day')}

Both columns use the same three coverage-selected patients. The right column subtracts each person's first observed daily median in the original units. The table gives the daily minimum and maximum for each trajectory.

| Patient | Observed days | Jitter(%) · file scale | Shimmer · ratio | HNR · dB |
|---:|---:|---:|---:|---:|
{chr(10).join(example_rows)}

Jitter fluctuates across observed days for all three patients. Shimmer for ID {middle} ends {abs(daily.loc[middle,'Shimmer'].iloc[-1]-daily.loc[middle,'Shimmer'].iloc[0]):.5f} below its first day, while ID {low} ends close to its starting value. ID {high} has the narrowest HNR range of these examples. The acoustic traces vary within patient even along smooth motor-score segments. These three selected histories describe co-movement only. Sparse sampling leaves intervening changes unknown, and an unusually high or low first day shifts every baseline-relative value. Compare absolute and baseline-relative measurements and retain baseline take count and dispersion.

## Figure 6 · Rank correlations among acoustic measurements

{image(6, 'Lower triangle of the Spearman correlation matrix over 25 training patient medians')}

Each patient contributes one median per feature across all their recordings. Spearman ρ is {corr.loc['Jitter:DDP','Jitter:RAP']:.3f} for DDP versus RAP and {corr.loc['Shimmer:DDA','Shimmer:APQ3']:.3f} for DDA versus APQ3. The paired variants give identical patient rankings. HNR tends to be lower in patients with higher median Shimmer (ρ = {corr.loc['HNR','Shimmer']:.3f}). These between-patient associations use only 25 independent patient summaries and cannot establish whether one person's biomarkers track their motor progression. Compare redundant variants in later grouped experiments. Full-history patient medians here are descriptive and would leak future information as prediction-day inputs. [Full-precision matrix](acoustic_spearman.csv)

[Phase 3 target and feature checklist](phase_03_checklist.md)
"""
    (REPORT / "audit_report.md").write_text(text)
    (REPORT / "phase_03_checklist.md").write_text(f"""# Phase 3 checklist

- [ ] Load the verified subject manifest. Use subject ID to group histories, keep partitions separate, and audit contributions. Build and review the protocol on training patients. Use patient-grouped folds for later fitting and feature comparisons.
- [ ] Define the prediction cutoff as the end of an observed elapsed day, with day = floor(test_time). Retain negative elapsed days with an explicit pre-recruitment flag for auditing. Derive one row per patient-day using medians of all takes available by the cutoff. Keep count, within-day dispersion, and source recording numbers. All {len(days)} training patient-days have multiple takes, and their median HNR spread is {spread.HNR.median():.3f} dB. For an earlier cutoff, recompute the summary using only takes already available.
- [ ] **Current severity** is that day's median interpolated motor_UPDRS in points.
- [ ] **Progression** is the matched future day's median motor_UPDRS minus the origin day's median motor_UPDRS, in points. For the same patient, search observed days from origin +24 through origin +32 inclusive. Minimize distance to origin +28 and break ties with the earlier day. Log origin, chosen future day, actual horizon, both labels, and match status. Keep unmatched origins in the audit, with missing progression. They can still contribute to the current-severity task.
- [ ] Build a voice-only feature allowlist from the 16 acoustic measures and their cutoff-safe derivatives. Exclude subject#, motor_UPDRS, and total_UPDRS, including their lags, from predictor inputs. Keep demographics separate from the voice-only specification. Use time to construct histories.
- [ ] At each cutoff subtract the patient's earliest available daily acoustic median from the current day. Keep the absolute value as well. For cold starts the baseline difference is zero by definition. Mark it as the first day. Compare sensitivity to the initial measurement using only baseline alternatives available at the cutoff.
- [ ] Compute trailing summaries over elapsed-day windows, for example the median of observed daily values in (d − 28, d]. Fit slopes of daily acoustic values against actual elapsed days, in feature units per day, only when at least two distinct valid days are available. Track window count, span, and days since previous observation. Leave undefined history missing, retain indicators, and fit any imputation only on the training fold. Avoid backward filling and centered windows.
- [ ] Verify chronology by truncating a training history at a cutoff and recomputing its features. They must match the features obtained for that cutoff from the full history. Keep future label construction separate and require a training origin's matched outcome to be available by any time-based training boundary.
- [ ] Compare correlated jitter and shimmer variants inside grouped training experiments. Review flagged extremes against raw rows before choosing transformations. Report the impact of sparse coverage on target availability and interpret forecasts as changes in interpolated scores.
""")

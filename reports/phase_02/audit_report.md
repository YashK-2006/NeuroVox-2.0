# Phase 2 · Voice biomarkers and motor severity

The official release contains **5,875 recordings from 42 patients**, matching both UCI cohort counts. The training partition contains **3,465 recordings from 25 patients on 582 patient-days**. Repeated takes vary appreciably within a day. A patient-day is the proposed unit for a prediction made after that day's recordings. [Dataset provenance](../../data/raw/provenance.json) · [Data dictionary](../../data/data_dictionary.md)

## Figure 1 · Split overview

![Patient and recording counts by partition](../figures/phase_02/01_split.png)

| Partition | Patients | Share of patients | Recordings | Share of recordings |
|---|---:|---:|---:|---:|
| Train | 25 | 59.52% | 3,465 | 58.98% |
| Test | 13 | 30.95% | 1,816 | 30.91% |
| Validation | 4 | 9.52% | 594 | 10.11% |

The bars count unique IDs and their assigned recordings. Assigning whole patients gives training 59.52% of patients and 58.98% of recordings because individuals contribute different numbers of takes. The seed-42 shuffle assigns all 42 IDs once and maps every row. Only these structural counts use test and validation. Preserve the manifest for Phase 3. [Patient assignments](../../split_manifest.csv) · [Counts and percentages](split_summary.csv)

## Figure 2 · Recording volume and coverage

![Training patients ordered by volume, with a mark for every observed day](../figures/phase_02/02_coverage.png)

Each mark is one observed elapsed day. Day *d* includes times from *d* up to but excluding *d* + 1. Six recordings from ID 42 have negative recruitment-relative time and fall on day −5. Their origin is undocumented. Retain them and record any choice about pre-recruitment history in Phase 3.

Individuals contribute 101–168 recordings (2.9–4.8% each) across 17–27 distinct days. ID 22 has the shortest first-to-last observed span at 153 days. Across 557 intervals between successive observed days, the median is 7 days. The longest is 32 days for ID 32, from day 59 to 91. A long follow-up span can still contain large gaps. Track the age of the latest observation and count eligible days in each history window. [Per-patient counts, span, and gaps](patient_coverage.csv) · [Day-level counts and gaps](recording_days.csv)

**Example selection.** Before inspecting voice or scores, rank training IDs by distinct days, then first-to-last integer-day span, then numeric ID, all ascending. Choose ranks 1, 13, and 25. IDs 32, 27, and 29 represent sparse, middle, and dense coverage within this training cohort. Figures 3 and 5 use daily medians and break connecting lines across gaps longer than 14 days.

## Recording quality and within-day variation

The 22 training columns contain 0 missing cells and 0 infinities. There are 0 extra exact full-row duplicates. 2,840 rows share one of 890 patient–timestamp combinations with another row. Timestamp collisions alone cannot establish whether two rows represent the same recording. The release contains precomputed measurements and gives no audio identifiers for resolving these collisions. [Column ranges and quality counts](column_quality.csv)

All 582 patient-days contain multiple takes (3–12 per day). Across those days the median within-day maximum minus minimum is 0.00395 for Jitter(%) on file scale, 0.02314 for Shimmer, and 4.814 dB for HNR. The largest same-day spread in interpolated motor score is 0.003 points. Retain raw takes and use a daily median for each measurement and score at an end-of-day cutoff. Keep take counts and dispersion for auditing day reliability. [Within-day range summaries for all measurements and both scores](within_day_ranges.csv)

## Figure 3 · Interpolated motor UPDRS

![Histogram of recording-level motor scores and three daily trajectories](../figures/phase_02/03_motor_updrs.png)

The histogram counts training recordings. The median score is 21.58 points (middle half 15.87–26.65). In the daily examples ID 27 rises from 7.34 to 12.00 points, while ID 32 falls from 16.49 to 7.92. UCI constructed both UPDRS columns by linear interpolation. The resulting smooth segments can span many recording days between clinical assessments. A 28-day change target will inherit that smoothing, limiting what can be inferred about day-to-day symptom fluctuations. [UCI variable descriptions](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

## Figure 4 · Distributions of all 16 precomputed acoustic measurements

![Cumulative distributions of all recordings and of one median per patient](../figures/phase_02/04_acoustics.png)

Read horizontally at 0.5 to find a median. Each blue curve weights recordings equally, and each orange step gives one patient's median equal weight. The jitter, shimmer, and NHR panels use logarithmic horizontal scales to show long upper tails. Jitter(%) has median 0.00497, 99th percentile 0.03737, and maximum 0.09999. Shimmer rises from a median of 0.03006 to 0.17517 at the 99th percentile. HNR has a longer lower tail, with a first percentile of 5.26 dB and a median of 21.66 dB.

Patient medians remove within-person dispersion as well as giving each person one observation. For HNR their middle half is 20.16–24.00 dB, compared with 18.99–24.13 dB for recordings. To isolate the effect of recording volume, give each patient's recordings a combined weight of one. The resulting recording medians are 0.00495 for Jitter(%), 0.02966 for Shimmer, and 21.69 dB for HNR. Unequal recording counts have little effect on the centers of these three features in this split.

The summary gives valid counts, missing or non-finite counts, minima, maxima, P1, quartiles, IQR, and P99 for every feature by family. Flag values outside the training quartiles by more than 1.5 IQRs for review. NHR has 277 flags and DFA has 3. A flag identifies a distribution tail. All values remain available, and any transformation requires evaluation within grouped training folds. [Acoustic summary](acoustic_summary.csv) · [Flagged recording numbers and values](acoustic_review_flags.csv) · [Patient medians](patient_acoustic_medians.csv)

## Figure 5 · Within-patient acoustic changes

![Observed daily jitter, shimmer and HNR alongside changes from first observed day](../figures/phase_02/05_acoustic_trends.png)

Both columns use the same three coverage-selected patients. The right column subtracts each person's first observed daily median in the original units. The table gives the daily minimum and maximum for each trajectory.

| Patient | Observed days | Jitter(%) · file scale | Shimmer · ratio | HNR · dB |
|---:|---:|---:|---:|---:|
| 32 | 17 | 0.002595–0.00503 | 0.01337–0.025425 | 20.106–25.919 |
| 27 | 23 | 0.00333–0.00638 | 0.016165–0.050875 | 21.609–28.937 |
| 29 | 27 | 0.002585–0.005285 | 0.02592–0.05389 | 21.868–25.457 |

Jitter fluctuates across observed days for all three patients. Shimmer for ID 27 ends 0.01949 below its first day, while ID 32 ends close to its starting value. ID 29 has the narrowest HNR range of these examples. The acoustic traces vary within patient even along smooth motor-score segments. These three selected histories describe co-movement only. Sparse sampling leaves intervening changes unknown, and an unusually high or low first day shifts every baseline-relative value. Compare absolute and baseline-relative measurements and retain baseline take count and dispersion.

## Figure 6 · Rank correlations among acoustic measurements

![Lower triangle of the Spearman correlation matrix over 25 training patient medians](../figures/phase_02/06_correlation.png)

Each patient contributes one median per feature across all their recordings. Spearman ρ is 1.000 for DDP versus RAP and 1.000 for DDA versus APQ3. The paired variants give identical patient rankings. HNR tends to be lower in patients with higher median Shimmer (ρ = -0.884). These between-patient associations use only 25 independent patient summaries and cannot establish whether one person's biomarkers track their motor progression. Compare redundant variants in later grouped experiments. Full-history patient medians here are descriptive and would leak future information as prediction-day inputs. [Full-precision matrix](acoustic_spearman.csv)

[Phase 3 target and feature checklist](phase_03_checklist.md)

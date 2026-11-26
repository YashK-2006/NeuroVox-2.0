# UCI Parkinsons Telemonitoring data dictionary

One row represents one home voice recording. The release contains 22 columns, including 16 precomputed acoustic measurements from sustained phonations. It supplies these measurements as numbers. The workflow reads them directly. Both clinical scores are linearly interpolated between assessments. A separate recording can therefore carry the same clinical label as another recording. The data file and current UCI variable list agree on the 22 columns. The archived names file has an inconsistent header count of 26. [UCI dataset and variable descriptions](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) · [Tsanas et al., original study](https://pubmed.ncbi.nlm.nih.gov/19932995/)

| Column | Role | Meaning and scale |
|---|---|---|
| subject# | Group key | Integer patient identifier. Use for splitting, history lookup, and auditing. |
| age | Demographic | Patient age in years. |
| sex | Demographic | UCI coding of sex, 0 male and 1 female. |
| test_time | Time key | Fractional days relative to recruitment. The workflow retains the original value and uses floor(test_time) to bin into half-open elapsed days. Negative values precede day zero on this time axis. |
| motor_UPDRS | Outcome | Interpolated motor component of the Unified Parkinson’s Disease Rating Scale, in points. Higher values indicate greater motor impairment. |
| total_UPDRS | Clinical label | Interpolated total UPDRS, in points. Excluded from voice predictors. |
| Jitter(%) | Acoustic · jitter | Local cycle-to-cycle period variation relative to mean period. Stored numeric scale retained. |
| Jitter(Abs) | Acoustic · jitter | Absolute difference in duration between adjacent periods. Original file scale retained. |
| Jitter:RAP | Acoustic · jitter | Relative average perturbation over three periods, normalized by mean period. |
| Jitter:PPQ5 | Acoustic · jitter | Five-period perturbation quotient relative to mean period. |
| Jitter:DDP | Acoustic · jitter | Differences between successive period differences, normalized by mean period. |
| Shimmer | Acoustic · shimmer | Local cycle-to-cycle amplitude variation relative to mean amplitude, a ratio. |
| Shimmer(dB) | Acoustic · shimmer | Local amplitude variation expressed in decibels. |
| Shimmer:APQ3 | Acoustic · shimmer | Three-cycle amplitude perturbation quotient, a ratio. |
| Shimmer:APQ5 | Acoustic · shimmer | Five-cycle amplitude perturbation quotient, a ratio. |
| Shimmer:APQ11 | Acoustic · shimmer | Eleven-cycle amplitude perturbation quotient, a ratio. |
| Shimmer:DDA | Acoustic · shimmer | Differences between successive amplitude differences relative to mean amplitude. |
| NHR | Acoustic · noise | Noise-to-harmonics ratio, linear scale. |
| HNR | Acoustic · harmonics | Harmonics-to-noise ratio, conventionally expressed in dB. |
| RPDE | Acoustic · complexity | Recurrence period density entropy, an index of signal periodicity and complexity. |
| DFA | Acoustic · scaling | Detrended fluctuation analysis, a measure of fractal scaling in the signal. |
| PPE | Acoustic · pitch | Pitch period entropy, an index of irregularity in pitch periods. |

The numerical summaries preserve the scale in the CSV. UCI leaves the units field empty for jitter. The original paper describes local jitter as a percentage and absolute jitter in microseconds. Praat defines the latter in seconds. The release does not specify its serialization conversion, so the axes for these two columns explicitly say “file scale.” No percent or microsecond conversion is applied. [Original study, Table 1](https://www.cabdyn.ox.ac.uk/complexity_PDFs/Network%20Journal%20Club%20PDFs/athanasios.pdf) · [Praat jitter definitions](https://www.fon.hum.uva.nl/praat/manual/Voice_2__Jitter.html) · [Praat harmonicity units](https://www.fon.hum.uva.nl/praat/manual/Harmonicity.html)

## Phase 3 patient-day columns

The [feature registry](processed/phase_03/features_registry.csv) lists each predictor, its group, its definition and the information window. Voice values and within-day spreads inherit the scales above. Slopes have the corresponding acoustic units per elapsed day. Read generated Phase 3 CSVs with `skiprows=1` to skip the metadata line.

| Column or suffix | Meaning |
|---|---|
| subject#, day | Patient ID and floor of test_time. The cutoff is the end of that elapsed day. |
| Acoustic column with original name, __iqr, n_takes | Median across that day's takes, within-day interquartile range, and count of all contributing recordings. |
| days_since_recruitment, first_test_time, last_test_time | Median, earliest and latest fractional recruitment-relative days in the group. |
| source_record_numbers, pre_recruitment | Space-separated one-based recording numbers excluding the raw header, and a negative elapsed-day flag. |
| __baseline_delta | Current daily value minus the median across the first three observed daily values. Missing until baseline is available. |
| __median_7d, __median_14d, __median_28d, observed_days_*d | Median of daily medians and count of observed days in the trailing window, including the origin and excluding its lower boundary. |
| __slope_28d | OLS slope on integer elapsed days within the trailing window. Requires at least three valid days. |
| history_days_observed, first_day, days_since_previous | Cumulative observed-day count, first-day indicator, and elapsed gap since the previous day with recordings. Audit only. |
| motor_UPDRS, within_day_motor_range | T1 daily median interpolated motor score and within-day maximum minus minimum, in points. |
| follow_up_day, actual_horizon_days, future_motor_UPDRS, change_motor_UPDRS | Selected same-patient follow-up, elapsed days, its daily motor score, and the future-minus-current T2 label. |
| match_status | matched, insufficient_followup (last observation before the lower bound), or sampling_gap (later observation beyond the window). |
| is_candidate_anchor_day, follow_up_is_candidate_anchor_day | Retrospective boundary or slope-break indicators for origin and selected follow-up. Audit fields only. |
| last_candidate_anchor_day, last_candidate_motor_UPDRS, days_since_last_candidate | Most recent retrospective candidate at or before the origin, its interpolated score, and elapsed time. Descriptive fields only. |
| is_anchor_day, follow_up_is_anchor_day | Nullable flags for independently verified clinic assessments. Blank means visit status is unknown. |
| last_anchor_day, last_anchor_motor_UPDRS, days_since_last_anchor, last_two_anchor_slope | Most recent confirmed, available visit date and score, time since that visit, and change per day across the two most recent confirmed visits. All are unavailable in the released data. |

For sensitivity exports, earlier_day and later_day bound the interval. Motor-score columns are endpoint medians and predictor columns come from the later endpoint. Candidate and verified cohorts are published separately. [Run provenance and configuration](../reports/phase_03/artifacts.json)

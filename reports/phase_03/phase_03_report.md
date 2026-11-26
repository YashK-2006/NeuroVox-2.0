# Phase 3 · Current severity and 28-day change

| partition | patients | days | matched | end | gap | candidates | confirmed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 25 | 582 | 446 | 88 | 48 | 74 | 0 |
| test | 13 | 307 | 235 | 48 | 24 | 39 | 0 |
| validation | 4 | 101 | 81 | 15 | 5 | 11 | 0 |

The last two columns count retrospective candidate days and independently confirmed visits. End means fewer than 24 days of further follow-up. Gap means there was later follow-up but no observed day in the eligible window. Every unmatched day remains available for T1. The maximum training within-day motor difference was 0.003 points. [Partition counts](partition_counts.csv) · [Patient-day construction and decisions](../../docs/phase_03_design.md)

## Training target distributions

![T1 and T2 distributions](../figures/phase_03/01_targets.png)

The bars give each eligible patient-day one vote. Current severity has a median of 21.53 points. Matched changes have a median of 0.44, with the middle half between -0.62 and 1.23 points. Predicting zero change on every matched training row gives MAE **1.3224 points**. This arithmetic reference describes the task scale. It uses only matched training labels.

| target | n | mean | sd | min | p05 | q1 | median | q3 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| motor_UPDRS | 582 | 20.8668 | 7.5656 | 5.0378 | 7.35 | 15.7032 | 21.5275 | 26.6215 | 32.0052 | 39.511 |
| change_motor_UPDRS | 446 | 0.1748 | 1.7361 | -5.1065 | -3.159 | -0.616 | 0.441 | 1.233 | 2.1937 | 5.057 |

![Follow-up horizon histogram](../figures/phase_03/02_horizons.png)

308 of 446 matched training origins land exactly 28 days ahead. The remaining matches span the permitted tolerance. Preserve actual horizon in later error analyses because the same daily slope produces different amounts of change at different horizons. [Horizon counts](train_horizons.csv)

## Candidate visits and sensitivity sets

![Training trajectory with candidate anchors](../figures/phase_03/03_timeline.png)

The middle-coverage Phase 2 example, patient 27, has 23 daily medians and candidates on days 7, 108, 182. The dotted lines show the protocol schedule. Only the home recording dates and released labels are observed. Every patient's actual assessment-day identification remains ambiguous. The detector found no bend for patient 30. The following patients have at least one candidate outside the schedule tolerance of ±14 days: 11, 18, 19, 22, 27, 29, 31, 33, 39. [All patient counts and ambiguity reasons](train_anchor_by_patient.csv) · [Candidate locations and signed schedule offsets](train_anchor_candidates.csv)

Across training patients there are 74 candidate-day nowcasts and 49 consecutive-candidate changes. The latter use the later day's voice measurements and trailing history, so they describe change that has already elapsed. There are 0 verifiable real-visit nowcasts and 0 verifiable consecutive real-visit changes. Both verified cohort files carry their schemas. [Candidate nowcasts](candidate_nowcast.csv) · [Candidate changes](candidate_consecutive_changes.csv) · [Verified nowcasts](verified_nowcast.csv) · [Verified changes](verified_consecutive_changes.csv)

## Missing history and redundant measurements

| group | features | cells | missing_cells | days_with_missing | missing_pct |
| --- | --- | --- | --- | --- | --- |
| static | 2 | 1164 | 0 | 0 | 0.0 |
| time | 1 | 582 | 0 | 0 | 0.0 |
| voice_today | 33 | 19206 | 0 | 0 | 0.0 |
| voice_history | 83 | 48306 | 2016 | 76 | 4.173 |
| clinical_history | 3 | 1746 | 1746 | 582 | 100.0 |

Baseline deviations become available on the third observed day. A 28-day slope requires three valid days in that window. Clinical-history features require independently documented assessments. The blank cells preserve these distinctions for later grouped experiments. [Registry](../../data/processed/phase_03/features_registry.csv)

| measure | reference | unit | n | exact_3x | max_abs_residual |
| --- | --- | --- | --- | --- | --- |
| Jitter:DDP | Jitter:RAP | recording | 3465 | 1153 | 0.00001 |
| Jitter:DDP | Jitter:RAP | patient_day | 582 | 175 | 0.00001 |
| Shimmer:DDA | Shimmer:APQ3 | recording | 3465 | 1199 | 0.00001 |
| Shimmer:DDA | Shimmer:APQ3 | patient_day | 582 | 197 | 0.00001 |

The residual is the absolute difference from three times the reference on the released numeric scale. Rounding leaves small discrepancies. All variants remain available. [Exact decimal checks](train_acoustic_identities.csv)

## Limitations

The study collected clinic scores at baseline and approximately three and six months. Under that schedule a 28-day pair cannot span two real visits. The matched training rows contain 0 pairs with two candidate endpoints and zero pairs with two **verified** real endpoints. Individual clinic encounter records were not released, so the true visit status of a given recording day cannot be certified. T2 tests whether voice predicts change along the interpolated slope between real assessments. An interval crossing a bend combines portions of two slopes. These data cannot validate daily symptom fluctuations or month-ahead change measured directly at two clinic visits. [Study protocol](https://www.cabdyn.ox.ac.uk/complexity_PDFs/Network%20Journal%20Club%20PDFs/athanasios.pdf) · [UCI release](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

Slope-change detection uses the completed label trajectory. First and last recording days can also miss visits. Candidate annotations and their histories are retrospective audit fields. Including them as inputs would compromise the prediction cutoff. Both UPDRS columns and all candidate-derived fields are excluded from voice predictors. Confirmed clinical values remain unavailable. Follow-up gaps and repeated outcomes within patients also limit interpretation of the pooled distributions.

## Verification and handoff

The perturbation suite checked every registered feature at 50 seeded training cutoffs per scenario, including rerunning the detector. The suite compared every training target to exhaustive matching, reconciled all partitions with Phase 2, and replaced held-out measurements in a temporary raw file. [Test results](verification.json) · [Artifact checksums](artifacts.json) · [Phase 4 checklist](phase_04_checklist.md)

<!-- run-provenance {"config":{"backend":"Agg","baseline_before_ready":"missing","baseline_days":3,"bend_threshold":0.001,"confirmed_clinic_records":"unavailable","cutoff":"end of observed day","daily_voice":"median","elapsed_day":"floor(test_time)","example_rule":"Phase 2 middle coverage rank","fit_models":false,"horizon":28,"imputation":false,"min_valid_days_per_slope":3,"nominal_visit_days":[0,90,180],"percentiles":[0,0.05,0.25,0.5,0.75,0.95,1],"quantiles":"linear","random_cutoffs_per_training_patient":2,"scaling":false,"schedule_tolerance":14,"sd_ddof":1,"seed":42,"tie":"earlier","time_feature":"median(test_time)","tolerance":4,"trailing_interval":"(t-w,t]","windows":[7,14,28],"within_day_spread":"linear Q75-Q25"},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","git_revision":"refs/tags/phase-03^{commit}","libraries":{"Pillow":"13.0.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1"},"manifest_sha256":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d","python":"3.12.16"} -->

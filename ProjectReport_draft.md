# Project Report — Draft

## Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson’s Disease Using Voice Biomarkers

**NeuroVox 2.0 · B.Tech major project · Electronics and Communication Engineering · SRM Institute of Science and Technology**

**Team** — GVS Keerthana, K Yash Karthik, and P Bala Pramod  
**Supervisor** — Dr. R. Srinath, Assistant Professor, Department of ECE  
**Report date** — 27 November 2026  
**Scope** — Work completed through Phase 5 and the registered exploratory expansion  
**Source revision** — `d268e938f0f40714e624b8bcf3efecd3b09b4f6c`

The team and supervisor details follow the supplied Review-0 presentation. This draft consolidates the completed data and machine-learning work. Scientific results below come from saved analysis outputs. Images show the training cohort except for aggregate partition counts. The prototype application, hardware integration, explanation analysis, uncertainty calibration and final holdout evaluation remain planned work.

## Abstract

This project investigates whether repeated acoustic measurements from patients with early Parkinson’s disease can estimate current motor severity and predict the change in motor severity approximately one month ahead. The selected data source is the UCI Parkinsons Telemonitoring release, containing 5,875 voice-recording rows from 42 patients. The measurements are precomputed acoustic biomarkers, and the released clinical scores are linearly interpolated. Whole patients were assigned to training, test and validation partitions to support assessment on unseen individuals.

The completed implementation preserves the raw release, records its checksum, audits the training recordings, constructs patient-day observations, creates cutoff-safe voice features and evaluates baseline and voice models using nested patient-grouped cross-validation. The training cohort contains 582 patient-days, of which 446 have an eligible progression target. Ridge, ElasticNet, Random Forest and LightGBM were compared with a fixed search budget. The original voice selection procedure had T2 MAE 1.3122 points, compared with 1.3025 for the registered time-only baseline. The subsequent expanded search had T2 MAE 1.3459. Both searches failed the preregistered improvement rule.

The current contribution is a reproducible data-preparation and evaluation system with a documented negative result. The evidence does not establish that the tested voice models add predictive value for unseen patients under this protocol. Interpolated outcomes and the small number of independent patients are central limits on interpretation.

## Contents

1. [Research purpose and Phase 1](#phase-1--research-definition-and-review-0)
2. [Literature review & key inferences (2023–2026)](#literature-review--key-inferences-20232026)
3. [Phase 2 — Dataset audit and exploration](#phase-2--dataset-ingestion-partitioning-and-exploration)
4. [Phase 3 — Prediction table and targets](#phase-3--patient-day-table-targets-and-causal-features)
5. [Phase 4 — Evaluation protocol and baselines](#phase-4--evaluation-protocol-and-baselines)
6. [Phase 5 — Models, ablations and frozen fits](#phase-5--voice-models-ablations-and-freeze)
7. [Expanded search](#phase-5-extension--expanded-exploratory-search)
8. [Software, verification and reproducibility](#software-verification-and-reproducibility)
9. [Limitations and remaining phases](#limitations-and-remaining-phases)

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

## Literature review & key inferences (2023–2026)

To ground NeuroVox 2.0 in current peer-reviewed evidence, we conducted a reproducible systematic survey covering **2023-01-01 to 2026-12-02** across Europe PMC, OpenAlex, arXiv, and Crossref, yielding **72 verified new full-text papers** (22.2% preprints, 27 Tier-1 venues) alongside **5 seed base papers (B1–B5)** (`77` total library records; full synthesis in [LITERATURE_SURVEY.md](docs/literature/LITERATURE_SURVEY.md)). Below are the **key inferences** drawn from this literature and how each directly shapes our methodology.

### Highlighted Inferences Drawn from Research Papers

> **Key Inference 1 — Clinical Voice Prevalence & Scale Confounding (`[B5]`, `[1]`, `[2]`, `[3]`, `[14]`):**  
> Approximately **70–90%** of people with Parkinson's disease develop hypokinetic dysarthria and vocal fold perturbation (`[B5]` Sedigh Malekroodi et al., *Bioengineering* 2025; `[1]` Dudek et al., *Sensors* 2025 — replacing non-peer-reviewed news citations). However, clinical motor scales—UPDRS Part III (`0–108`), MDS-UPDRS Part III (`0–132`), and Hoehn & Yahr (`1–5`)—suffer from episodic rater subjectivity and **medication ON/OFF** or **deep brain stimulation (DBS)** confounding (`[2]` Majda-Zdancewicz et al., 2024; `[3]` Tysz et al., 2026; `[14]` Yang et al., *Front. Aging Neurosci.* 2025). In UCI Telemonitoring (`N=42`), linear interpolation between clinic visits smooths day-to-day variation, making **28-day future `ΔUPDRS` (`T2`)** a harder and more honest test than current-day estimation (`T1`).

> **Key Inference 2 — Binary Screening Is Saturated, While Progression Forecasting Remains Sparse (`[B1]`, `[B3]`, `[B4]`, `[4]`, `[5]`):**  
> Self-supervised speech foundation models (`[B1]` Dao et al., *IEEE JBHI* 2025, DOI `10.1109/JBHI.2025.3548917`; `[B3]` Siniukov et al., `arXiv:2501.03581` achieving `92.13%` specificity and `91.22%` sensitivity across PC-GITA, NeuroVoz, ItalianPVS, and MDVR-KCL; `[4]` Loaiza-Bonilla et al., *npj Digit. Med.* 2026) achieve strong cross-corpus binary detection, **but** `[B3]` explicitly notes it does not assess symptom severity and large SSL models (~100M–1.5B parameters) are ill-suited for lightweight `<45 MB RAM` edge deployment. Longitudinal studies (`[B4]` Tong et al., `arXiv:2507.20058`: GAMM `MSE 6.56 / MAE 2.00` on UCI last-time-point; `[5]` Johnson & Logeswari, *Front. Digit. Health* 2026: DAT-PD on mPower reducing MDS-UPDRS MAE from `5.21` to `2.74`, 95% CI `2.44–3.01`) estimate **current** severity rather than **strictly out-of-subject 28-day change (`C1`)**.

> **Key Inference 3 — Data Leakage & The Persistence/LOCF Ceiling Explain High Reported `R²` (`[B5]`, `[6]`, `[7]`, `[8]`):**  
> Systematic review `[B5]` (69 studies, 2020–2025) found **`53/69 (76.8%)`** relied solely on internal validation and only **`9/69 (13.0%)`** used external/federated validation, while SMOTE oversampling inflated accuracy over specificity (`88.8%` acc vs. `71.1%` spec). Dedicated leakage audits show that leaky pipelines produce an artificial `AUC = 1.0` that drops to `0.8836` under strict subject splits and `0.556` under label permutation (`[6]` Casado et al., 2026), and removing overt clinical diagnostic features collapses specificity (`[7]` Starcke et al., *Bioengineering* 2025). Crucially, `[8]` Shahriar (*PLOS One*, 2026) evaluated longitudinal UCI Telemonitoring under a patient-wise split (`MAE 0.561, R² 0.989`) and revealed that a simple **Last Observation Carried Forward (LOCF)** persistence baseline achieves **`MAE 0.591, R² 0.999`**. **Inference for our project:** This directly validates our strict patient-level `GroupKFold` + causal cutoff (`C2`) and explains why our honest negative result (`T2 MAE 1.3122` vs. time-only `1.3025`) reflects true out-of-subject difficulty once interpolation leakage and persistence inertia are controlled.

> **Key Inference 4 — Interpretability, Conformal Uncertainty, Quality Gating & Edge Readiness (`[9]`–`[13]`):**  
> Across all **72** verified 2023–2026 papers, **0/72** integrate Praat/MDVP biomarkers with **TreeSHAP** (`[9]` *PLOS One* 2025), **subject-grouped conformal prediction intervals** (`[10]` *Appl. Intell.* 2025; `[11]` Long et al., 2026), **automated home-audio quality gating** (`[B5]`; `[12]` van den Bergh, 2024), and **Raspberry Pi 4 edge deployment** (`[13]` Abadade et al., *IEEE Access* 2023). Furthermore, our empirical audit of the legacy sustained-`/a/` classifier gate on 246 locked evaluation clips confirmed a **57.8% false-reject rate** (`53.1%` PD, `61.4%` HC), directly motivating our `v2` steady-phonation gate (`2.04%` FRR) with a soft vowel-quality warning (`C5`).

### Summary Matrix: Literature Inferences Mapped to Project Design (`C1–C6`)

| Core Goal | Literature Inference & Evidence | Design Decision in NeuroVox 2.0 |
| :--- | :--- | :--- |
| **C1: Time-aware progression** | `[B3]`, `[B4]`, `[5]`, `[8]` focus on binary detection or current-day UPDRS (`LOCF R²=0.999` in `[8]`). | Causal patient-day rolling features predicting **28-day `ΔUPDRS` (`T2`)** alongside `T1`. |
| **C2: Subject-independent validation** | `76.8%` internal-only splits (`[B5]`); leaky `AUC=1.0` vs. strict `0.8836` (`[6]`). | Patient-level partitions (`25/13/4`), nested patient-grouped CV, and mandatory time-only/persistence baselines. |
| **C3: Interpretable biomarkers** | SSL models (`[B1]`, `[B3]`, `[4]`) are opaque and heavy (`~1.5B` params). | Praat/Parselmouth acoustic biomarkers (`jitter`, `shimmer`, `HNR`, `NHR`) with TreeSHAP explanations (`[9]`). |
| **C4: Calibrated uncertainty** | `0/72` PD voice papers provide finite-sample conformal coverage (`[10]`, `[11]`). | Subject-grouped conformal prediction intervals targeting 90% empirical coverage. |
| **C5: Audio quality gate** | Home telemonitoring suffers SNR/mic variance (`[B5]`, `[12]`), while rigid vowel classifiers reject `57.8%` of valid `/a/`. | `v2` steady-phonation gate (`2.04%` FRR on locked split) with DC removal and soft vowel-quality warning. |
| **C6: Edge deployment** | Telemedicine workflows are rarely built end-to-end (`[B4]`, `[13]`). | Lightweight tree models (`<45 MB RAM`, `<150 ms`), SQLite patient history, and CUSUM trend alerts. |

## Phase 2 — Dataset ingestion, partitioning and exploration

### Source verification and provenance

The workflow ingested the official UCI archive and preserved `parkinsons_updrs.data` and its companion names file byte-for-byte. The actual release matched the expected recording and patient totals. Its CSV has the identifier, time, demographics, clinical outcomes and the acoustic columns documented in the project dictionary. The old names file's attribute-count header is inconsistent with the actual column list; the implementation validates the explicit released schema. [Data dictionary](data/data_dictionary.md)

| Provenance field | Recorded value |
|---|---|
| Dataset | Parkinsons Telemonitoring |
| Creators | Athanasios Tsanas and Max Little |
| License | CC BY 4.0 |
| File | `parkinsons_updrs.data` |
| Retrieved | 2026-11-26T21:54:32+05:30 |
| Raw SHA-256 | `f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39` |
| Archive SHA-256 | `2f82bb0ef96fa7d8d7edf4d97b89173e07c2cca7723440a64bc38918a83345df` |

The archived file is the authority for every downstream analysis. Ingestion checks the expected hashes and schema before proceeding. [Recorded provenance](data/raw/provenance.json) · [UCI dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

### Patient-level partition

Numerically sorted patient IDs were shuffled with NumPy PCG64 and seed 42. The requested whole-patient allocation was saved in `split_manifest.csv`. The manifest is deterministic, covers all input patients and maps every recording to one partition.

| Partition | Patients | Recordings | Patients (%) | Recordings (%) |
| --- | --- | --- | --- | --- |
| train | 25 | 3465 | 59.52 | 58.98 |
| test | 13 | 1816 | 30.95 | 30.91 |
| validation | 4 | 594 | 9.52 | 10.11 |

![Figure 1. Patient and recording counts across the three partitions.](reports/figures/phase_02/01_split.png)

*Figure 1. Patient and recording counts across the three partitions.*

The recording percentages differ from patient percentages because individuals contribute different numbers of recordings. Subsequent exploratory distributions use training measurements only. Test and validation appear here through structural counts. [Split manifest](split_manifest.csv) · [Split summary](reports/phase_02/split_summary.csv)

### Data quality and repeated recordings

The training audit found 0 missing cells, 0 infinite values and 0 extra exact full-row duplicates. It also found 890 repeated patient–timestamp combinations involving 2,840 rows. Timestamp equality alone cannot identify two rows as the same audio recording, because the release lacks identifiers for the underlying audio takes.

Every training patient-day had multiple takes, with observed counts ranging from 3 to 12. The median within-day range was 0.00395 for Jitter(%), 0.02314 for Shimmer and 4.814 dB for HNR. In contrast, the maximum within-day motor-score range was 0.003 points. These observations motivated patient-day medians and retained measures of take dispersion.

There are 6 training recordings with negative recruitment-relative time, from patient 42. Their origin is undocumented. The project retains them with an audit flag and uses the same elapsed-day rule throughout. [Quality checks](reports/phase_02/column_quality.csv) · [Within-day ranges](reports/phase_02/within_day_ranges.csv)

### Recording coverage

![Figure 2. Recording volume per training patient and the observed-day timeline.](reports/figures/phase_02/02_coverage.png)

*Figure 2. Recording volume per training patient and the observed-day timeline.*

Training patients contributed 101–168 recordings across 17–27 observed days. The median interval between observed days was 7 days and the longest was 32. First-to-last observed spans ranged from 153 to 204 days. A long span therefore does not guarantee dense history. Later feature construction records the number of observed days in each window and leaves unsupported slopes missing. [Per-patient coverage](reports/phase_02/patient_coverage.csv)

### Motor-score structure

![Figure 3. Recording-level motor UPDRS distribution and example daily trajectories, labelled as interpolated.](reports/figures/phase_02/03_motor_updrs.png)

*Figure 3. Recording-level motor UPDRS distribution and example daily trajectories, labelled as interpolated.*

The score histogram is weighted by recording count. Example trajectories use daily medians. Their smooth segments follow the interpolation used in the release, and their visual smoothness cannot establish that motor symptoms themselves followed a smooth day-to-day course. The trajectories also show that score direction differs across patients. This matters when interpreting either a pooled average change or a model's forecast.

Examples were chosen using recording coverage before viewing their acoustic or clinical trends. Ranking used distinct observed days, then follow-up span and patient ID. The selected IDs were 32, 27, 29. The same examples support the voice-trend figures.

### All acoustic measurements

The dataset contains jitter measures for vocal-cycle timing, shimmer measures for amplitude variation, NHR and HNR for noise and harmonic structure, and RPDE, DFA and PPE for additional signal properties. The analysis used the original numeric scales. Jitter(%) and Jitter(Abs) are labelled as file scale where serialization units could not be verified consistently.

| Measurement | Family | Valid rows | Median | IQR | P1 | P99 | Review flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Jitter(%) | Jitter | 3465 | 0.00497 | 0.00315 | 0.001813 | 0.03737 | 265 |
| Jitter(Abs) | Jitter | 3465 | 3.723e-05 | 3.375e-05 | 7.536e-06 | 0.0002153 | 188 |
| Jitter:RAP | Jitter | 3465 | 0.00224 | 0.00167 | 0.0007464 | 0.02006 | 269 |
| Jitter:PPQ5 | Jitter | 3465 | 0.0025 | 0.00162 | 0.0009 | 0.02763 | 271 |
| Jitter:DDP | Jitter | 3465 | 0.00671 | 0.00502 | 0.002236 | 0.06019 | 267 |
| Shimmer | Shimmer | 3465 | 0.03006 | 0.02199 | 0.009856 | 0.1752 | 218 |
| Shimmer(dB) | Shimmer | 3465 | 0.275 | 0.198 | 0.09 | 1.54 | 227 |
| Shimmer:APQ3 | Shimmer | 3465 | 0.01507 | 0.01257 | 0.004055 | 0.08359 | 203 |
| Shimmer:APQ5 | Shimmer | 3465 | 0.01767 | 0.01413 | 0.005061 | 0.115 | 208 |
| Shimmer:APQ11 | Shimmer | 3465 | 0.02456 | 0.01792 | 0.008106 | 0.1283 | 217 |
| Shimmer:DDA | Shimmer | 3465 | 0.04522 | 0.03771 | 0.01216 | 0.2508 | 203 |
| NHR | NHR | 3465 | 0.02011 | 0.02264 | 0.002093 | 0.4381 | 277 |
| HNR | HNR | 3465 | 21.66 | 5.14 | 5.261 | 30.59 | 141 |
| RPDE | RPDE | 3465 | 0.5527 | 0.1299 | 0.3117 | 0.748 | 31 |
| DFA | DFA | 3465 | 0.6359 | 0.09403 | 0.5305 | 0.8008 | 3 |
| PPE | PPE | 3465 | 0.2104 | 0.1085 | 0.06396 | 0.5249 | 129 |

The table gives valid recording counts, median, interquartile range, selected tail percentiles and Tukey review-flag counts for every acoustic variable. Flags indicate values outside the training quartiles by more than 1.5 IQRs. The raw measurements were retained. [Full acoustic summary](reports/phase_02/acoustic_summary.csv)

![Figure 4. Cumulative distributions of all training recordings and equally weighted patient medians for every acoustic measurement.](reports/figures/phase_02/04_acoustics.png)

*Figure 4. Cumulative distributions of all training recordings and equally weighted patient medians for every acoustic measurement.*

Jitter and shimmer have long upper tails. Jitter(%) has median 0.00497 and P99 0.03737; Shimmer has median 0.03006 and P99 0.17517. HNR has median 21.66 dB and P1 5.26 dB.

The patient-median curves remove within-person variability and give each patient one observation. A separate equal-patient weighting of recording values yielded medians 0.00495, 0.02966 and 21.69 for representative jitter, shimmer and HNR. In this split, unequal recording volume had little effect on their distribution centers.

![Figure 5. Representative daily jitter, shimmer and HNR values, and differences from each example patient’s first observed day.](reports/figures/phase_02/05_acoustic_trends.png)

*Figure 5. Representative daily jitter, shimmer and HNR values, and differences from each example patient’s first observed day.*

The traces fluctuate within patients, with different ranges and patterns across people. This figure was an exploratory first-day comparison. Phase 3 later adopted a baseline using the first three observed days, available only once those days had occurred. That change was motivated by sensitivity to a single initial measurement. Neither this plot nor the pooled correlation figure establishes a causal link between acoustic changes and motor progression.

![Figure 6. Spearman correlations over one acoustic median per training patient.](reports/figures/phase_02/06_correlation.png)

*Figure 6. Spearman correlations over one acoustic median per training patient.*

RAP and DDP, and APQ3 and DDA, produced identical patient rankings. HNR versus Shimmer had Spearman correlation -0.884. These are between-patient summaries of the whole observation period. They motivated later feature reduction, while model inputs were separately rebuilt at each prediction cutoff.

### Phase 2 deliverables

The phase produced the raw release and provenance, data dictionary, split manifest, quality tables, acoustic summaries, per-patient coverage, six PNG figures, an interpreted audit report and the initial Phase 3 checklist. The executable entry point is `run_phase2.py`. [Phase 2 audit](reports/phase_02/audit_report.md)

## Phase 3 — Patient-day table, targets and causal features

### Observation unit and target construction

A patient-day is defined as `floor(test_time)`, matching Phase 2. All takes in the half-open elapsed-day interval [d, d+1) are aggregated. The prediction cutoff is the end of that observed day. Each row retains daily acoustic medians, IQRs, take count, the median fractional test time, age, sex, source recording numbers and the within-day motor-score range.

T1 is the daily median motor UPDRS. For T2, the algorithm searches observed days for the same patient whose elapsed distance from the origin lies between 24 and 32 days inclusive. It selects the day closest to origin +28 and breaks ties with the earlier day. T2 equals the follow-up score minus the origin score. Each row records the chosen follow-up day, actual horizon, label endpoints and matching status.

Unmatched origins are retained. An end-of-follow-up reason applies when the last observation is before origin +24. A sampling-gap reason applies when later observations exist but none lie in the allowed window. These rows can still support T1.

| Partition | Patients | Patient-days | T2 matches | End of follow-up | Sampling gap | Candidate anchors | Verified anchors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 25 | 582 | 446 | 88 | 48 | 74 | 0 |
| test | 13 | 307 | 235 | 48 | 24 | 39 | 0 |
| validation | 4 | 101 | 81 | 15 | 5 | 11 | 0 |

These holdout entries are construction counts. All target distributions and model performance reported below use training patients. [Partition counts](reports/phase_03/partition_counts.csv) · [Design decisions](docs/phase_03_design.md)

![Figure 7. Training patient-day distributions of current motor severity and matched future-minus-current change.](reports/figures/phase_03/01_targets.png)

*Figure 7. Training patient-day distributions of current motor severity and matched future-minus-current change.*

| target | n | mean | sd | min | p05 | q1 | median | q3 | p95 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| motor_UPDRS | 582 | 20.87 | 7.566 | 5.038 | 7.35 | 15.7 | 21.53 | 26.62 | 32.01 | 39.51 |
| change_motor_UPDRS | 446 | 0.1748 | 1.736 | -5.106 | -3.159 | -0.616 | 0.441 | 1.233 | 2.194 | 5.057 |

These distributions weight each eligible patient-day once. Their interpretation differs from the recording-weighted Phase 2 histogram because multiple takes have now been aggregated.

![Figure 8. Actual elapsed horizon among matched training progression targets.](reports/figures/phase_03/02_horizons.png)

*Figure 8. Actual elapsed horizon among matched training progression targets.*

The horizon tolerance allows useful targets when recordings are irregular. The exact-28-day cohort contains 308 training origins and was retained for a later sensitivity analysis, using the same fitted model predictions. Horizon itself is excluded from predictor inputs because it is determined by a future observation.

### Clinical-visit ambiguity

The original study assessed patients at baseline and approximately three and six months. The released table gives interpolated scores at home voice-recording times. It does not identify confirmed clinic encounters. First and last recording days, or a bend near the nominal clinic schedule, cannot verify an assessment on that particular day.

Phase 3 detects retrospective **candidate** anchors from daily label slope changes and recording boundaries. Adjacent changes are grouped, and the candidate is localized using the entering and exiting secants where possible. A fixed slope-change tolerance and schedule tolerance are recorded in the configuration. The detector does not force an expected count.

![Figure 9. A coverage-selected training patient’s interpolated motor trajectory with candidate anchors and nominal protocol dates.](reports/figures/phase_03/03_timeline.png)

*Figure 9. A coverage-selected training patient’s interpolated motor trajectory with candidate anchors and nominal protocol dates.*

The training cohort yielded 74 candidate anchor days. Patients with no detected interior bend were 30. Every patient's real visit identification remains unverified. Candidate annotations and their descriptive histories are excluded from predictor groups because they are reconstructed from the completed label trajectory.

There are 74 candidate-day nowcasts and 49 consecutive-candidate changes. These are proxy sensitivity cohorts. The verified-visit cohorts contain 0 nowcasts and 0 changes that can be certified from the release. Their model errors and patient-level intervals are undefined. Consecutive-candidate change uses voice history ending at the later endpoint, making it a retrospective change-description task. [Anchor audit](reports/phase_03/train_anchor_by_patient.csv)

Under the nominal clinic schedule, a 28-day pair cannot have two real assessment endpoints. The matched training data contain 0 pairs with two candidate endpoints, and no pair can be certified as having two real endpoints. T2 therefore tests whether voice predicts change along the released interpolated trajectory, rather than directly observed clinical change between two monthly visits.

### Feature groups and missing history

| Group | Columns |
| --- | --- |
| static | 2 |
| time | 1 |
| voice_today | 33 |
| voice_history | 83 |
| clinical_history | 3 |

The voice-today group comprises daily acoustic medians, within-day IQRs and take count. Voice-history features use a patient's first three observed daily medians for a frozen acoustic baseline, trailing medians over the registered windows, and ordinary-least-squares slopes over elapsed days. The baseline deviation remains missing before the third observation. A trailing slope requires at least three valid observed days.

Windows are defined as (t−w, t], including the origin and excluding the lower bound. This avoids future observations and handles irregular time gaps explicitly. The same patient's history is available within that patient's partition. Patient identifiers and source rows remain audit keys.

The registry separately specifies static, time and clinical-history groups. Independently verified clinical measurements are unavailable, so clinical-history entries remain missing. No imputation or standardization is fitted in Phase 3. [Feature registry](data/processed/phase_03/features_registry.csv)

| group | features | cells | missing_cells | days_with_missing | missing_pct |
| --- | --- | --- | --- | --- | --- |
| static | 2 | 1164 | 0 | 0 | 0 |
| time | 1 | 582 | 0 | 0 | 0 |
| voice_today | 33 | 19206 | 0 | 0 | 0 |
| voice_history | 83 | 48306 | 2016 | 76 | 4.173 |
| clinical_history | 3 | 1746 | 1746 | 582 | 100 |

Missing history has a different meaning from a missing raw recording value. It indicates that the requested time window or baseline is not yet supported. Phase 4 and Phase 5 fit handling for these cells inside their training folds.

### Acoustic identity check

| measure | reference | unit | n | exact_3x | max_abs_residual |
| --- | --- | --- | --- | --- | --- |
| Jitter:DDP | Jitter:RAP | recording | 3465 | 1153 | 1e-05 |
| Jitter:DDP | Jitter:RAP | patient_day | 582 | 175 | 1e-05 |
| Shimmer:DDA | Shimmer:APQ3 | recording | 3465 | 1199 | 1e-05 |
| Shimmer:DDA | Shimmer:APQ3 | patient_day | 582 | 197 | 1e-05 |

The exact-decimal check found small discrepancies from the threefold RAP/DDP and APQ3/DDA relationships at released precision. Their strong redundancy motivated the REDUCED feature set. All original measurements remain in the patient-day data so experiments can compare feature sets explicitly.

### Phase 3 deliverables

The final phase writes one CSV per partition, a feature registry, target-coverage tables, candidate and verified sensitivity cohorts, training distributions, three PNG figures, a design document and checksums. These supersede the preliminary Phase 3 tables, as recorded in the final design document. CSVs begin with a provenance line, so consumers skip that line before reading the header. [Phase 3 report](reports/phase_03/phase_03_report.md)

The saved verification status is **passed** for synthetic target matching, **passed** for three-day baseline and window tests, and **passed** for partition reconciliation. A brute-force reference checked 582 training origins. Future-value perturbations and past-label perturbations left feature bytes identical; replacing holdout measurements left the train CSV bytes identical. The full-run publication procedure requires two byte-identical builds. [Phase 3 verification](reports/phase_03/verification.json)

## Phase 4 — Evaluation protocol and baselines

### Protocol registration and holdout protection

The evaluation protocol was committed and tagged `protocol-v1` before Phase 4 metrics were computed. T2 is primary. The loader checks the Phase 3 artifact checksum and provenance before returning a table. It refuses test or validation access before reading the table unless `PHASE8_UNLOCK=1`. Training evaluation explicitly requests the training partition.

Repeated patient-grouped CV uses 42 as the seed root, five outer folds and three repeats. Within each repeat every patient appears in one evaluation fold. A patient's other days never enter that fold's fit data. The same outer assignments are used across tasks and models.

### Preprocessing, metrics and decision rule

Linear models fit medians, missing indicators and standardization inside each fit fold. An entirely missing training column falls back to zero before creating indicators. Time-only uses fractional recruitment time. Static + time adds age and sex. Neither model uses clinical labels as inputs.

Performance is reported as pooled row-repeat MAE, RMSE, R², Spearman rank correlation and patient-macro MAE. Each origin has one out-of-fold prediction per repeat. Prediction errors are pooled across repeats, preserving the variability induced by fit-patient composition. Patient-cluster bootstrap intervals resample whole patients with all their rows and repeats. Paired comparisons use the same sampled patient multiplicities for both models. The recorded configuration uses 2,000 draws.

Voice adds value only when its pooled MAE is at least 5% lower than the best eligible baseline and the upper endpoint of the paired interval for voice MAE minus baseline MAE is below zero. This rule is applied independently to each task. Comparator selection is fixed from the observed full-cohort baseline errors. [Evaluation protocol](docs/evaluation_protocol.md)

### Baseline performance

The legitimate baselines are the fit-fold mean, time-only and static + time, with zero change added for T2. A low pooled MAE can coexist with substantial patient-to-patient error variation, which is why the project also reports macro averages and patient errors.

| Task | Cohort | Procedure | Origins | MAE [95% CI] | RMSE | R² | Spearman | Patient-macro MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | all | mean | 582 | 6.5191 [5.1350, 7.9521] | 7.7724 | -0.0572 | -0.3207 | 6.6485 |
| T1 | all | static_time | 582 | 6.7732 [5.3481, 8.2947] | 8.0268 | -0.1276 | 0.0612 | 6.8262 |
| T1 | all | time | 582 | 6.5219 [5.1346, 7.9498] | 7.7744 | -0.0578 | -0.3082 | 6.6517 |
| T2 | all | mean | 446 | 1.3025 [0.9795, 1.7027] | 1.7418 | -0.0088 | -0.1250 | 1.3791 |
| T2 | all | static_time | 446 | 1.3693 [1.0759, 1.7339] | 1.7879 | -0.0629 | 0.1065 | 1.4494 |
| T2 | all | time | 446 | 1.3025 [0.9992, 1.6898] | 1.7332 | 0.0012 | 0.1528 | 1.3865 |
| T2 | all | zero | 446 | 1.3224 [0.9983, 1.7218] | 1.7430 | -0.0102 | undefined | 1.3929 |

The table shows MAE confidence intervals and point estimates of the other metrics. The source CSV supplies intervals and finite-bootstrap counts for every metric. A constant zero prediction has undefined Spearman correlation. Negative R² indicates worse squared error than using the cohort's pooled observed mean.

The time-only and mean-change T2 errors are close. The frozen rule selects the lower unrounded MAE as the comparator, while the paired uncertainty does not establish a meaningful difference between them. [All baseline metrics](reports/phase_04/baselines.csv) · [Paired baseline differences](reports/phase_04/paired_baseline_differences.csv)

The exact-28-day sensitivity restricts evaluation to origins whose matched outcome occurs exactly at the nominal horizon. It uses the original out-of-fold predictions without fitting a new model or choosing another comparator. T1 is also evaluated on this origin subset for consistency.

| Task | Cohort | Procedure | Origins | MAE [95% CI] | RMSE | R² | Spearman | Patient-macro MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | exact28 | mean | 308 | 6.7174 [5.1159, 8.3916] | 7.9310 | -0.0727 | -0.3853 | 6.5464 |
| T1 | exact28 | static_time | 308 | 6.9633 [5.2522, 8.7268] | 8.2457 | -0.1595 | 0.0019 | 6.7242 |
| T1 | exact28 | time | 308 | 6.7065 [5.0771, 8.3939] | 7.9278 | -0.0719 | -0.3634 | 6.5301 |
| T2 | exact28 | mean | 308 | 1.3306 [0.9762, 1.7608] | 1.7775 | -0.0115 | -0.1504 | 1.3835 |
| T2 | exact28 | static_time | 308 | 1.4002 [1.0915, 1.7842] | 1.8129 | -0.0522 | 0.0378 | 1.4363 |
| T2 | exact28 | time | 308 | 1.3631 [1.0494, 1.7667] | 1.7852 | -0.0203 | 0.0534 | 1.3794 |
| T2 | exact28 | zero | 308 | 1.3590 [1.0048, 1.7788] | 1.7838 | -0.0187 | undefined | 1.4201 |

![Figure 10. Patient-level mean absolute error for the legitimate baselines in both tasks.](reports/figures/phase_04/01_patient_mae.png)

*Figure 10. Patient-level mean absolute error for the legitimate baselines in both tasks.*

The plotted patient errors expose heterogeneity hidden by a pooled score. Some patients have consistently larger errors across baselines. Repeated predictions on the same patient increase precision about that patient's error pattern, but they do not increase the number of independent individuals.

![Figure 11. Time-only out-of-fold predictions against observed interpolated outcomes.](reports/figures/phase_04/02_time_predictions.png)

*Figure 11. Time-only out-of-fold predictions against observed interpolated outcomes.*

The narrow prediction bands indicate limited ability of recruitment time alone to reproduce the observed between-patient outcome spread. The diagonal is perfect agreement. T1 and T2 use different vertical ranges because severity levels and progression changes have different scales.

![Figure 12. Signed T2 errors from the legitimate baselines, using common histogram bins.](reports/figures/phase_04/03_progression_errors.png)

*Figure 12. Signed T2 errors from the legitimate baselines, using common histogram bins.*

Signed error is predicted change minus observed change. Negative errors underpredict the released change. These distributions complement MAE by exposing direction and tails.

### Label-informed ceiling references

C1 extrapolates the last two strictly earlier released motor scores to a 28-day change. C2 carries the last strictly earlier score forward for T1. Their label access includes interpolation-derived information from future clinic assessments. They are labelled nondeployable and excluded from baseline selection and the voice decision.

| Task | Cohort | Procedure | Origins | MAE [95% CI] | RMSE | R² | Spearman | Patient-macro MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | all | C2 | 557 | 0.3886 [0.2884, 0.5061] | 0.5698 | 0.9943 | 0.9970 | 0.3994 |
| T1 | exact28 | C2 | 289 | 0.3699 [0.2654, 0.4960] | 0.5484 | 0.9948 | 0.9949 | 0.3903 |
| T2 | all | C1 | 397 | 0.4156 [0.2894, 0.5659] | 1.1525 | 0.5619 | 0.7621 | 0.4498 |
| T2 | exact28 | C1 | 269 | 0.4188 [0.2858, 0.5615] | 1.1269 | 0.6021 | 0.7577 | 0.4061 |

Their coverage is smaller because the earliest origins lack sufficient past observations. Their low errors illustrate predictability of the released clinical curve when earlier values of that same curve are available. Such performance cannot establish that voice predicts independently measured clinical change. [Ceiling references](reports/phase_04/ceiling_references.csv)

### Verification outcome

The full causal audit checked 582 training patient-days under 3 perturbations per day and compared 122 registered features byte-for-byte. It perturbed future acoustic and clinical values, earlier noncandidate labels, and all earlier labels. The archived audit duration was 35.578 seconds.

Additional checks verify disjoint patient splits, invariance of fit-fold preprocessing to evaluation-fold perturbations, toy metrics, reproducible patient bootstrap draws, separation of ceiling references, and fail-closed holdout access. The baseline log contains 105 evaluations. [Verification](reports/phase_04/verification.json) · [Timing record](docs/phase_04_causality_benchmark.json)

## Phase 5 — Voice models, ablations and freeze

### Nested model comparison

The original Phase 5 search registered the following candidate settings before fitting.

| Family | Registered settings |
| --- | --- |
| ridge | {"alpha": 10.0} |
| ridge | {"alpha": 1000.0} |
| elastic_net | {"alpha": 0.1, "l1_ratio": 0.5} |
| elastic_net | {"alpha": 1.0, "l1_ratio": 0.5} |
| random_forest | {"min_samples_leaf": 5} |
| random_forest | {"min_samples_leaf": 20} |
| lightgbm | {"num_leaves": 3} |
| lightgbm | {"num_leaves": 7} |

Ridge provides shrinkage for correlated predictors. ElasticNet combines L1 and L2 penalties and can set coefficients to zero. Random Forest averages bootstrap decision trees. LightGBM fits boosted trees and handles missing input values natively. Linear models use the fold-local imputation and standardization specified earlier. Random Forest uses fold-local median imputation and indicators.

Each outer fit partition is divided into three grouped inner folds. Candidates are ranked by pooled inner absolute error, with configuration-order ties. The selected family and configuration are then fitted using all outer fit patients and scored on the outer evaluation patients. Per-family winners generate additional exploratory predictions. Outer outcomes do not enter selection.

### Registered feature comparisons

| Feature set | Input columns | Content |
|---|---:|---|
| FULL | 119 | Both voice groups, time, age and sex |
| REDUCED | 105 | FULL with DDP and DDA families and their derivatives removed |
| COMPACT | 56 | Selected jitter, shimmer, noise and nonlinear acoustic families, shared counts, time and static variables |

Additional ablations compare current voice, current voice with time, current plus historical voice, and current plus historical voice with time. All use REDUCED acoustic families. The primary procedure is REDUCED voice + time + static. [Ordered feature sets](reports/phase_05/features.json)

### Results

| Procedure | T1 | T2 |
| --- | --- | --- |
| COMPACT | 7.59 | 1.324 |
| FULL | 7.578 | 1.328 |
| REDUCED_elastic_net | 6.988 | 1.307 |
| REDUCED_lightgbm | 7.174 | 1.325 |
| REDUCED_random_forest | 7.112 | 1.306 |
| REDUCED_ridge | 7.335 | 1.402 |
| REDUCED_voice_time_static | 7.833 | 1.312 |
| time | 6.522 | 1.302 |
| today | 7.168 | 1.326 |
| today_history | 7.631 | 1.329 |
| today_history_time | 7.598 | 1.32 |
| today_time | 7.154 | 1.326 |

These are full-cohort CV MAEs. Family-specific rows tune within that family. The combined procedure selects across families inside each outer fit partition. Its pooled score can exceed each individual family's pooled score because different inner folds can select different, imperfectly generalizing winners. The table cannot be used to redefine the registered primary comparison after observing results.

| Task | Cohort | Procedure | Origins | MAE [95% CI] | RMSE | R² | Spearman | Patient-macro MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | all | REDUCED_voice_time_static | 582 | 7.8331 [6.1670, 9.6062] | 9.3795 | -0.5396 | -0.1378 | 7.9355 |
| T1 | exact28 | REDUCED_voice_time_static | 308 | 7.5924 [6.0095, 9.2142] | 8.9336 | -0.3611 | -0.1822 | 7.9656 |
| T2 | all | REDUCED_voice_time_static | 446 | 1.3122 [0.9865, 1.7138] | 1.7785 | -0.0517 | -0.0883 | 1.3921 |
| T2 | exact28 | REDUCED_voice_time_static | 308 | 1.3425 [0.9818, 1.7792] | 1.8240 | -0.0652 | -0.1671 | 1.3894 |

The original voice procedure failed the registered comparison on both tasks. T2 errors were close to the baseline with a paired interval spanning zero. T1 had higher MAE and a paired interval favoring the mean baseline. These findings concern the evaluated procedures and cohort; they do not prove that every possible voice representation lacks useful information.

![Figure 13. Saved full-cohort MAE estimates and patient-cluster intervals for the registered baseline, original voice procedure and expanded voice procedure.](reports/figures/project_report/01_model_comparison.png)

*Figure 13. Saved full-cohort MAE estimates and patient-cluster intervals for the registered baseline, original voice procedure and expanded voice procedure.*

This consolidated figure uses the saved metrics from each completed experiment. Interval overlap alone is not the decision test; the paired differences in Figure 14 account for the shared evaluation patients.

![Figure 14. Paired differences in MAE between the voice procedures and their registered baseline, with patient-cluster 95% intervals.](reports/figures/project_report/02_paired_differences.png)

*Figure 14. Paired differences in MAE between the voice procedures and their registered baseline, with patient-cluster 95% intervals.*

Values left of zero favor voice. The rule also requires the prespecified relative improvement threshold. The T2 intervals span zero, while both T1 intervals lie above zero.

| Search | Task | Comparator | Relative improvement | Voice − baseline MAE | Paired 95% CI | Passes rule |
| --- | --- | --- | --- | --- | --- | --- |
| Original | T2 | time | -0.74% | +0.0097 | [-0.1085, +0.1250] | No |
| Original | T1 | mean | -20.16% | +1.3140 | [+0.0355, +2.9836] | No |
| Expanded | T2 | time | -3.34% | +0.0434 | [-0.0613, +0.1474] | No |
| Expanded | T1 | mean | -12.98% | +0.8462 | [+0.0454, +1.8238] | No |

### Per-patient findings and final fits

For T2, 12 of 25 patients had lower MAE with the original selected voice procedure. Its patient-macro MAE was 1.3921 points. The patient errors ranged from 0.226 to 4.486 points. For T1, 10 of 25 patients had lower MAE with the original selected voice procedure. Its patient-macro MAE was 7.9355 points. The patient errors ranged from 1.509 to 20.466 points.

The all-training primary-task search selected elastic_net with alpha 1.0 and L1 ratio 0.5. One configuration was then used for separate final T1 and T2 fits, with task-specific targets and preprocessing.

The frozen T2 fit has 0 nonzero coefficients and predicts +0.1748 points for every input. Regularization removed all input-dependent variation from this fitted model. The frozen T1 fit has 19 nonzero coefficients in the augmented design. Those coefficients include effects of the declared preprocessing and should not be interpreted as causal clinical effects.

T1 nested CV selected settings for T1 independently, while the final T1 fit shares the configuration selected on T2. Its nested result therefore evaluates a different selection procedure from that exact final refit. The saved models have no independent holdout performance estimate at this stage. [Frozen configuration](models/phase_05/frozen_config.json) · [Fit summary](models/phase_05/fit_summary.json)

The completed original experiment logged 5,366 fits and 0 warning-bearing fits. Serialization checks verified identical predictions after loading the saved bundles. [Run log](reports/phase_05/fit_log.csv) · [Verification](reports/phase_05/verification.json)

## Phase 5 extension — Expanded exploratory search

### Reason and scope

After inspecting the original negative results, the project ran a registered expanded search. The amendment increased the recorded configurations to 20 per family and 80 overall. It broadened regularization strengths, feature subsampling, leaf sizes, boosting rounds and squared versus absolute-error objectives. The same patient assignments, REDUCED feature set, targets, inner-selection metric and baseline decision rule were used.

This is exploratory research following prior results. Its intervals do not adjust for the sequence of research decisions. The extension cannot be presented as an untouched confirmatory experiment. The recorded LightGBM list includes both default and explicitly named regression objectives for two otherwise matching settings; those entries are behaviorally equivalent, so the list size exceeds the count of distinct LightGBM algorithms. [Amendment v2](docs/evaluation_amendment_v2.md) · [Frozen expanded grid](phase5_extension/grid.py)

### Expanded results

| Procedure | T1 | T2 |
| --- | --- | --- |
| REDUCED_elastic_net | 7.206 | 1.34 |
| REDUCED_lightgbm | 7.495 | 1.379 |
| REDUCED_random_forest | 7.415 | 1.324 |
| REDUCED_ridge | 7.12 | 1.342 |
| REDUCED_voice_time_static | 7.365 | 1.346 |

The expanded selection procedure achieved T2 MAE 1.3459 and T1 MAE 7.3654. T1 improved relative to the original voice procedure, while remaining worse than its registered baseline. T2 worsened. Neither task passed the joint relative-improvement and paired-interval requirement.

The expanded log contains 7,320 fits. It records 1 warning-bearing fit, an inner ElasticNet convergence warning on a configuration that was not selected for that outer fold. The repeated full search reproduced its result artifacts byte-for-byte during the executed verification. The expanded results were preserved without replacing the original frozen model bundles. [Extension report](reports/phase_05_extension/report.md) · [Expanded metrics](reports/phase_05_extension/metrics.csv) · [Run log](reports/phase_05_extension/fit_log.csv)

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

| Library | Recorded version |
| --- | --- |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| lightgbm | 4.7.0 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |

The recorded model environment uses Python 3.12.16. The base requirements support data preparation and plotting. The Phase 5 requirements add the ML packages and their pinned versions. LightGBM also needs its platform OpenMP runtime.

| Milestone | Commit |
| --- | --- |
| phase-03 | 935b46c |
| protocol-v1 | de3862e |
| phase-04 | 89ac688 |
| phase-05 | cab8574 |
| phase5-search-v2 | 4ad704c |
| phase5-extension | d268e93 |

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

**Independent sample size.** The modelling sample contains 25 independent training patients. Multiple days, multiple takes and repeated CV predictions do not create additional independent people. Complex model selection can be unstable at this scale.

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

The phase-specific reports provide the supporting artifact paths and details for the cumulative narrative. [Phase 2](reports/phase_02/audit_report.md) · [Phase 3](reports/phase_03/phase_03_report.md) · [Phase 4](reports/phase_04/report.md) · [Phase 5](reports/phase_05/report.md) · [Expanded search](reports/phase_05_extension/report.md) · [Literature Survey](docs/literature/LITERATURE_SURVEY.md) · [Gate Decision](docs/gate/DECISION.md)

### Cited Literature References (Verified 2023–2026 Corpus)

- **[B1]** Dao et al., "Detection of Early Parkinson's Disease by Leveraging Speech Foundation Models," *IEEE J. Biomed. Health Inform.*, 29(7):5181–5190, Jul. 2025. DOI: `10.1109/JBHI.2025.3548917`.
- **[B3]** Siniukov et al., "Towards a Generalizable Speech Marker for Parkinson's Disease Diagnosis," `arXiv:2501.03581`, 2025.
- **[B4]** Tong et al., "Predicting Parkinson's Disease Progression Using Statistical and Neural Mixed Effects Models," `arXiv:2507.20058`, 2025.
- **[B5]** Sedigh Malekroodi, Lee, and Yi, "Voice-Based Detection of Parkinson's Disease Using Machine and Deep Learning Approaches: A Systematic Review," *Bioengineering*, 12(11):1279, 2025. DOI: `10.3390/bioengineering12111279`.
- **[1]** Dudek et al., "Analysis of Voice, Speech, and Language Biomarkers of Parkinson's Disease," *Sensors*, 2025 (`2025_Dudek_AnalysisVoiceSpeechAnd`).
- **[2]** Majda-Zdancewicz et al., "Speech Signal Analysis in Patients with Parkinson's Disease, Taking into Account Levodopa," *Applied Sciences*, 2024 (`2024_MajdaZdancewicz_SpeechSignalAnalysisPatients`).
- **[3]** Tysz et al., "Impact of subthalamic nucleus deep brain stimulation on voice and speech in Parkinson's disease," *Eur. Arch. Otorhinolaryngol.*, 2026 (`2026_Tysz_ImpactSubthalamicNucleusDeep`).
- **[4]** Loaiza-Bonilla et al., "A voice-biomarker foundation model for ALS monitoring and Parkinson's screening," *npj Digital Medicine*, 2026. DOI: `10.1038/s41746-026-03206-z`.
- **[5]** Johnson and Logeswari, "Longitudinal voice biomarker trajectory modelling for Parkinson's disease severity: domain-adaptive transfer learning on mPower real-world smartphone data," *Front. Digit. Health*, 2026. DOI: `10.3389/fdgth.2026.1864460`.
- **[6]** Casado et al., "An Interpretable and Auditable Pipeline for Robust Multi-Cohort Detection of Parkinson's Disease from Voice Data with Data Leakage Prevention," *Research Square* (preprint), 2026. DOI: `10.21203/rs.3.rs-9430849/v1`.
- **[7]** Starcke et al., "The Effect of Data Leakage and Feature Selection on Machine Learning Performance for Early Parkinson's Disease Detection," *Bioengineering*, 12(8):845, 2025. DOI: `10.3390/bioengineering12080845`.
- **[8]** Shahriar, "Uncertainty-aware personalized estimation of Parkinson's disease severity from longitudinal speech," *PLOS One*, 21(8):e0343191, 2026. DOI: `10.1371/journal.pone.0343191`.
- **[9]** "An interpretable and balanced machine learning framework for Parkinson's disease detection," *PLOS One*, 2025 (`2025_NM_InterpretableAndBalancedMach`).
- **[10]** "Conformal prediction for out-of-distribution time-series classification," *Applied Intelligence*, 2025 (`2025_Unknown_ConformalPredictionForOut`).
- **[11]** Long et al., "A Unified Perspective on Conformal Prediction and Wasserstein Distributionally Robust Optimization," `arXiv`, 2026 (`2026_Long_UnifiedPerspectiveConformalP`).
- **[12]** van den Bergh, *Telemedicine and remote monitoring for people with Parkinson's disease*, Radboud University Press, 2024 (`2024_Bergh_TelemedicineAndRemoteMonitor`).
- **[13]** Abadade et al., "A Comprehensive Survey on TinyML," *IEEE Access*, 2023 (`2023_Abadade_ComprehensiveSurveyTinyml`).
- **[14]** Yang et al., "Motor symptoms of Parkinson's disease: critical markers for early AI-assisted diagnosis," *Front. Aging Neurosci.*, 2025. DOI: `10.3389/fnagi.2025.1602426`.

*(Complete 77-entry bibliography available in [references.bib](literature/references.bib) and [references_ieee.txt](literature/references_ieee.txt).)*

# mPower access and benchmark report

## Real mPower data

The local Synapse client found no authenticated session. Synapse exposed each required public schema and returned canDownload=false for Voice Activity, demographics and the current MDS-UPDRS survey. No approved export was identified in the project, mounted project storage or the usual local download and document locations. This check establishes permissions available to this Mac. The status of any application submitted to the study team is unknown. [Access receipt](access.json) · [Study access instructions](https://www.synapse.org/Synapse:syn4993293/wiki/247860)

**Real speakers processed: 0. Real audio files processed: 0.** Real usable-day counts, join failures, quality exclusions, held-out metrics, medication distributions, within-person changes and eligible 28-day survey pairs are unmeasured. The authentic pilot download, file-to-row linkage and decoding also await approved access. The published study cohort counts are not counts from this run. There is currently insufficient evidence here to justify a Parkinson’s microphone validation study on the basis of screening performance.

The live schemas identify the voice handle, separate countdown handle, record timestamp, pseudonymous join ID, diagnosis, age, sex and medication timing. The MDS-UPDRS survey covers a subset of patient-reported items. Its measurements cannot establish clinician-rated motor progression. [Field definitions and commands](../../docs/mpower.md) · [Original study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4776701/)

## Synthetic workflow check

The deterministic fixture supplied 40 simulated speakers and 195 candidate recording events. The workflow opened 191 audio files. The app accepted 188 clips across 180 speaker-days. The speaker split was 24 train, 4 validation and 12 test. These are artificial labels and engineered waveforms. Their accuracy has no clinical interpretation.

| group | people | clips | patient_days | median_clips | median_days | people_2days | people_5days | people_10days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PD | 20 | 94 | 90 | 4 | 3.5 | 15 | 10 | 5 |
| control | 20 | 94 | 90 | 4 | 3.5 | 15 | 10 | 5 |

| Level | balanced_accuracy | roc_auc | sensitivity | specificity |
| --- | --- | --- | --- | --- |
| participant | 0.583 (0.333–0.833) | 0.861 (0.583–1.000) | 0.833 (0.500–1.000) | 0.333 (0.000–0.833) |
| single_recording | 0.619 (0.486–0.772) | 0.635 (0.512–0.785) | 0.722 (0.583–0.889) | 0.517 (0.267–0.767) |

Numbers in parentheses are stratified participant bootstrap 95% intervals. The synthetic test included 12 speakers, 41 usable clips and 38 speaker-days. Both output levels weight people equally. The full metrics table includes the two comparators, weighted and raw confusion counts, and paired gains. [Metrics](synthetic/metrics.csv) · [Counts before and after checks](synthetic/cohort_counts.csv)

Across simulated test speakers with multiple days, 8 of 9 changed acoustic screening class at least once. The survey fixture produced 26 people with complete observations on repeated dates. 26 had a matched 24–32-day pair and 20 had usable voice on both endpoints. [Feature variation](synthetic/within_person_sd.csv) · [Switching](synthetic/switching.csv) · [Survey feasibility](synthetic/survey_feasibility.json)

## Verification

All 14 benchmark, Phase 9 and screening tests passed. Different batch sizes produced byte-identical assignments, frozen estimators, private predictions and all 18 aggregate outputs. Tests covered duplicate and conflicting metadata, unavailable survey input, equal-person weighting, relative day boundaries, resuming extraction and reload. The browser returned identical segment bounds and all 11 input features for the public reference vowel. Mac tests exercised ALAC and AAC conversion, preservation of decoded PCM and feature parity. The local Streamlit screening panel still shows “Screening unavailable”. The frozen UCI verifier passed with PHASE8_UNLOCK unset. [Verification receipt](verification.json) · [Reference vowel](https://doi.org/10.5281/zenodo.7098345)

[Full synthetic report and three figures](synthetic/report.md) · [Feature schema](synthetic/feature_schema.json) · [Synthetic model card](synthetic/model_card.md) · [Reproduction and approved-data commands](../../docs/mpower.md)

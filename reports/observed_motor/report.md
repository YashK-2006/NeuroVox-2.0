# NeuroVox observed motor progression · feasibility result

**No horizon qualified for a new fit.** The project can supply sustained phonation recordings and historical UCI predictions. It has no verified participant-level source linking a real baseline phonation to two dated, complete clinician-rated MDS-UPDRS Part III examinations and their treatment states. Zero real WATCH-PD participants or exam pairs were processed. The number that would qualify in WATCH-PD is unknown.

| Forecast window | Unique comparable PD participants in WATCH-PD | Comparable exam pairs in WATCH-PD |
|---|---:|---:|
| 28 days (21–35) | Unavailable | Unavailable |
| 3 months (70–112 days) | Unavailable | Unavailable |
| 6 months (152–212 days) | Unavailable | Unavailable |

The study scheduled visits at baseline and months 1, 3, 6, 9 and 12. Many month-3 visits moved to remote assessment. The baseline study reports phonation analyses for 53 PD participants, which establishes that phonation was collected but does not give the linked longitudinal denominator. The longitudinal paper describes a proposal route to the steering committee through the corresponding author. Authorization for longitudinal raw waveforms, clinical visits and medication history must cover all three domains. An access application status could not be established here. [WATCH-PD baseline study](https://doi.org/10.1038/s41531-023-00497-x) · [Longitudinal study and data access](https://doi.org/10.1038/s41531-024-00721-2)

## File-level inventory

The review covered the checkout's source registry, extracted corpora and workbooks, project-private NeuroVox runs, and a connected Drive filename search for WATCH-PD, PPMI and UPDRS. The Drive search returned no matching files.

| Source and inspected files | Voice, identity and time | Clinical outcome and medication evidence |
|---|---|---|
| WATCH-PD · `datsets/watch-pd/source.json` | Public source metadata only. Participant roster, voice index, task dictionary, audio payloads and shared clock unavailable. | Exam administrations, form version, item completeness, examiner, mode, totals, treatment initiation and actual ON/OFF state unavailable. |
| UCI Telemonitoring · `data/raw/parkinsons_updrs.data`, `.names`, `provenance.json` | `subject#` and `test_time` link feature rows to a person and recording day. The release gives precomputed acoustic measurements. | `motor_UPDRS` and `total_UPDRS` are interpolated legacy UPDRS labels. No independently dated observed Part III exam table, raw waveform or exam-level medication state. Selecting rounded scores or nominal clinic days cannot recover the source exams. [Data dictionary](../../data/data_dictionary.md) |
| Italian voice · WAVs, FILE CODES, Tab 3 and TAB 5 workbooks, registered speaker/visit manifest | Real VA1/VA2, repeat visits, speaker linkage and recording timestamps. | Task workbooks and the reviewed metadata supply no dated full Part III totals or exam-linked treatment state. [Italian inventory](../italian_validation/report.md) |
| PC-GITA · real /a/ files and speaker split. Figshare · PD/HC audio and `Demographics_age_sex.xlsx` | Speaker/take keys in the PC-GITA snapshot and sample/demographic keys in Figshare. | These releases support case/control studies. No linked baseline/future clinical exam and medication series identified. BigVSAN archives are generated audio. |
| mPower · access receipt and local synthetic fixture | The documented schema defines a person key, voice handle and activity timestamp. Participant audio access was unavailable locally. | The survey contains self-reported items. Reported medication timing belongs to the activity. Neither supplies a clinician-observed Part III series. [Access and instrument audit](../mpower/report.md) |
| VocalSet, Saarbrücken, Hotdesk · vowel classifier sources and fixtures | Real test or training vowels. | No verified longitudinal PD motor exams. NeuroVoz also has no authorized local participant release. |

The specific dependency is a cross-domain export with a deidentified roster, a timed sustained-phonation index and readable waveforms, plus a dated clinician exam table and treatment initiation/state history. Original provider filenames are unknown. The schema specifies each normalized filename, field, permitted source and eligibility rule. [Import schema](../../docs/observed_motor_schema.md) · [Missing-file and field receipt](audit.json)

## Analysis decision

The audit allows a baseline voice up to seven days before the baseline exam, including same-day audio known by the prediction origin. It counts actual exam pairs before choosing a horizon and separates untreated, ON and OFF exams. Full observed Part III is an integer sum of 33 ratings, range 0–132. The endpoint is follow-up minus baseline in motor-score points under the documented treatment conditions. The exploratory minimum is 50 comparable participants at one horizon. Clinical intervals, clinical missingness rates and medication transitions are unmeasured here. The figure marks the missing input explicitly. [Registration](../../docs/observed_motor_protocol.md) · [Horizon table](horizons.csv) · [Feasibility plot](feasibility.png)

**Incremental benefit of voice over baseline score plus time is unestimated.** This run produced zero fits or patient predictions. Patient-weighted MAE, paired uncertainty and prediction-interval coverage therefore have no observed-exam estimates.

## Retained UCI benchmark

| Frozen test endpoint | Patients / eligible days | Model MAE | Comparator MAE | Paired difference, model minus comparator (95% CI) |
|---|---:|---:|---:|---:|
| T2 · change in interpolated motor UPDRS | 13 / 235 | 1.229 | 1.209, time alone | +0.020 (−0.134 to +0.151) |
| T1 · motor UPDRS level | 13 / 307 | 8.728 | 8.717, training mean | +0.011 (−1.233 to +1.104) |

These frozen MAEs pool eligible days. Their differences use whole-patient bootstrap intervals. T2's fitted coefficients are all zero. Neither test comparison passed its registered rule. The locked Phase 8 verifier checked saved model and result hashes, cohort membership, figures, MAEs and interval coverage. [Phase 8 report](../phase_08/report.md)

## Reproduce from the checkout

```sh
env -u PHASE8_UNLOCK "$HOME/.local/share/neurovox/short-voice/env/bin/python" -m longitudinal.audit
env -u PHASE8_UNLOCK .venv/bin/python run_phase8.py verify
```

The audit reads the normalized files under `datsets/watch-pd/` and writes aggregate outputs here. Given authorized mapped files, it also saves per-person links beside the source under `derived/`. [Audit implementation](../../longitudinal/audit.py)

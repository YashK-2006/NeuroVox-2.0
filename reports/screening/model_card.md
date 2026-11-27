# NeuroVox screening model card · awaiting NeuroVoz access

**Screening unavailable.** On the Mac, the public v3 record loaded. Its anonymous file-listing endpoint returned HTTP 403 and “Permission denied.” The user confirmed they have no approved download. No application or agreement was submitted on their behalf. [NeuroVoz release and access request](https://zenodo.org/records/13647600)

| Cohort or outcome | Observed status |
|---|---|
| Corpus authors’ published totals across all tasks | 112 participants (54 PD, 58 HC), 2,977 audio files |
| Actual sustained /a/ recordings and speakers by group, before and after quality checks | Unknown. No authorized raw files or metadata roster were available. |
| Real participants used to fit and to test | 0 fitted, 0 scored. No real split was created. |
| Logistic regression and dummy baseline on real speakers | Neither fitted. Confusion matrices, sensitivity, specificity, balanced accuracy, ROC AUC and their intervals are unestimated at both levels. |
| Demo decision | Prerequisite data and evaluation evidence are missing. The numerical gate has not been applied. |

The authors describe separate PD and HC metadata tables and filenames encoding group, task, repetition and four-digit participant ID. A1–A3 identify sustained /a/ attempts. These conventions were verified from the publication. Actual identifiers, label consistency, recording eligibility and group-specific exclusions require the release files. The public record lists CC BY-NC-ND 4.0 and a Data Usage Agreement. The applicant must supply their own details and submit the agreement through Zenodo. [Corpus description](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655668/) · [Release terms](https://zenodo.org/records/13647600)

## Evidence from the Mac

- The reference vowel went through the live Streamlit WAV upload, analysis, CSV download and clear controls in Chrome. All 13 measurements and both segment boundaries matched the batch extraction. All 11 model inputs were bit-identical. This was a voice-measurement test. The UI displayed **Screening unavailable**. [Reference vowel, Hotdesk, CC BY 4.0](https://doi.org/10.5281/zenodo.7098345)
- 7 software tests passed. Temporary artificial sounds with arbitrary group labels exercised the stratified split, five development folds, grouped fitting, persistence, reload, paired bootstrap evaluation, one-time output guard and fail-closed demo decision. Test WAVs were moved out of reach during development fitting. No artificial model or scores were retained as a screening result.
- The Phase 8 locked verifier passed. Phase 9’s extractor and UI matched the starting tag. The app and workflow ran with PHASE8_UNLOCK unset.

## Interpretation and next dependency

The registered procedure uses only acoustic measurements. It abstains when a required input is unavailable. It targets PD versus healthy control in this corpus. Even successful held-out results would need independent evaluation with live microphones. The corpus used a standardized headset in a clinical room with Castilian Spanish speakers, and the PD participants were recorded while medicated. Laptop placement, gain, background noise and the population of users can all differ. No calibration, patient-specific explanation or probability is available.

An approved copy of record 13647600 is the remaining data dependency. Once available, verify its archive checksum and run the private index, train and evaluate commands. These produce the real split, fitted bundle, counts, metrics and evaluated card. [Registered protocol and commands](../../docs/screening_protocol.md) · [Feature schema](../../screening/schema_v1.json) · [Verification receipt](verification.json)

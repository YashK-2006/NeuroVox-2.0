# Phase 7 protocol · Descriptive prediction ranges for a new patient

Written before the Phase 7 fits, starting from the local phase-06 commit 27dc5a0. Use seed 42, the Phase 5 environment, and only the 25 patients assigned to training. The frozen evaluation protocol and Phase 6 report provide the definitions and prior findings. [Evaluation protocol](evaluation_protocol.md) · [Phase 6 findings](../reports/phase_06/report.md)

## Population, outcome and weighting

The intended observation is one eligible day of an unseen patient from a population with similar recording and follow-up patterns. Conceptually draw a patient uniformly, then draw one of that patient's observed eligible days uniformly. T1 is that day's released motor UPDRS score. T2 is the registered change from that day to the closest eligible follow-up about 28 days later. Both ranges are in motor UPDRS points. Use all task-eligible days and report exact-28-origin sensitivity for both tasks using the same predictions and intervals. The target is marginal coverage of a single eligible observation. Coverage can differ across patients and across days within a patient.

## Point predictions and sizes

For each task leave out each training patient in turn. Using only eligible days of the other 24, fit the frozen median imputation, missing indicators, centering, scaling and ElasticNet configuration from the corresponding Phase 5 bundle. Retain the frozen feature order. Fit with the original equal-row training objective. Save each excluded day's prediction, observed score, signed error (prediction minus outcome) and absolute error. Log the patients, fit settings, transformations and nonzero coefficients for every refit. Report the count of intercept-only outer T2 fits and also inspect whether predictions are constant on each excluded patient's inputs. Use a new estimator for each fit.

## Constructing the descriptive range

Prespecify symmetric ranges centered on a point prediction. The radius is the 90th percentile of absolute leave-one-patient-out errors. A day for patient i gets weight 1/(K n_i) for K contributing patients and n_i eligible days. Use the smallest observed error whose weighted empirical cumulative mass reaches 0.90, including equality. Width is twice the radius. Keep the computed endpoints on the original scale without clipping. Use the complete training LOPO errors to estimate a reference radius for future use. Do not evaluate its coverage on those same errors.

## Patient-excluded calibration for empirical coverage

For outer patient i, first set aside every row for i. Within the remaining 24 patients, predict each calibration patient j using a model and preprocessing fitted on the other 23, omitting both i and j. A single fit excluding the unordered pair can predict both patients. In the calibration pool for i retain only j's errors from that fit. The range for i is obtained by applying the same weighted percentile to these 24 calibration patients. Then center it on i's 24-patient outer model prediction and score the inclusive interval on i. This prevents i's outcomes from entering either the point fit or the calibration refits. The feature set and model configuration were selected earlier using the training cohort. All estimates condition on those frozen choices.

Report the unweighted mean of patient-specific fractions covered, each patient's eligible-day count and fraction covered, and the distribution of fold widths and coverage. The exact-28 sensitivity uses patients with eligible subset days and reweights them equally. Report the full-cohort reference width separately from the held-patient widths. Show the widths and patient coverage in a figure for each task. Compare widths with the observed outcome scale, and for T2 report the fraction of evaluated intervals spanning zero to describe whether they resolve direction.

## Interpretation and checks

These ranges describe observed prediction errors. Reused fits, only 25 independent training patients, the difference between inner and outer fit sizes, overlapping T2 horizons, and linearly interpolated motor labels limit interpretation. The target level guides the empirical quantile. There is no finite-sample or patient-specific 90% coverage guarantee. Independent coverage of the frozen full-training predictor remains pending through Phase 8.

Use the checksum-verified training loader with PHASE8_UNLOCK absent and an I/O guard for holdout tables and pooled raw recordings. Check the earlier tracked artifacts and model bundles against phase-06 before and after the analysis. Verify day-key reconciliation, exclusion of each outer patient throughout calibration, a synthetic outcome-perturbation check, exact weighted-quantile examples, and byte-identical output across two runs. Save the fit log, preprocessing, calibration errors, daily predictions, patient-level results, task summaries, report, figures and checksums. Stop at Phase 7.

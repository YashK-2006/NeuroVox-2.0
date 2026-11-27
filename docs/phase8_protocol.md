# Phase 8 · Final evaluation registration

Start from phase-07 (5820d626d5b917ec2ac584f5c9aa5350f8aa88d7). Freeze this document, the runner, the training-fitted baseline parameters and the fixed interval radii at the local pre-test-freeze tag before opening holdout tables. Seed 42 throughout. The intended population is an unseen patient with early Parkinson’s disease and home recordings like the UCI cohort. Outcomes are released, interpolated motor UPDRS points.

| Task and role | Fixed prediction | Registered comparator | All-eligible cohort |
|---|---|---|---|
| T2, primary | Original Phase 5 T2 ElasticNet bundle, REDUCED voice + time + static, trained on matched training days | Phase 4 time-only linear regression on days since recruitment, fitted on the same target-eligible training rows | One origin per patient-day with its Phase 3 matched future-minus-current change, 24–32 days inclusive |
| T1, secondary | Original Phase 5 T1 ElasticNet bundle, same ordered REDUCED inputs and T2-selected configuration, with its own T1 training coefficients and transformations | Mean released daily motor UPDRS across all eligible training rows | Every patient-day with a current motor score |

The final T1 result evaluates the serialized fit. Phase 5 nested T1 cross-validation evaluated a procedure that selected model settings using T1 in each outer fit. The numbers estimate different procedures. T2 has an intercept-only frozen fit. Even a favorable T2 error comparison measures the performance of that constant prediction and cannot attribute a benefit to voice features.

## Patients, comparisons and errors

The 13-patient test partition supplies the primary held-out assessment. Report the four validation patients independently as a secondary check and also report the pooled 17 patients as a descriptive estimate, per protocol-v1. Require exact manifest ID sets, disjoint partitions, unique patient-day keys and agreement with the existing Phase 3 construction counts. Generate predictions once before deriving summaries from those same rows. Report the exact-28-origin subset of each task as a sensitivity analysis. Subset membership uses the horizon only for reporting.

Use pooled day-level MAE. For each task compare against the comparator already selected on training. Define the paired difference as frozen MAE minus comparator MAE. Relative improvement is minus the difference divided by comparator MAE. The registered rule requires at least 5% lower MAE and a two-sided paired 95% interval entirely below zero (strict upper endpoint < 0). A zero comparator MAE cannot pass. Apply the rule to the full test cohort separately for each task. Show the same arithmetic for validation and pooled results, labelled secondary or descriptive. Neither changes the test decision. The original training CV decisions remain part of the record.

Report pooled RMSE, R², tie-aware Spearman and patient-macro MAE as supporting metrics. Use the original metric definitions and a 2,000-draw seed-42 patient-cluster percentile bootstrap with the same resampled patients for both sides of each difference, keeping each selected patient's days together. Report finite-draw counts and undefined metrics where outcomes or ranks are constant. Show all original legitimate non-voice baselines with individual intervals and paired differences as exploratory comparisons where they differ from the registered comparator. Label-informed ceiling references are outside the deployable evaluation. Save signed and absolute errors, per-patient summaries and audit keys. Patient-cluster intervals on four validation patients have limited resolution and unstable population interpretation.

## Fixed prediction ranges

Center the Phase 7 training reference range on each frozen point prediction. Read the all-cohort radius for each task directly from the checksummed summary with round-trip float parsing. Use the original precision, inclusive endpoints and no clipping. Report full width, days covered, per-patient coverage and the unweighted mean of patient coverage. For T2 also report per-patient and patient-average fractions of ranges including zero. Use the same ranges in the exact-28 sensitivity. Coverage describes an eligible day of an equally weighted patient. These ranges carry no guaranteed coverage and supply no screening or diagnostic probabilities.

## One-time execution

With PHASE8_UNLOCK absent, verify baseline records, patient counts in the manifest, training rows and frozen models and ledgers. Fit each legitimate comparator once on training, record its transform and parameters, and exercise the reporting path with surrogate cohorts. Freeze the code and inputs before final execution. A process-local unlock authorizes one checksum-verified read of test and one of validation. A persistent exclusive start marker precedes the first read. Save predictions for traceability and refuse a second evaluation. Afterward verify output checksums with the lock restored. Stop at the Phase 8 gate.

[Evaluation protocol](evaluation_protocol.md) · [Phase 5 freeze](phase_05_plan.md) · [Phase 7 ranges](phase7_protocol.md)

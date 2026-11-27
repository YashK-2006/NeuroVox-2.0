# Phase 7 · Descriptive ranges in motor UPDRS points

For an eligible day of a new patient, the training errors give a reference range of prediction ±13.291 points for current severity (T1) and prediction ±3.442 points for approximately 28-day change (T2). Each training patient contributes the same total weight. Independent performance of the full-training predictor remains pending.

| Task | Eligible origins | Patients | Days | Reference width | Evaluated width, median [min, max] | Patient-average coverage | Patient coverage range |
|---|---|---:|---:|---:|---:|---:|---:|
| T1 | all | 25 | 582 | 26.582 | 26.910 [23.212, 29.777] | 88.1% | 0.0%–100.0% |
| T1 | exact28 | 25 | 308 | 26.582 | 26.910 [23.212, 29.777] | 88.1% | 0.0%–100.0% |
| T2 | all | 25 | 446 | 6.884 | 7.511 [5.101, 7.691] | 90.2% | 11.1%–100.0% |
| T2 | exact28 | 25 | 308 | 6.884 | 7.511 [5.101, 7.691] | 90.5% | 14.3%–100.0% |

“All” includes every task-eligible day. “Exact28” restricts scoring to origins with a follow-up exactly 28 days later. The reference and evaluation ranges for this subset come from the original all-eligible calibration. Widths are full widths in motor UPDRS points. Coverage averages the fraction of days inside the evaluated range for each patient. [Task summaries](summary.csv) · [Patient counts, coverage and widths](patients.csv)

## How coverage was evaluated

We refitted the frozen preprocessing and ElasticNet separately for each task, once per excluded patient. Each point prediction used the other 24 patients. For the radius around that prediction, we built a separate calibration pool. Each patient in the pool contributed errors from a fit that excluded both them and the evaluation patient. Each patient's total error weight was equal regardless of their number of recording days. The radius was the weighted empirical 90th percentile of absolute errors. The endpoints include equality. The all-training reference radius uses the ordinary outer errors and has a separate role from the evaluated fold radii. [Daily predictions, errors and evaluated intervals](daily_errors.csv) · [Nested calibration errors](calibration_errors.csv) · [Fit log](fits.csv)

![T1 evaluated range widths and coverage by patient](../figures/phase_07/T1_ranges.png)

For T1 the central 90% of observed scores, weighted by patient, ran from 6.69 to 32.01 points. The reference interval spans 26.58 points. Each upper dot shows the width learned without the patient on the horizontal axis. Each lower dot shows that patient's observed coverage.

![T2 evaluated range widths and coverage by patient](../figures/phase_07/T2_ranges.png)

For T2 the central 90% of observed changes ran from -3.69 to +2.20 points. 24 of 25 outer fits had zero nonzero coefficients and 24 produced a single prediction across their excluded patient's eligible days. On a patient-weighted basis, 100.0% of evaluated ranges included zero. An interval that spans zero leaves the direction of the change unresolved. [Frozen configuration and protocol](../../docs/phase7_protocol.md)

## Limits and verification

These figures estimate marginal coverage of a single observed eligible day in a similar patient population. They give no guaranteed 90% coverage for a new patient, for an individual's entire trajectory or for every subgroup. Only 25 independent training patients contributed. Fit folds overlap, calibration models use one fewer patient than each outer model, and the frozen configuration was chosen previously using this training cohort. The refit and calibration results are conditional on that choice. Interpolated motor scores, irregular follow-up and overlapping forecast windows further limit clinical interpretation. Clinical usefulness would require independent evaluation and a justified tolerance for error in points.

Reproduce with `env -u PHASE8_UNLOCK .venv/bin/python run_phase7.py` in the pinned Phase 5 environment. CSVs have one provenance line before the header. The receipt records the training-only and integrity checks, and publication requires two byte-identical builds. [Verification](verification.json) · [Artifact checksums](artifacts.json)

<!-- run-provenance {"base_commit":"27dc5a0b69ff5b40a3e4b705f81261da8d043a80","config":{"backend":"Agg","feature_order":"models/phase_05/frozen_config.json","inner_exclusions":2,"model":{"alpha":1.0,"copy_X":true,"fit_intercept":true,"l1_ratio":0.5,"max_iter":20000,"positive":false,"precompute":false,"random_state":42,"selection":"cyclic","tol":0.0001,"warm_start":false},"outer_exclusions":1,"partition":"train","preprocessor":"phase5.models.parameters/transform","protocol":"docs/phase7_protocol.md","protocol_blob":"035166f5e9597dfa253aeb020992c02ceb95a858","quantile":"inverse patient-weighted absolute-error CDF at 0.90","seed":42,"target":{"T1":"motor_UPDRS","T2":"change_motor_UPDRS"}},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","git_revision":"refs/tags/phase-07^{commit}","input_sha256":{"data/processed/phase_03/train.csv":"6f6aee8a03f82a6fff3e109f54b99f5bfb2820f5f90725f862cf4452f974547b","docs/phase7_protocol.md":"429530ceb9ba6768e07900250078e0b194873e17ee17a7ff29a7ef448d8b07c9","models/phase_05/T1.joblib":"1b546840e427c43d1d18cf28745534fbc8fd1694820e69b9a6dfa7c254e51a16","models/phase_05/T2.joblib":"ff0324f3fc033634bb1741c8bbfcc38d78a6027d18da8360a0c48e474cb755aa","models/phase_05/frozen_config.json":"4db4a8d08a7b98c2b89d3b7696c3646cbcd47158b1a65e589d47ad5105d2b571","split_manifest.csv":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d"},"libraries":{"Pillow":"13.0.0","joblib":"1.6.0","lightgbm":"4.7.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1","scikit-learn":"1.9.1","scipy":"1.18.1","threadpoolctl":"3.8.0"},"python":"3.12.16","source_sha256":{"phase7/ranges.py":"321d8f942d4682504c4a12ffc3c10bfa0211be8b9b78d76952120ac91f97fd67","phase7/report.py":"22e40c397b20dd7e62028267d3a55691f0b05dd518177a4fd68fcb862c0f443d","run_phase7.py":"2e4999cd34367352430385d8a2eea8c3a8b3a7fdc6e936f42bb0e77c1ee2d828"}} -->

# Phase 4 · Training-patient baselines

T2 is the primary task. Its best eligible baseline was **Time only**, with pooled CV MAE 1.303 [0.999, 1.690] points. For secondary T1 the comparator was **Fit mean**, with MAE 6.519 [5.135, 7.952]. The relative-improvement threshold and paired interval for voice added value await future voice predictions.

## Evaluation

The registered protocol was committed at `de3862e130457e7a58ad41bc8ebe2149ec94ddba` before Phase 4 metrics were computed. Each of 25 training patients appeared in one evaluation fold per repeat. The all-origin analysis contains 446 T2 and 582 T1 patient-days. The exact-28 sensitivity scores the same fitted models on 308 origins. Rows have three out-of-fold predictions each. Intervals use 2,000 patient-cluster draws, carrying the patient's rows and repeats together. Constant predictions have undefined Spearman correlation. Finite draw counts accompany each metric in the CSV. [Protocol](../../docs/evaluation_protocol.md) · [Folds](folds.csv) · [Runs and fitted parameters](runs.csv)

## Legitimate baselines

| Task | Cohort | Baseline | Days | MAE [95% CI] | RMSE [95% CI] | R² [95% CI] | Spearman [95% CI] | Patient-macro MAE [95% CI] |
|---|---|---|---:|---|---|---|---|---|
| T2 | all | Fit mean | 446 | 1.303 [0.979, 1.703] | 1.742 [1.261, 2.254] | -0.009 [-0.076, -0.003] | -0.125 [-0.304, 0.032] | 1.379 [1.035, 1.790] |
| T2 | all | Static + time | 446 | 1.369 [1.076, 1.734] | 1.788 [1.345, 2.254] | -0.063 [-0.334, 0.069] | 0.106 [-0.141, 0.342] | 1.449 [1.125, 1.836] |
| T2 | all | Time only | 446 | 1.303 [0.999, 1.690] | 1.733 [1.281, 2.205] | 0.001 [-0.204, 0.107] | 0.153 [-0.132, 0.405] | 1.387 [1.046, 1.791] |
| T2 | all | Zero change | 446 | 1.322 [0.998, 1.722] | 1.743 [1.274, 2.245] | -0.010 [-0.114, -0.000] | undefined [undefined, undefined] | 1.393 [1.050, 1.797] |
| T2 | exact28 | Fit mean | 308 | 1.331 [0.976, 1.761] | 1.777 [1.251, 2.303] | -0.012 [-0.081, -0.006] | -0.150 [-0.327, 0.006] | 1.384 [1.042, 1.769] |
| T2 | exact28 | Static + time | 308 | 1.400 [1.091, 1.784] | 1.813 [1.358, 2.269] | -0.052 [-0.323, 0.066] | 0.038 [-0.235, 0.279] | 1.436 [1.126, 1.788] |
| T2 | exact28 | Time only | 308 | 1.363 [1.049, 1.767] | 1.785 [1.332, 2.260] | -0.020 [-0.271, 0.092] | 0.053 [-0.275, 0.358] | 1.379 [1.043, 1.762] |
| T2 | exact28 | Zero change | 308 | 1.359 [1.005, 1.779] | 1.784 [1.272, 2.315] | -0.019 [-0.135, -0.000] | undefined [undefined, undefined] | 1.420 [1.080, 1.806] |
| T1 | all | Fit mean | 582 | 6.519 [5.135, 7.952] | 7.772 [6.318, 9.137] | -0.057 [-0.280, -0.026] | -0.321 [-0.523, -0.055] | 6.649 [5.229, 8.104] |
| T1 | all | Static + time | 582 | 6.773 [5.348, 8.295] | 8.027 [6.569, 9.529] | -0.128 [-0.586, 0.138] | 0.061 [-0.277, 0.411] | 6.826 [5.393, 8.351] |
| T1 | all | Time only | 582 | 6.522 [5.135, 7.950] | 7.774 [6.332, 9.132] | -0.058 [-0.284, -0.029] | -0.308 [-0.501, -0.062] | 6.652 [5.231, 8.108] |
| T1 | exact28 | Fit mean | 308 | 6.717 [5.116, 8.392] | 7.931 [6.232, 9.511] | -0.073 [-0.378, -0.040] | -0.385 [-0.596, -0.093] | 6.546 [5.080, 8.073] |
| T1 | exact28 | Static + time | 308 | 6.963 [5.252, 8.727] | 8.246 [6.504, 9.915] | -0.160 [-0.632, 0.097] | 0.002 [-0.319, 0.370] | 6.724 [5.296, 8.310] |
| T1 | exact28 | Time only | 308 | 6.706 [5.077, 8.394] | 7.928 [6.242, 9.484] | -0.072 [-0.377, -0.040] | -0.363 [-0.555, -0.090] | 6.530 [5.066, 8.058] |

Mean and zero use fit-fold target mean and fixed zero, respectively. Time only and static + time use fold-fitted linear regressions. Zero-change applies to T2. Pooled R² below zero means greater squared error than the constant pooled observed mean for that cohort. Patient-macro MAE gives each contributing patient equal weight. The paired differences file uses the prespecified full-cohort winner for each task and identical patient resamples on aligned predictions. [Numeric metrics and CIs](baselines.csv) · [Paired MAE differences](paired_baseline_differences.csv)

## Label-informed ceiling references · not deployable: interpolated labels embed future clinic information

| Task | Cohort | Baseline | Days | MAE [95% CI] | RMSE [95% CI] | R² [95% CI] | Spearman [95% CI] | Patient-macro MAE [95% CI] |
|---|---|---|---:|---|---|---|---|---|
| T2 | all | C1 · past slope | 397 | 0.416 [0.289, 0.566] | 1.152 [0.780, 1.538] | 0.562 [0.475, 0.672] | 0.762 [0.691, 0.835] | 0.450 [0.306, 0.608] |
| T2 | exact28 | C1 · past slope | 269 | 0.419 [0.286, 0.561] | 1.127 [0.778, 1.431] | 0.602 [0.440, 0.709] | 0.758 [0.681, 0.831] | 0.406 [0.275, 0.543] |
| T1 | all | C2 · previous score | 557 | 0.389 [0.288, 0.506] | 0.570 [0.404, 0.722] | 0.994 [0.989, 0.997] | 0.997 [0.993, 0.998] | 0.399 [0.296, 0.519] |
| T1 | exact28 | C2 · previous score | 289 | 0.370 [0.265, 0.496] | 0.548 [0.363, 0.714] | 0.995 [0.988, 0.998] | 0.995 [0.984, 0.998] | 0.390 [0.289, 0.502] |

C1 extrapolates the last two strictly earlier observed scores over 28 days. C2 carries forward the last strictly earlier score. Their full-cohort coverage is 397 of 446 eligible T2 days and 557 of 582 eligible T1 days. Missing past visits cause the difference in denominators. These calculations have privileged access to the released curve and are excluded from comparator selection. [Reference metrics](ceiling_references.csv) · [Reference coverage and predictions](ceiling_oof.csv)

## Patient-level error and prediction patterns

![Patient MAE by baseline](../figures/phase_04/01_patient_mae.png)

Each point is one training patient's mean absolute out-of-fold error across available origins and repeats. For the leading T2 baseline the range is 0.292 points (ID 38) to 4.250 (ID 17). A pooled MAE alone hides that patient-to-patient variation. [Per-patient errors](patient_errors.csv)

![Predicted and observed scores](../figures/phase_04/02_time_predictions.png)

Each point is a time-only prediction for an unseen training patient in its outer fold. Time-only pooled R² was 0.001 for T2 and -0.058 for T1. The diagonal shows the spread of observed outcomes that a prediction based solely on recruitment time would need to reproduce.

![Distribution of signed errors](../figures/phase_04/03_progression_errors.png)

All panels use the same bins on the full T2 cohort. A negative error means the baseline underpredicted the released change. For zero-change the middle half of errors runs from -1.233 to 0.616 points. Absolute errors determine the primary metric, while the signed distribution shows the direction of misses. [Out-of-fold predictions](oof_predictions.csv)

## Verification and limitations

The causal audit rebuilt all 582 training days under 3 raw-data perturbations per day and compared all 122 registered features byte for byte. The archived timed run took 35.578 seconds, including input loading. Reruns print their live timings. The guard tests use synthetic paths and never open either real holdout table. [Benchmark](../../docs/phase_04_causality_benchmark.json) · [Checks](verification.json)

Only 25 patients support inference. Weekly recordings and repeated predictions share patient information. The bootstrap describes conditional uncertainty for these out-of-fold predictions and keeps the winning comparator fixed; it omits refitting and winner-selection uncertainty. Released labels are linear blends between clinical assessments. T2 measures motion along that curve and can cross a bend. Reference accuracy can follow directly from interpolation, and these data cannot verify accuracy for independently observed clinical change. Validation and test remain reserved for Phase 8. [Phase 5 checklist](phase_05_checklist.md)

## Reproduction

From the repository root with the pinned requirements installed, run `MPLBACKEND=Agg .venv/bin/python run_phase4.py`. The command verifies the protocol Git blob, checks the training input, executes the regression and causal checks and rebuilds all Phase 4 outputs twice. Generated CSVs carry a provenance line. Read them with `pd.read_csv(path, skiprows=1)`. [Output inventory and SHA-256 checksums](artifacts.json)

<!-- run-provenance {"config":{"backend":"Agg","configuration_source":"docs/evaluation_protocol.md","interval":"95% percentile","legitimate_methods":{"T1":["mean","time","static_time"],"T2":["mean","zero","time","static_time"]},"outer_folds":5,"partition":"train","patient_bootstrap":2000,"repeats":3,"seed":42,"task_definitions":{"T1":"motor_UPDRS","T2":"change_motor_UPDRS"}},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","git_revision":"refs/tags/phase-04^{commit}","libraries":{"Pillow":"13.0.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1"},"manifest_sha256":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d","protocol_commit":"de3862e130457e7a58ad41bc8ebe2149ec94ddba","protocol_sha256":"968c54cc2882eb9154ac456133560e8972e9ea499578e35b278b77d8c9e0f601","python":"3.12.16","source_sha256":{"phase4/baselines.py":"d9fbe30660a8c4ba538cd375944cbed87fab220a5e33ad982f7bb624706ed95c","phase4/causality.py":"4ddfd88c32228798b841fe804f9b4fc9d20c0b2bed1193820057d8ea981aac31","phase4/checks.py":"161c2d22edef2d075cac63ac065f76a27149946b6e713ccb6c4ee4e7ee1d4292","phase4/data.py":"2c6b635693e588a098966ec2774933f95a70324524f7de8d1e561f6ae27efbfd","phase4/metrics.py":"6c50b284501b5de24e83ab0edad64a8edb46c51621c0b2ba8f93157f105f6b80","phase4/outputs.py":"d975fdf986e001ee13bb62a925e0629a9a7dffead3dc3eb415bf0e661c13f8cf","run_phase4.py":"151e8d10b3bdc6127452aa9b593063662ee6fc9b65d5bf8bab1e3890305e16f4"},"train_table_sha256":"6f6aee8a03f82a6fff3e109f54b99f5bfb2820f5f90725f862cf4452f974547b"} -->

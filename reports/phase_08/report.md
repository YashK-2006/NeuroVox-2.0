# Phase 8 · Final evaluation on unseen patients

On the test patients the frozen T2 model missed the primary decision threshold against time alone. Its MAE difference was +0.020 points. The frozen T1 model missed the secondary decision threshold against the training mean, with a difference of +0.011 points. Test is the designated evaluation cohort. Validation is an independent secondary check. Pooling both partitions gives a descriptive estimate.

| Partition | Task | Patients | Days | Frozen MAE | Comparator MAE | Paired difference [95% CI] | Relative improvement | Numerical rule |
|---|---|---:|---:|---:|---|---|---:|---|
| test | T2 | 13 | 235 | 1.229 | time 1.209 | +0.020 [-0.134, +0.151] | -1.7% | Fail |
| test | T1 | 13 | 307 | 8.728 | mean 8.717 | +0.011 [-1.233, +1.104] | -0.1% | Fail |
| validation | T2 | 4 | 81 | 1.389 | time 1.604 | -0.215 [-0.381, -0.017] | +13.4% | Pass |
| validation | T1 | 4 | 101 | 3.790 | mean 5.244 | -1.454 [-3.256, +0.177] | +27.7% | Fail |
| pooled | T2 | 17 | 316 | 1.270 | time 1.310 | -0.040 [-0.173, +0.082] | +3.1% | Fail |
| pooled | T1 | 17 | 408 | 7.506 | mean 7.857 | -0.352 [-1.434, +0.620] | +4.5% | Fail |

MAE pools eligible days. The paired difference uses frozen minus comparator MAE on the same days. The rule requires at least 5% relative improvement and a paired upper confidence limit below zero. The interval uses 2,000 seed-42 bootstrap draws of whole patients. Validation and pooled rule values show the same arithmetic and have descriptive status. The exact-28 subset and alternative legitimate comparators are exploratory. [All paired comparisons](paired_comparisons.csv) · [Metrics and finite bootstrap counts](metrics.csv) · [Per-patient errors and coverage](per_patient.csv)

![Paired differences in motor UPDRS points](../figures/phase_08/01_paired_mae.png)

The T2 ElasticNet has 0 nonzero coefficients and predicts +0.174833 points for every input. Its error relative to time alone measures how this constant performed. It supplies no evidence that voice changed a progression prediction. The T1 result describes the exact serialized fit with the shared T2-selected configuration and task-specific coefficients. The Phase 5 T1 nested estimates describe a procedure selecting on T1 inside each outer split. Any advantage over a mean would describe the entire voice, time and demographic model. This comparison cannot isolate a causal effect or the contribution of voice alone.

## Fixed ranges in motor UPDRS points

| Partition | Task | Width | Patient-average coverage [95% cluster CI] | Individual coverage range | T2 fraction including zero |
|---|---|---:|---|---|---:|
| test | T2 | 6.884 | 100.0% [100.0%, 100.0%] | 100.0%–100.0% | 100.0% |
| test | T1 | 26.582 | 80.2% [60.9%, 96.8%] | 0.0%–100.0% | — |
| validation | T2 | 6.884 | 100.0% [100.0%, 100.0%] | 100.0%–100.0% | 100.0% |
| validation | T1 | 26.582 | 100.0% [100.0%, 100.0%] | 100.0%–100.0% | — |
| pooled | T2 | 6.884 | 100.0% [100.0%, 100.0%] | 100.0%–100.0% | 100.0% |
| pooled | T1 | 26.582 | 84.9% [70.3%, 97.6%] | 0.0%–100.0% | — |

The original full-precision training radius is centered on each frozen prediction. Coverage gives each patient equal weight, then each eligible day equal weight within that patient. The dashed line in the figure marks the nominal target. Inclusion of zero leaves the direction of change unresolved. [Fixed range results and denominators](intervals.csv)

![Coverage by patient for T1 and T2](../figures/phase_08/02_patient_coverage.png)

## Limits

The sample contains 13 test patients and 4 eligible validation patients for progression. Many days from the same person add little independent information about generalization. In particular, intervals from four validation clusters are unstable and can collapse at a boundary. Spearman correlation is undefined for constant predictions or outcomes. Undefined full-test Spearman entries were T2 frozen, T2 mean, T2 zero, T1 mean. R² and rank correlation can also be unstable in small samples. Bootstrap intervals exclude undefined draws and condition on the fixed predictors. Descriptive coverage gives no guaranteed patient-specific coverage.

Motor labels between clinic assessments are linear interpolations. The progression target describes a change along that released trajectory over a matched 24–32 day horizon. Accuracy for independently assessed clinical change and screening performance remain unknown. [Registration](../../docs/phase8_protocol.md) · [Predictions and errors](predictions.csv) · [Verification receipt](verification.json) · [Artifact ledger](artifacts.json)

<!-- run-provenance {"base_commit":"5820d626d5b917ec2ac584f5c9aa5350f8aa88d7","config":{"backend":"Agg","bootstrap_draws":2000,"comparators":{"T1":"mean","T2":"time"},"eligibility":"all and exact28","paired_ci_upper_below":0,"radii":{"T1":13.291123594646344,"T2":3.4421095571095575},"required_relative_improvement":0.05,"seed":42},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","input_sha256":{"data/processed/phase_03/train.csv":"6f6aee8a03f82a6fff3e109f54b99f5bfb2820f5f90725f862cf4452f974547b","docs/phase7_protocol.md":"429530ceb9ba6768e07900250078e0b194873e17ee17a7ff29a7ef448d8b07c9","models/phase_05/T1.joblib":"1b546840e427c43d1d18cf28745534fbc8fd1694820e69b9a6dfa7c254e51a16","models/phase_05/T2.joblib":"ff0324f3fc033634bb1741c8bbfcc38d78a6027d18da8360a0c48e474cb755aa","models/phase_05/frozen_config.json":"4db4a8d08a7b98c2b89d3b7696c3646cbcd47158b1a65e589d47ad5105d2b571","reports/phase_03/partition_counts.csv":"103c2affe34cde4cef0b88d90f4a3a5488d55949fa868ebc8fcd655dc29d6566","reports/phase_04/baselines.csv":"2a00dc64650b20a0b200c4d8057662b7ed8c02ee9c5e5e1a81e8616a2a3a7428","reports/phase_05/decision.csv":"e03f1b2ba5085f46851f5c2654dbd6da660a3ba451e0937da74d342cab8b1400","reports/phase_07/summary.csv":"ed295e9f86977abecea8e117a90570f4f60166a77c0ede13027c35caeaff22b1","split_manifest.csv":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d"},"libraries":{"Pillow":"13.0.0","joblib":"1.6.0","lightgbm":"4.7.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1","scikit-learn":"1.9.1","scipy":"1.18.1","threadpoolctl":"3.8.0"},"phase8_protocol_sha256":"b971cd8e2cc0b7e651600dc60b3b2bc9e13fc87ae40ca5c602fb4e698e9c3edf","pre_test_freeze_commit":"69b969530761a67fc6d9560bad4b01ef61d8db9d","python":"3.12.16","source_sha256":{"phase8/evaluation.py":"2ea289f91d8bb3d406e0f1823f4391164a9a1fafdc2a09818cedc04caad6e01a","phase8/reporting.py":"2aab880ed450324c2b1d3723966ce1cd5cb2d3e8b5eae194d006b3603d08ec72","run_phase8.py":"036ffeb9f30190c8582c058ada3ffecb82896709710257219fcd071c196d12e6"},"training_state_sha256":"5f5f140bb8a88503cf6e01e96be94931942f6b41ffd845daa7d7f4a193036460"} -->

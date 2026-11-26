# Phase 5 · Does voice improve prediction on unseen patients?

The primary REDUCED procedure did not pass the registered T2 decision rule. The table reports pooled out-of-fold error in motor UPDRS points. Positive relative improvement favors voice. A claim requires at least 5% improvement and a paired patient-cluster interval strictly below zero for voice MAE minus baseline MAE.

| Task | Phase 4 comparator | Comparator MAE | Voice MAE | Relative improvement | Paired difference [95% CI] | Adds value |
|---|---|---:|---:|---:|---|---|
| T2 | time | 1.3025 | 1.3122 | -0.74% | +0.0097 [-0.1085, +0.1250] | No |
| T1 | mean | 6.5191 | 7.8331 | -20.16% | +1.3140 [+0.0355, +2.9836] | No |

T2 uses 446 matched training origins. Secondary T1 uses 582 patient-days. The grid was registered before fitting. Within each outer fit partition, three grouped inner folds selected the family and settings by pooled MAE. The best configuration per family also generated separate REDUCED outer predictions. [Registration](../../docs/phase_05_plan.md) · [Decision values](decision.csv) · [Paired comparisons](paired_comparisons.csv)

## Models and ablations

| Inputs or family | Full-cohort T2 MAE | Full-cohort T1 MAE |
|---|---:|---:|
| COMPACT | 1.3244 | 7.5899 |
| FULL | 1.3282 | 7.5782 |
| REDUCED_elastic_net | 1.3074 | 6.9881 |
| REDUCED_lightgbm | 1.3247 | 7.1739 |
| REDUCED_random_forest | 1.3055 | 7.1123 |
| REDUCED_ridge | 1.4016 | 7.3348 |
| REDUCED_voice_time_static | 1.3122 | 7.8331 |
| time | 1.3025 | 6.5219 |
| today | 1.3264 | 7.1676 |
| today_history | 1.3285 | 7.6310 |
| today_history_time | 1.3200 | 7.5984 |
| today_time | 1.3261 | 7.1537 |

Time-only predictions come directly from Phase 4. FULL, REDUCED and COMPACT contain static and time variables. The today and history ablations use the REDUCED acoustic families. Each REDUCED family row tunes only that family inside the outer fit patients. Family, ablation and exact-horizon comparisons are exploratory. The primary procedure and final input set stay fixed regardless of their ranking. [Feature groups](features.json) · [Full metrics and patient-cluster intervals](metrics.csv)

## Patient variation and sensitivity


**T2.** Across 25 patients, 12 had lower MAE with voice. Patient-macro voice MAE was 1.3921 points. Individual voice MAEs ranged from 0.226 (ID 24) to 4.486 (ID 17). On 308 exact-28 origins the voice MAE was 1.3425 [0.9818, 1.7792]. Outer folds selected elastic_net in 8, random_forest in 6, lightgbm in 1.


**T1.** Across 25 patients, 10 had lower MAE with voice. Patient-macro voice MAE was 7.9355 points. Individual voice MAEs ranged from 1.509 (ID 42) to 20.466 (ID 36). On 308 exact-28 origins the voice MAE was 7.5924 [6.0095, 9.2142]. Outer folds selected random_forest in 5, ridge in 4, elastic_net in 4, lightgbm in 2.


The UCI release has no independently verified clinic visits. The verified-visit cohorts contain zero evaluable subjects, so their MAE and patient-level intervals are undefined. Clinical-history inputs are unavailable for the same reason. Retrospective candidate visits cannot supply this evidence. The label-informed ceiling references remain separate in the Phase 4 report. [Patient-level comparisons](paired_patient_errors.csv) · [Sensitivity status](real_visits.csv)

## Freeze and limits

The all-training grouped T2 selection froze **elastic_net** with {"alpha": 1.0, "l1_ratio": 0.5}. The same ordered REDUCED columns and configuration were used for two fits with distinct task targets and fold-independent final training preprocessing. The selection log includes 5366 fits, including nested, outer and final fits, and 0 recorded fit warnings. [Selection scores](selection.csv) · [Fit log](fit_log.csv) · [Frozen configuration and settings](../../models/phase_05/frozen_config.json)

The frozen T2 fit has zero nonzero coefficients and returns the same predicted change (+0.1748 points) at every input. There is no patient-specific variation for a later explanation to attribute. The T1 fit has 19 nonzero coefficients across the augmented inputs. [Serialized-fit checks](../../models/phase_05/fit_summary.json)

Nested estimates apply to the selection procedure. T1's nested procedure selects for T1, while its final fit shares the primary T2 configuration. Neither final fit has an independent performance estimate yet. Inference is limited to the training cohort and interpolated targets. T2 describes change on the released clinical curve. Patient-cluster intervals condition on the outer predictions and the fixed comparator. Phase 5 ends here.

<!-- run-provenance {"config":{"backend":"Agg","configuration_source":"docs/phase_05_plan.md","freeze_task":"T2","grid":[["ridge",{"alpha":10.0}],["ridge",{"alpha":1000.0}],["elastic_net",{"alpha":0.1,"l1_ratio":0.5}],["elastic_net",{"alpha":1.0,"l1_ratio":0.5}],["random_forest",{"min_samples_leaf":5}],["random_forest",{"min_samples_leaf":20}],["lightgbm",{"num_leaves":3}],["lightgbm",{"num_leaves":7}]],"inner_folds":3,"interval":"95% percentile","legitimate_methods":{"T1":["mean","time","static_time"],"T2":["mean","zero","time","static_time"]},"outer_folds":5,"partition":"train","patient_bootstrap":2000,"primary":"REDUCED_voice_time_static","repeats":3,"seed":42,"task_definitions":{"T1":"motor_UPDRS","T2":"change_motor_UPDRS"}},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","git_revision":"refs/tags/phase-05^{commit}","libraries":{"Pillow":"13.0.0","joblib":"1.6.0","lightgbm":"4.7.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1","scikit-learn":"1.9.1","scipy":"1.18.1","threadpoolctl":"3.8.0"},"manifest_sha256":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d","phase4_commit":"89ac688c5b3be8bb0eb1a688a785fc41268a60c2","protocol_commit":"de3862e130457e7a58ad41bc8ebe2149ec94ddba","protocol_sha256":"968c54cc2882eb9154ac456133560e8972e9ea499578e35b278b77d8c9e0f601","python":"3.12.16","registration_blob":"4d96a410da85cbfdd76c73792c70d1da126ab8d6","source_sha256":{"phase4/baselines.py":"d9fbe30660a8c4ba538cd375944cbed87fab220a5e33ad982f7bb624706ed95c","phase4/causality.py":"4ddfd88c32228798b841fe804f9b4fc9d20c0b2bed1193820057d8ea981aac31","phase4/checks.py":"161c2d22edef2d075cac63ac065f76a27149946b6e713ccb6c4ee4e7ee1d4292","phase4/data.py":"2c6b635693e588a098966ec2774933f95a70324524f7de8d1e561f6ae27efbfd","phase4/metrics.py":"6c50b284501b5de24e83ab0edad64a8edb46c51621c0b2ba8f93157f105f6b80","phase4/outputs.py":"d975fdf986e001ee13bb62a925e0629a9a7dffead3dc3eb415bf0e661c13f8cf","phase5/fit.py":"2f49efaeb1b6d80532fc8f99a43319df24008081fd2f355249e88ae736b64a43","phase5/models.py":"0560e46a7e58448e2f7badc875e4decbe2733868dea3987b223da0a635da07e7","phase5/nested.py":"701e117f442eedad408e2ab5ba1a37c7aafae03a42d5c60abb074a3cb05ec4fb","phase5/results.py":"52181528b41228444396df39e24cf779a3871e71405ae4ce8628af655710878d","run_phase4.py":"151e8d10b3bdc6127452aa9b593063662ee6fc9b65d5bf8bab1e3890305e16f4","run_phase5.py":"1cdbc03ad4e5c5777212c2ee23f8abbbcfcee4661f22d51d5714b42029108476"},"train_table_sha256":"6f6aee8a03f82a6fff3e109f54b99f5bfb2820f5f90725f862cf4452f974547b"} -->

# Phase 6 · Do voice changes track motor-score changes within patients?

All findings are exploratory and use the 25 training patients. Across the 32 planned comparisons, 0 met the circular-shift and Benjamini–Hochberg threshold of q ≤ 0.10. T1 measures co-movement around each patient's linear trend. T2 measures whether earlier acoustic change tracks subsequent change along the released motor-score curve.

## Where variation occurs

![Between-patient variance fractions and cluster intervals](../figures/phase_06/01_icc.png)

The one-way random-intercept ICC estimates the share of daily variation attributable to differences between patients. Horizontal lines give percentile intervals from 2,000 patient-cluster bootstrap draws. Across the voice measurements, the within-patient fraction ranged from 13.8% (DFA) to 69.0% (Jitter:RAP). The motor score ICC was 0.911, versus 0.232 for future change. A high ICC for levels can coexist with weak tracking of changes within an individual. [Variance components and intervals](icc.csv)

## Do the trajectories move together?

![Patient-average correlations with patient-cluster intervals](../figures/phase_06/02_associations.png)

Each dot averages patient-specific Pearson correlations with equal weight. T1 removes each patient's linear trend in elapsed time from both daily series. T2 uses the saved 28-day trailing slope and the matched future-minus-current score. A positive T2 correlation means more positive acoustic slopes coincided with larger subsequent changes in released UPDRS. T1 had 25 eligible patients and 582 paired days per feature. T2 had 23 eligible patients and 366 paired days per feature. Counts include patients with at least 10 usable pairs and two varying series. Each interval resamples eligible patients. Adjusted p-values use independent circular label shifts within patients and account for all 32 tests together.

| Daily measure | T1 mean r [95% interval] | T1 BH q | T2 mean r [95% interval] | T2 BH q |
|---|---:|---:|---:|---:|
| Jitter(%) | -0.009 [-0.116, +0.099] | 0.959 | -0.041 [-0.131, +0.045] | 0.937 |
| Shimmer | -0.096 [-0.208, +0.022] | 0.320 | -0.050 [-0.126, +0.024] | 0.910 |
| HNR | +0.017 [-0.104, +0.137] | 0.959 | -0.017 [-0.124, +0.081] | 0.959 |
| NHR | -0.002 [-0.121, +0.120] | 0.959 | -0.011 [-0.117, +0.084] | 0.959 |

Jitter showed little day-to-day correspondence with motor severity after accounting for each patient's trend. Shimmer showed a weak inverse association. Its correlation was negative in 16 patients and positive in 9, and its interval includes zero. Both noise measures, HNR and NHR, averaged close to zero on both tasks. For all four measures the interval for the association between the past voice slope and future score change includes zero.

Of 446 training days with a matched T2 outcome, 366 contributed to each slope comparison after requiring an available slope and sufficient pairs. The excluded patients were ID 31 (8 pairs), ID 32 (6 pairs). The association sample is smaller than the ICC sample because a T2 variance estimate only needs the outcome.

Patient-level directions and usable counts for every jitter and shimmer variant and the other measures are available alongside the results. A near-zero average can include patients with effects of opposite signs. [All planned associations](associations.csv) · [Patient-level correlations and exclusion reasons](patient_correlations.csv)

## What the frozen models use

The frozen T2 ElasticNet returned **0.1748329596412557 points** on all 582 input days. Population prediction variance was **0** and 0 coefficients were nonzero. Its intercept accounts for every prediction. [Frozen model checks](frozen_models.csv)

![T1 SHAP and grouped permutation importance](../figures/phase_06/03_t1_explanations.png)

For T1, exact linear interventional SHAP expresses each prediction as the training background mean plus contributions in motor UPDRS points. Contributions include the feature's missing indicator. The largest mean absolute contributions were sex (0.62 points), age (0.54 points), DFA__median_28d (0.44 points). For the prespecified example, patient 25 on day 3, the prediction was 24.76 against a background of 20.87 points. The largest signed contributions were age +0.76, DFA__median_28d +0.56, sex +0.45, RPDE__median_28d +0.39, RPDE__median_14d +0.38. [Local contributions](T1_local_shap.csv) · [Global contributions](T1_global_shap.csv) · [Linear SHAP method](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)

The largest increase in training MAE came from jointly shuffling **voice_history** (+0.688 points). The black segments cover the middle 95% of the seeded shuffle results. These shuffles can break relationships across groups and mix patients. They describe how the fitted model used its training inputs. Across 15 refits of the fixed configuration, feature-rank agreement had median Spearman 0.630 (range 0.137 to 0.892, 105 finite fold pairs). Shared fit patients across folds can raise apparent stability. Phase 5's voice procedure missed the registered baseline threshold. Attributions therefore describe model behavior with unestablished incremental predictive value. [Grouped permutation results](T1_group_importance.csv) · [Fold ranks](T1_fold_ranks.csv) · [Fold comparisons](T1_rank_agreement.csv) · [Refit log](T1_fit_log.csv)

## Interpretation and reproducibility

Home recordings occur on irregular days. An index shift preserves neighboring observations except at the wrap and can shift two patients' labels by very different amounts of calendar time. The shift test assumes approximate invariance to such rotations. Overlapping T2 horizons share parts of the same interpolated trajectory. The released daily scores blend neighboring clinic assessments, and linear detrending can leave a clinic-schedule bend or rounding noise. Among eligible patients the T1 detrended motor-score SD ranged from 0.00023 to 4.323 points. Uncertainty includes only the available training patients. Circular shifts and pointwise bootstrap intervals answer different questions. The release cannot establish whether these associations hold for independently measured clinical change.

Run `env -u PHASE8_UNLOCK .venv/bin/python run_phase6.py` from the repository root with the Phase 5 environment. The command verifies the locally tagged amendment, training population, frozen inputs, model outputs and SHAP additivity, then compares two complete builds byte for byte before publication. The held-out partitions remain locked. [Registered plan](../../docs/phase6_amendment.md) · [Verification receipt](verification.json) · [Checksums](artifacts.json)

<!-- run-provenance {"amendment_commit":"c3412bbde82299f9e1c2eeedb1e4352e2c65bf6e","config":{"backend":"Agg","bh_q":0.1,"bootstrap_draws":2000,"circular_shifts":2000,"exploratory":true,"group_permutations":100,"min_pairs":10,"partition":"train","plan":"docs/phase6_amendment.md","seed":42},"data_sha256":"f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39","git_revision":"refs/tags/phase-06^{commit}","input_sha256":{"data/processed/phase_03/features_registry.csv":"267c12f6e8f35c67840c9d846c80486396c4b7390c8b10eae57f7a1f432fa483","data/processed/phase_03/train.csv":"6f6aee8a03f82a6fff3e109f54b99f5bfb2820f5f90725f862cf4452f974547b","docs/evaluation_protocol.md":"968c54cc2882eb9154ac456133560e8972e9ea499578e35b278b77d8c9e0f601","docs/phase6_amendment.md":"fd19a50f387b9b79fd907c42ea8c98e388232f962cd817a3f4d6278e312d610a","models/phase_05/T1.joblib":"1b546840e427c43d1d18cf28745534fbc8fd1694820e69b9a6dfa7c254e51a16","models/phase_05/T2.joblib":"ff0324f3fc033634bb1741c8bbfcc38d78a6027d18da8360a0c48e474cb755aa","reports/phase_03/artifacts.json":"32ea3d4270bd3679a04e3cf02099c91456e1b59512718273e72454f2a6e083a2","reports/phase_03/partition_counts.csv":"103c2affe34cde4cef0b88d90f4a3a5488d55949fa868ebc8fcd655dc29d6566","reports/phase_04/artifacts.json":"8508086e8013b73460f61922655f426207b86e51e527b1fd34e63de9ed749d5d","reports/phase_04/folds.csv":"442215af799e30ac5974fe16a4405235869a003e73b1e621a80120edd0dc140d","reports/phase_05/artifacts.json":"2bfc8dd2681fa47d9a3cd23b85e1440f26330550e2fbdbc3b34aac6eeecea047","split_manifest.csv":"f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d"},"libraries":{"Pillow":"13.0.0","joblib":"1.6.0","lightgbm":"4.7.0","matplotlib":"3.11.2","numpy":"2.5.4","pandas":"3.1.1","scikit-learn":"1.9.1","scipy":"1.18.1","threadpoolctl":"3.8.0"},"python":"3.12.16","source_sha256":{"phase6/explanations.py":"d3a547b842a54f18fa96662c991d2b4b2d41a13bae2d1f341d5fae7f98513769","phase6/reporting.py":"4090a7edb76a518ca059b5a98efdb996e775f69bcba2b6280020c2fa676d4afa","phase6/statistics.py":"b36de0eec867ec6e2f462ab01cd3ecb1940b6c79d9070cf0dc575ee426ae30b4","run_phase6.py":"a75e59bdb77026e7d1ea0933c82c91c0a23a8f149ccc1f06476e5d6796a88dd2"}} -->

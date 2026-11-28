# Italian-trained acoustic classifier • Exploratory internal evaluation

A separate logistic regression was fitted on **60 real Italian sustained /a/ takes from 28 linked speakers** (15 PD and 13 older controls). The median imputer, standardization and logistic head were fitted on the Italian training partition using pitch, local jitter, local shimmer, and HNR. Each speaker had total weight one. All takes and visits belonging to that key stayed in the same partition. The fixed zero log-odds cutoff was registered before fitting.

| Partition | Model | Scored / eligible | TN/FP/FN/TP | Sensitivity | Specificity | Balanced accuracy (95% CI) | ROC AUC |
|---|---|---|---|---:|---:|---:|---:|
| test | Italian acoustic | 14/14 | 6/1/1/6 | 85.7% | 85.7% | 85.7% (64.3%–100.0%) | 0.959 |
| test | Italian training prior | 14/14 | 0/7/0/7 | 100.0% | 0.0% | 50.0% (50.0%–50.0%) | 0.500 |
| test | Frozen PC-GITA (cached) | 14/14 | 3/4/7/0 | 0.0% | 42.9% | 21.4% (7.1%–42.9%) | 0.061 |
| validation | Italian acoustic | 5/5 | 2/0/0/3 | 100.0% | 100.0% | 100.0% (100.0%–100.0%) | 1.000 |
| validation | Italian training prior | 5/5 | 0/2/0/3 | 100.0% | 0.0% | 50.0% (50.0%–50.0%) | 0.500 |
| validation | Frozen PC-GITA (cached) | 5/5 | 1/1/2/1 | 33.3% | 50.0% | 41.7% (0.0%–83.3%) | 0.167 |

The Italian-trained model identified 6 of 7 PD speakers and 6 of 7 controls on its local test partition. The prior baseline reflects the composition of the Italian training speakers. The original PC-GITA scores in the table come from the previously sealed external decisions. Both comparisons use the same first take and eligible speakers within a partition. Intervals resample speakers by diagnosis with seed 42 and 2,000 draws. Small classes produce coarse uncertainty estimates; perfect classification in such a class gives a degenerate percentile interval.

The recorded sample rates differ by group. Older-control takes were recorded at 16000 Hz; PD takes include 16000, 44100 Hz. All clips were converted to the common analysis rate before measuring them. Differences in acquisition could still influence the learned features. These results do not isolate a biological cause.

This is internal performance within one Italian acquisition corpus. The complete cohort had already been used to report the frozen PC-GITA model's external performance when this follow-up was requested. These speakers were withheld from the Italian fit, but this follow-up is exploratory. Validation on new independently collected speakers is still outstanding. The app continues to display screening unavailable.

[Split counts](split.csv) · [Performance table](performance.csv) · [Training receipt](verification.json) · [Training protocol and command](../../docs/italian_local_training.md) · [Original external evaluation](../italian_validation/report.md)

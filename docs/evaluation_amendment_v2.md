# Amendment v2 · Expanded Phase 5 training search

This amendment is written in response to the request to improve voice prediction after observing the original Phase 5 failure. The outer training-CV results have already been seen, so this extension is exploratory. Protocol-v1, its comparison thresholds, the original reports and frozen models retain their meaning.

Use the same REDUCED features, task definitions, seed-42 inner/outer patient assignments, fold preprocessing, pooled MAE selection and paired patient bootstrap. Expand to exactly 20 configurations per family, counting the original two. Reuse the grids for both tasks. The executable grid in phase5_extension/grid.py is frozen with this amendment before running it.

Ridge explores a wider range of shrinkage. ElasticNet explores alpha and L1 ratios. Random Forest explores leaf size, available-feature fraction and squared versus absolute loss. LightGBM explores leaf complexity, iteration count and squared versus absolute loss. Absolute-loss fits are included because the primary metric is MAE. No feature transformation, partition, baseline or score definition is changed. An increased search can overfit the small inner patient cohort.

Within each outer fold choose the overall configuration and each family's configuration solely by inner pooled MAE, with grid-order ties. Evaluate the selected models once on that outer fold. Report the registered comparison for the overall procedure separately for T1 and T2. Retain all outcomes, including failures. Do not continue modifying the grid in response to these results.

No fit on holdout patients is permitted. This extension stops after the report, tests and a local commit. The original frozen Phase 5 models remain the release candidates until a subsequent decision about model freezing. Report evidence of improvement only where it exists, and preserve the distinction between lower point error and the original joint improvement/interval criterion.

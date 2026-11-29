| Model | Real evaluation cohort | Scored/enrolled | Accuracy | Sensitivity | Specificity | Balanced accuracy [95% CI] | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---|
| A | Figshare test | 24/24 | 54.2% | 58.3% | 50.0% | 54.2% [33.3%, 75.0%] | 6 / 6 / 5 / 7 |
| B | Figshare test | 24/24 | 50.0% | 41.7% | 58.3% | 50.0% [29.2%, 70.8%] | 7 / 5 / 7 / 5 |
| C | Figshare test | 24/24 | 54.2% | 58.3% | 50.0% | 54.2% [33.3%, 75.0%] | 6 / 6 / 5 / 7 |
| baseline | Figshare test | 24/24 | 50.0% | 0.0% | 100.0% | 50.0% [50.0%, 50.0%] | 12 / 0 / 12 / 0 |
| A | Figshare validation | 8/8 | 50.0% | 25.0% | 75.0% | 50.0% [25.0%, 75.0%] | 3 / 1 / 3 / 1 |
| B | Figshare validation | 8/8 | 50.0% | 25.0% | 75.0% | 50.0% [25.0%, 75.0%] | 3 / 1 / 3 / 1 |
| C | Figshare validation | 8/8 | 50.0% | 25.0% | 75.0% | 50.0% [25.0%, 75.0%] | 3 / 1 / 3 / 1 |
| baseline | Figshare validation | 8/8 | 50.0% | 0.0% | 100.0% | 50.0% [50.0%, 50.0%] | 4 / 0 / 4 / 0 |

A used 49 real recordings from 49 speakers (25 control, 24 PD). B used 5,999 distinct generated recordings per class and zero real Figshare speakers. C used both pools. Each scaler and regression received total sample weight 49. Real speakers contributed equally within each class. All 12,079 local WAVs yielded finite measurements. Both classes had zero abstentions in validation and test. Each Figshare participant supplied one take, so repeatability is unmeasured. The baseline always predicted control.

The Figshare v1 metadata and workbook identify Sample ID, Label, Age and Sex. Diagnosis used the workbook's HC or PwPD label, verified against the folder. The 81 real WAVs matched the frozen real-file hashes, 8-kHz mono float, 1.52–7.21 seconds. All 11,998 generated WAVs matched the previous BigVSAN inventory by decoded signal, original file hash, class and filename. They are mono 24-kHz 16-bit PCM, 0.48 seconds. Across the four folders there were zero duplicate decoded signals. The author's Zenodo 17753641 source readme identifies PC-GITA as conditioning audio. The archived donor tokens matched 50 PC-GITA speakers per class. Figshare comes from a separate telephone study. A complete generator-pretraining roster and cross-study identity linkage are unavailable. Independent performance is unknown.

The three evaluation fits used only training data. The test and validation partitions had previously been examined in other NeuroVox experiments. A and C made identical decisions for all 24 test speakers. The paired class-stratified bootstrap difference was 0.0 points [0.0, 0.0] because every resampled pair had identical correctness. The result is inconclusive about augmentation on new speakers.

From the project root reproduce with `OPENBLAS_NUM_THREADS=1 .venv-phase9/bin/python -m augmentation.bigvsan_short`. protocol.md records windowing, inputs and weighting. inventory.csv, flow.csv and evaluation.json give measured counts and results. The private run directory at ~/.local/share/neurovox/bigvsan-short-v1/ contains manifest.csv (speaker assignments), features.sqlite (resumable cache), measurements.csv (boundaries, features and failures), held_out.csv (scores), and the four fitted pipelines. Reload parity was checked against a saved original-WAV score. The fourth fit used 81 real speakers and 11,998 generated clips after saving evaluation. Its independent performance has yet to be measured.

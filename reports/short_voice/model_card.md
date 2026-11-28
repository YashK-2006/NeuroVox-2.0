# Offline PC-GITA short-vowel research models

**Intended use.** Compare sustained-vowel representations in the shortened release. The positive class is a speaker labelled PD in the source corpus. No clinical diagnosis or live microphone decision is supported.

**Fits.** 60 training speakers, 180 real takes. Model A uses Pitch, Jitter, Shimmer, HNR; Model B uses 768 frozen WavLM coordinates. Both heads use median imputation, standardization and L2 logistic regression. A requires at least two and at least half its selected inputs; B requires a finite pooled vector. Scores are uncalibrated log-odds. Thresholds are 0 and 0. Speaker scores average usable take logits.

**Evaluation.** 30 test speakers, 90 takes, 0.48 s files. Speaker coverage A 30/30, B 30/30. Balanced accuracy A 0.633 (0.467–0.800), B 0.533 (0.367–0.700). Generative source derivatives were excluded. PD-labelled voices and control voices came from the same research corpus. The small test set, acquisition differences, unstable take decisions and absent external microphone calibration limit transfer. [Full metrics and limitations](report.md)

# Figshare screening and synthetic augmentation experiment

The Figshare test metrics apply only to speakers whose recording passed the Phase 9 quality and sustained-vowel checks. Unusable clips are abstentions.

| Source | Class | Split | Candidates | Usable |
|---|---|---|---:|---:|
| BigVSAN | HC | train | 5999 | 0 |
| BigVSAN | PD | train | 5999 | 0 |
| Figshare | HC | test | 12 | 5 |
| Figshare | HC | train | 25 | 6 |
| Figshare | HC | validation | 4 | 3 |
| Figshare | PD | test | 12 | 3 |
| Figshare | PD | train | 24 | 5 |
| Figshare | PD | validation | 4 | 1 |

## Real-speaker results

Model A used 11 real and 0 generated training clips. The frozen log-odds threshold was -0.5. On usable test speakers it produced 3 true positives, 0 false negatives, 2 true negatives and 3 false positives.

- sensitivity = 1.000
- specificity = 0.400
- balanced accuracy = 0.700
- roc auc = 0.733

No compatible generated clips; B would duplicate A.

The source ZIP packages real PC-GITA control and PD archives. The nested archive under synthetic_signals matches the real PD archive byte-for-byte. The authors separately distribute the generated WAVs as tagged GitHub assets. The release text describes 1,000 generated clips per class. The table reports all actual audio members after excluding macOS sidecars. Generated assets were candidates solely for training. There is no synthetic test score.

The generated WAV headers specify mono signed 16-bit PCM at 24 kHz. Every clip is 11,520 samples (0.48 seconds). Phase 9 requires at least 0.70 seconds of continuous voicing. Signal-level checks run first, so some short clips report low level. Figshare distributes mono float WAVs at 8 kHz. The recording filenames match the demographic workbook’s Sample ID and label, with one recording per participant as described in the study.

## Accepted training examples

| Class | Segment (s) | Median voiced pitch (Hz) | Jitter (%) | Shimmer (%) | HNR (dB) | NHR (ratio) |
|---|---:|---:|---:|---:|---:|---:|
| HC | 0.605–3.605 | 111.38 | 0.402 | 7.204 | 15.67 | 0.03320 |
| PD | 0.504–3.504 | 190.77 | 0.472 | 6.056 | 19.46 | 0.01601 |

The small validation and usable test cohorts, telephone channel and high retake rate limit the result. The study supplies no live microphone screening validation. The app displays **Screening unavailable**.

[Quality exclusions](quality.csv) · [Formats](formats.csv) · [Evaluation and nested archive inventory](evaluation.json) · [Protocol and commands](../../docs/figshare_augmentation.md)

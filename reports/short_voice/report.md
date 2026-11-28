# NeuroVox 2.0 • Short sustained /a/ experiment

All 300 original recordings yielded pitch, local jitter, local shimmer, HNR and NHR. On 30 previously unseen corpus speakers, the acoustic model reached 63.3% balanced accuracy and frozen WavLM reached 53.3%. The acoustic result has a wide speaker-bootstrap interval (46.7%–80.0%). Most clips contained 0.44 s of continuous voicing. The result specifically for naturally occurring 0.20–0.30 s intervals remains uncertain.

## Audio and independence

The original snapshot and the three nested ZIPs matched the published project checksums. We read loose WAVs and ZIP members, excluded AppleDouble sidecars, checked raw SHA-256 and hashed channel-preserving decoded samples together with sample rate and channel count. Of 12,898 file occurrences, 600 were exact copies. There were 0 additional same-signal/different-header copies and 0 unresolved distinct waveforms. The archive in the synthetic folder has the same SHA-256 as the real PD archive.

The real archives contain 100 cohort-prefixed speaker IDs. Each label is supported by its source archive and the filename cohort token. Each speaker token has separately numbered takes of vowel /a/, consistent with the original corpus protocol. The extract has no independent identity crosswalk or clinical chart linkage. No other vowels or tasks occurred among the real files. The tagged generated assets contain 5,999 control-like and 5,999 PD-like clips, although the Zenodo text describes 1,000 per group. Their filenames reference source takes and synthesis iterations. Only real recordings entered either model. [Release](https://zenodo.org/records/17753641) · [Generated assets](https://github.com/ardominguezm/parkinson-tda-rmt-spectral/releases/tag/v1.0.0-synthetic-data) · [Original PC-GITA protocol](https://aclanthology.org/L14-1549/)

| Partition | Class | Speakers | Distinct takes |
| --- | --- | --- | --- |
| test | HC | 15 | 45 |
| test | PD | 15 | 45 |
| train | HC | 30 | 90 |
| train | PD | 30 | 90 |
| validation | HC | 5 | 15 |
| validation | PD | 5 | 15 |

The prior Figshare test evaluated a different corpus. It assessed the live duration gate on these PC-GITA archives but did not fit or test a short-clip PC-GITA head. No existing PC-GITA speaker split was found. The private manifest uses the complete cohort-prefixed token to disambiguate overlapping numbers. The fixed split preceded the pilot. [Inventory and hashes](inventory.json) · [Audio formats](inventory_formats.csv) · [Registered protocol](../../docs/short_voice_protocol.md)

## What the signal supported

The natural 0.20–0.30 s test subset had 2 takes from 1 PD speaker(s) and 0 from controls. Balanced accuracy for that duration band is therefore undefined. [Counts by split and class](natural_short_intervals.csv)

All originals were mono signed 16-bit PCM at 24 kHz, with 11,520 samples each. File duration was 0.48 s. Detected continuous voicing ranged from 0.18 to 0.44 s (median 0.44 s); 236/300 reached the maximum. Only 8 original takes fell between 0.20 and 0.30 s inclusive, and 1 fell below 0.20 s. The frame detector needs signal on both sides of its pitch estimate, so the file can contain periodic sound beyond the selected frame boundaries.

![File duration versus longest voiced duration](durations.png)

The live app calls `phase9.acoustics.prepare` after decoding. It tests both file duration and the longest Praat-voiced run against MIN_VOICED before the vowel check. The offline path uses the release task annotation, bypasses the live quality gates, and calls the original `measure` with explicit sample boundaries. The group measurement routine can raise before returning partial results; independent recovery preserves finite features when that happens. The private feature table records the actual input duration per measurement and diagnostic frame, pulse and pair counts. The reported duration is the supplied interval; individual Praat algorithms use different internal frames and eligible periods. [Measurement schema and settings](schema.md)

| Measure | Control takes defined | PD takes defined | Repeat speakers (development) | Median absolute take difference | Difference / clip IQR |
| --- | --- | --- | --- | --- | --- |
| Pitch | 150/150 | 150/150 | 70 | 7.387 Hz | 0.11 |
| Jitter | 150/150 | 150/150 | 70 | 0.1757 % | 0.49 |
| Shimmer | 150/150 | 150/150 | 70 | 1.88 % | 0.55 |
| HNR | 150/150 | 150/150 | 70 | 2.835 dB | 0.42 |
| NHR | 150/150 | 150/150 | 70 | 0.02153 ratio | 0.46 |

Pitch had the smallest typical take difference relative to its population spread. Jitter and shimmer were more variable; for percentage-valued features, differences are percentage points. HNR and NHR moved strongly in opposite directions (development Spearman ρ = -0.908). NHR uses a framewise inverse ratio and remains measurable. The training-only stability and redundancy rule retained Pitch, Jitter, Shimmer, HNR. WavLM received exactly the same voiced intervals on all matched takes.

![Availability by development group and voiced duration](availability.png)

Each populated cell shows defined takes over eligible takes. The small denominators in the shortest bins limit conclusions about very brief voice. Availability by admissible period-pair count and the number of speakers contributing at least one valid value are in [availability.csv](availability.csv).

![Differences across repeated takes](repeatability.png)

Each speaker contributed one median absolute pair difference across their takes. The differences measure same-corpus repeat variability; longer recordings from other visits or devices could behave differently. [All measures and quartiles](repeatability.csv)

The training pilot covered 18 original takes. All five core features were defined on 18. The first pilot take in each group gives the following measured values.

| Class | Voiced s | Pitch (Hz) | Jitter (%) | Shimmer (%) | HNR (dB) | NHR (ratio) |
| --- | --- | --- | --- | --- | --- | --- |
| PD | 0.36 | 91.43 | 0.6294 | 10.54 | 11.74 | 0.1016 |
| HC | 0.44 | 222 | 0.2958 | 6.261 | 17.51 | 0.02502 |

The marked pulses were inspected against the selected waveform and voiced frames. Every real clip supplied the core measures, so there is no unsuccessful real extraction to illustrate. The unsuccessful control in the figure is constructed silence. The shortest real example shown would trigger a live retake.

![Original samples, selected intervals, pulse marks and silence control](waveforms.png)

Development controls had median level -38.3 dBFS, versus -32.9 dBFS for PD. The live low-level criterion flagged 13 control and 0 PD development takes. There were 0 clipped development recordings by the app rule. Development controls had 14–126 admissible successive period pairs per take and PD had 28–125. Every core measurement was available even in the sparsest observed bands. The upper 1% of jitter ranged from 2.33% to 3.62%; 1 of those takes showed an octave-like frame jump somewhere in the file. This flags tracking for review, without establishing why a measurement is extreme. Level, duration, pulse counts, labels and identifiers were excluded as explicit predictors. An encoder can still respond to recording level or channel differences. [Extremes](extremes.csv) · [Quality diagnostics](signal_quality.csv)

## Centered crop sensitivity on development takes

| Crop (s) | Qualifying HC / PD | Common HC / PD | Median absolute change from full run, shimmer (HC / PD, pp) | HNR (HC / PD, dB) |
| --- | --- | --- | --- | --- |
| 0.20 | 105 / 104 | 104 / 101 | 0.64 / 0.83 | 0.91 / 1.17 |
| 0.25 | 104 / 101 | 104 / 101 | 0.47 / 0.64 | 0.74 / 0.91 |
| 0.30 | 104 / 101 | 104 / 101 | 0.40 / 0.41 | 0.59 / 0.74 |

Every crop comparison uses the same takes that qualified at the longest crop. Shorter excerpts can shift the estimate even within the same utterance. This analysis evaluates measurement sensitivity to cropping. A classifier restricted to 0.20–0.30 s on a sufficiently large independent speaker cohort remains unevaluated. [All crop results](matched_windows.csv)

## Training and final evaluation

Both L2 logistic heads fit 180 real takes from 60 training speakers with equal total speaker weights. The acoustic fit used 4 measurements. B used 768 final-layer coordinates from frozen WavLM Base, averaged over 8–21 valid frames per take. Its 94,381,936 encoder parameters stayed frozen. The saved checkpoint requests 16 kHz with amplitude normalization disabled. A true-length forward pass removed transport padding before group normalization; the batch check gave a maximum difference of 0. These embedding coordinates have no clinical feature names. [Pinned checkpoint](https://huggingface.co/microsoft/wavlm-base/tree/efa81aae7ff777e464159e0f877d54eac5b84f81)

The validation partition contained 10 speakers. Both fits retained the prespecified zero log-odds threshold. The five training-speaker folds and validation metrics are recorded in the [training log](training_log.csv). The saved freeze precedes final scoring. Speaker scores average log-odds across usable takes.

| View | Model | Scored / eligible | TN / FP / FN / TP | Sensitivity (95% CI) | Specificity (95% CI) | Balanced accuracy (95% CI) | AUC (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| speaker | Praat + logistic | 30/30 | 10 / 5 / 6 / 9 | 0.600 (0.333–0.867) | 0.667 (0.400–0.867) | 0.633 (0.467–0.800) | 0.729 (0.529–0.893) |
| speaker | WavLM + logistic | 30/30 | 6 / 9 / 5 / 10 | 0.667 (0.400–0.867) | 0.400 (0.133–0.667) | 0.533 (0.367–0.700) | 0.618 (0.400–0.827) |
| speaker | Training prior | 30/30 | 15 / 0 / 15 / 0 | 0.000 (0.000–0.000) | 1.000 (1.000–1.000) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |
| take | Praat + logistic | 90/90 | 30 / 15 / 16 / 29 | 0.644 (0.444–0.822) | 0.667 (0.489–0.844) | 0.656 (0.522–0.778) | 0.696 (0.528–0.845) |
| take | WavLM + logistic | 90/90 | 18 / 27 / 17 / 28 | 0.622 (0.467–0.778) | 0.400 (0.267–0.556) | 0.511 (0.411–0.611) | 0.563 (0.428–0.698) |
| take | Training prior | 90/90 | 45 / 0 / 45 / 0 | 0.000 (0.000–0.000) | 1.000 (1.000–1.000) | 0.500 (0.500–0.500) | 0.500 (0.500–0.500) |

Both models scored all 30 eligible speakers and all 90 eligible takes on identical intervals. Unscored speakers were HC 0, PD 0 for A and HC 0, PD 0 for B. WavLM recovered 0 additional recordings. For each class, recovered-correct, recovered-incorrect and remaining unavailable were all zero. The training prior predicted control on ties. The intervals resample independent speakers, retaining each person's takes. Raw take confusion counts and speaker-weighted take metrics are both provided. [All cohorts and denominators](performance.csv) · [Recovery counts](recovery.csv)

![Class confusion and abstentions](confusion.png)

The acoustic model missed 6 PD speakers and called 5 controls positive. WavLM missed 5 PD speakers and called 9 controls positive. The paired WavLM-minus-acoustic difference in speaker balanced accuracy was -10.0 percentage points (95% interval -30.0 to 10.0). The interval permits an advantage in either direction. [Paired speaker and take comparisons](paired.csv)

![Model coverage by class and prediction level](coverage.png)

Every test speaker had sufficient evidence for both models under these offline rules. Replacing the 0.70 s gate recovered measurements equally across groups. Predictions across takes disagreed for 12/30 acoustic-model speakers and 21/30 WavLM speakers. This matters when someone submits a single “ah.” [Disagreements by class](disagreement.csv)

![Signed acoustic feature contributions](contributions.png)

For the scored take nearest the median acoustic score, Pitch moved the score toward control (-0.0765 log-odds) and HNR moved it toward PD (+0.0458). Adding the intercept +0.0029 to all contributions reproduced the decision score -0.0187 to an absolute error of 3.5e-18. These are fitted model contributions for this example. [Contribution table](contributions.csv)

## Implications

Short annotated vowels contain measurable acoustic information. The acoustic model showed modest within-corpus discrimination; WavLM brought no coverage gain here. The small number of short natural intervals, repeated-take disagreements, corpus-specific recording conditions, and limited test cohort constrain claims about screening. Prospective testing would need independent speakers recorded through the intended microphones, enough natural very short intervals in each class, and prespecified coverage, sensitivity and specificity. A probability would additionally require calibration and independent evaluation at single-recording level. Live screening remains unavailable.

[Model card](model_card.md) · [Verification](verification.json) · [Commands and private output map](../../docs/short_voice_run.md)

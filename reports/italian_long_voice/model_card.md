# NeuroVox 2.0 · one sustained Italian /a/

The app-protocol experiment scored five of 13 test speakers. The exploratory acoustic model classified all five as PD, as did the training-prevalence baseline. The main obstacle arose before fitting. The app accepted one older control among 13 training controls, making the registered grouped regularization search infeasible.

## Corpus and independence

Giovanni Dimauro and Francesco Girardi's *Italian Parkinson's Voice and Speech* is distributed under CC BY 4.0. This run used the local extraction of the public mirror at revision `26008aa5918bf294bb3bd3fd4095ba69f01d4178`. All 99 /a/ file hashes and channel-preserving decoded hashes matched the registered mirror inventory. Its archive SHA-256 is in the verification receipt. The publisher's landing page supplies the license and requests citation of the acquisition study. Publisher-to-mirror byte identity could not be independently authenticated. [Release](https://doi.org/10.21227/aw6b-tg17) · [Mirror](https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/tree/26008aa5918bf294bb3bd3fd4095ba69f01d4178) · [Acquisition study](https://doi.org/10.1109/ACCESS.2017.2762475)

| Source cohort | Rostered people | Eligible people | Eligible real /a/ takes |
|---|---:|---:|---:|
| Older healthy controls | 22 | 22 | 44 |
| Parkinson's disease | 25 | 23 | 47 |
| Young healthy controls | 15 | 0 | 0 |

Two possible repeated PD identities depended on reordering letters in the person code. Excluding both removed eight recordings. One exact-code repeat remained grouped. The 91 eligible takes had distinct decoded signals. The registered overlap audit compared real PC-GITA and Figshare audio and generated-file hashes. The current mirror extraction also passed comparison against other Italian tasks. Exact hashes detect copies but cannot identify a re-recorded participant across independent corpora. NeuroVoz remains reserved for future external evaluation. [Inventory](inventory.csv) · [Verification](verification.json)

Both analyses were recorded before this run opened Italian predictions. Prior studies had already evaluated these speakers. The app study inherited the historical stratified split, with one uncertain PD identity removed from training and one from test. The existing PC-GITA and Italian test speakers contributed zero observations to model selection. All repeats stayed with their speaker. [Protocol](../../docs/italian_long_voice_protocol.md)

## Single-recording results

For the app endpoint, each speaker contributed the **entire VA2 from their earliest visit**. VA2 was intended as a five-second hold, the closest available task to the app's comfortable 2–4 second instruction. One validation speaker lacked VA2. Missing or rejected takes produce “insufficient recording quality.” Every rejected available primary failed the app's open-vowel check.

| Partition | Enrolled HC / PD | Scored HC / PD |
|---|---:|---:|
| Training | 13 / 14 | 1 / 7 |
| Validation | 2 / 3 | 0 / 2 |
| Test | 7 / 6 | 3 / 2 |

The registered logistic model completed zero regularization folds. After this training-only finding and before validation or test scoring, an amendment fixed C=1 for an exploratory fit. Standardization and L2 regression used the eight accepted training primaries. The prevalence baseline used all 27 training speakers (14 PD). The separate standardized age/sex baseline used 19 training speakers with complete demographics. All three used a strict positive decision threshold on log-odds. The acoustic model received only pitch, jitter, shimmer and HNR. Validation yielded two PD scores, both positive, and zero control scores, leaving validation balanced accuracy undefined. [Amendment](../../docs/italian_long_voice_amendment.md) · [Quality failures](quality.csv)

| Analysis | Scored / enrolled | TN / FP / FN / TP | Sensitivity | Specificity | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Exploratory Italian acoustic, test | 5/13 | 0 / 3 / 0 / 2 | 100% | 0% | 50% |
| Italian training prevalence, same test speakers | 5/13 | 0 / 3 / 0 / 2 | 100% | 0% | 50% |
| Age and sex, same test speakers | 5/13 | 0 / 3 / 1 / 1 | 50% | 0% | 25% |
| Frozen PC-GITA acoustic, external VA1 | 45/45 | 11 / 11 / 19 / 4 | 17.4% | 50.0% | 33.7% |
| Frozen PC-GITA prior, external VA1 | 45/45 | 22 / 0 / 23 / 0 | 0% | 100% | 50% |

The acoustic test denominators were two scored PD and three scored controls. Exact 95% binomial intervals were 15.8–100% for sensitivity and 0–70.8% for specificity. Combining simultaneous class bounds gives a conservative 95% balanced-accuracy interval of 5.6–88.4%. The registered stratified bootstrap returned 50–50% for balanced accuracy because every resample preserves the all-positive decision pattern. The conservative interval shows how little the sample constrains generalization. All metrics condition on scoring. [Performance and intervals](performance.csv) · [Class coverage](coverage.csv)

The frozen short-voice comparison used the earliest VA1 and the existing Italian adapter. It resampled to 24 kHz and centered a 0.48 s window on the longest voiced interval. The original pitch tracker, minimum of two finite inputs, imputer, scaler, fitted coefficients and zero threshold then applied. Re-extraction reproduced saved primary scores to absolute tolerance 1e−12. All 22 HC and 23 PD primaries passed this model's quality criterion. Its 95% stratified participant-bootstrap intervals were 4.3–34.8% for sensitivity, 27.3–72.7% for specificity and 20.4–47.1% for balanced accuracy. Its take, recording segment and quality criteria differ from the app study, so these rows do not estimate a paired improvement from retraining.

## Measurement and audit

The app accepts mono/stereo WAV up to 30 s and 12 MiB at 8–96 kHz. It averages channels, rejects mono RMS below −50 dBFS or at least 0.5% of frames with any channel at absolute amplitude ≥0.99, and requires a verified sustained /a/ and at least 0.70 s of continuous voicing. It measures the middle of the longest voiced run, capped at three seconds. Pitch uses positive autocorrelation frames (60–600 Hz, 10 ms step). The study requires ten periodic cross-correlation pulses, finite median pitch (Hz), local jitter (%), local shimmer (%) and mean HNR (dB). Undefined required measurements trigger abstention. Period limits are 0.8/600 to 1.25/60 seconds, maximum period factor 1.3, maximum amplitude factor 1.6. NHR is the mean of 10^(−HNR_frame/10) across valid frames. HNR alone enters the model. The manifest and measurement outputs retain source, boundaries, pulse counts and other available Phase 9 measures for audit. [Extractor settings](verification.json)

Older controls had a median known age of 68 (16/22 matched) and PD speakers 67 (19/23 matched). The groups had 10/22 and 14/23 male speakers respectively. Median available primary duration was 6.06 s for controls and 5.89 s for PD. All recordings were mono. All 22 control primaries were 16 kHz, while eight of 22 available PD primaries were 44.1 kHz. Microphone identity was unavailable per take. Recording conditions and differences in app acceptance limit interpretation. [Cohort audit](cohort_audit.csv) · [Formats](formats.csv)

Each point in the figure represents one accepted primary per speaker. Across the test set, both takes passed for two controls and two PD speakers. Decisions agreed in all four pairs. Nine test speakers could not contribute a scored pair. The validation set contributed one agreeing PD pair. [Jitter and shimmer distributions](perturbation.csv) · [Repeat agreement](repeat_agreement.csv)

![Coverage by partition and class and between-speaker distributions of local jitter and shimmer](coverage_and_perturbation.png)

For the prespecified scored test example, the standardized contributions were pitch −0.232, jitter +0.836, shimmer +1.729 and HNR −0.160. Adding the intercept +2.015 yields a research model score of +4.189. Reloading the saved pipeline and sending the original WAV through the app's decode, prepare and measure path reproduced the saved score within 1e−12. These contributions explain the fitted linear decision. Population disease probability requires separate calibration and validation. Patient-facing screening stays disabled.

## Reproduction

Run from the project root with the existing short-voice environment, mirror extraction and historical frozen private artifacts.

```sh
env -u PHASE8_UNLOCK MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 "$HOME/.local/share/neurovox/short-voice/env/bin/python" -m italian_validation.long_voice
```

On first run the command verifies the source and splits, freezes the models before held-out scoring, and seals the research artifacts. Subsequent runs verify checksums, reproduce the example from WAV and regenerate aggregate reports from saved decisions. The private output directory is `~/.local/share/neurovox/italian/long_voice_v1/`. It contains the manifest, roster, assignments, extractor registration, fitted pipeline, all held-out take predictions, primary endpoints including abstentions, and the example receipt. [Implementation](../../italian_validation/long_voice.py)

# One Italian /a/ per speaker • Frozen NeuroVox external validation

The acoustic classifier scored **47 of 47 eligible linked speakers**. It identified **4 of 25 scored Parkinson’s speakers** and **11 of 22 scored older controls**. Balanced accuracy was **33.0%** (speaker-bootstrap 95% interval **19.9%–46.1%**). The frozen training-prior baseline achieved **50.0%** on the same speakers.

## Source and participant accounting

The source is Giovanni Dimauro and Francesco Girardi’s *Italian Parkinson's Voice and Speech*, DOI 10.21227/aw6b-tg17, distributed under CC BY 4.0. IEEE DataPort requested sign-in for the archive. This experiment uses the complete ZIP from an attributed public mirror. The 592,905,531-byte download matched its pinned SHA-256, `3c4cd221345f7a81f0eeaceedf44dedbfd33b08ecd18ab5a3307edefcfbacfed`, and the archive name and rounded size on DataPort. The publisher did not expose a checksum for independent byte verification. The bundled task dictionaries identify VA1 and VA2 as the two sustained /a/ trials. [IEEE dataset](https://doi.org/10.21227/aw6b-tg17) · [Pinned mirror](https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/tree/26008aa5918bf294bb3bd3fd4095ba69f01d4178) · [Collection protocol](https://doi.org/10.1109/ACCESS.2017.2762475)

| Released cohort | All-task WAVs | Visit folders | Linked speakers | First /a/ files | Second /a/ files |
|---|---:|---:|---:|---:|---:|
| HC | 349 | 22 | 22 | 22 | 22 |
| PD | 437 | 28 | 25 | 28 | 27 |
| YHC | 45 | 15 | 15 | 0 | 0 |

HC denotes the source’s older healthy controls, YHC its young controls. The primary comparison uses HC and PD. The 28 PD folders yielded 25 PD speaker keys under the prespecified linkage. Among repeated PD identities, 1 matched the same source person code ignoring case and 2 additionally required matching the same code letters in a different order. In each linked pair the person-folder label and two-digit year/sex code also matched and the visits were on different dates. An independent patient crosswalk was unavailable. The visit-folder sensitivity below makes the impact of this assumption visible. [Inventory](inventory.csv)

The source protocol specifies a first maximal sustained phonation and a second approximately five-second phonation. Actual /a/ file durations were 5.64–22.14 s for older controls and 4.38–27.60 s for PD. The file headers and take-specific durations are tabulated by class, task condition, sample rate and channels. The PD acquisition study reports treatment at the cohort level; the audio inventory cannot establish on/off medication timing or microphone identity per take. Acquisition differences can affect performance. [Recording conditions and durations](recording_conditions.csv)

We checked exact file bytes, decoded audio, and canonical analysis windows. Across candidate /a/ files there were 0 duplicate byte copies, 0 duplicate decoded copies and 0 duplicate window copies. 0 speakers had cross-speaker audio conflicts. 0 speakers matched previously used audio. The reference inventory included 300 real PC-GITA takes, 81 real Figshare takes and original hashes for 11998 generated files. Exact-match checks cannot establish a person's identity across unrelated datasets or rule out all edited copies.

## Frozen evaluation

One VA1 was selected from the earliest visit before scoring. Each eligible speaker remained in the coverage denominator. The signal was converted to the original 24 kHz rate without gain normalization. A 0.48-second window was centered on the earliest longest original voiced run, with edges clamped to the recording. The frozen tracker then selected the voiced interval inside that window. At least two of the four registered acoustic inputs were required. The frozen median imputer, scaler, logistic coefficients and strict zero log-odds threshold came from commit `f712b2b`. Only the previously fitted training prior was used for the comparator. [Registered protocol](../../docs/italian_validation_protocol.md) · [Pre-scoring hashes and parameters](registration.json)

| Group | Eligible | Scored | No score | Coverage |
|---|---:|---:|---:|---:|
| HC | 22.0 | 22.0 | 0.0 | 100.0% |
| PD | 25.0 | 25.0 | 0.0 | 100.0% |

Abstention audit: HC no abstentions (0), PD no abstentions (0). [Reasons](no_score_reasons.csv)

| Model | TN | FP | FN | TP | Sensitivity | Specificity | Balanced accuracy (95% CI) | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Frozen acoustic | 11 | 11 | 21 | 4 | 16.0% | 50.0% | 33.0% (19.9%–46.1%) | 0.215 |
| Training prior | 22 | 0 | 25 | 0 | 0.0% | 100.0% | 50.0% (50.0%–50.0%) | 0.500 |

Confidence intervals resample scored speakers within each diagnosis (2,000 draws, seed 42). AUC uses the continuous score, so it can differ from performance at the frozen operating threshold. 21 PD speakers were missed and 11 older controls screened positive. [Performance and intervals](performance.csv)

![Confusion matrix for the first Italian /a/](confusion.png)

## Repeated takes and linkage sensitivity

Across all distinct scored takes, decisions changed for **8/46** speakers with repeat data. This comprised 4/24 PD speakers and 4/22 older controls. Comparing only VA1 and VA2 from each speaker’s first visit gave 8/46 changes. Stability is conditional on having repeated, scorable recordings. [Repeatability](repeatability.csv)

Counting each nominal visit folder separately gave 50/50 scored visits and 32.1% balanced accuracy. These repeated visits reused the saved decisions and are descriptive. No independent-speaker confidence interval is assigned to that view. [Visit-folder sensitivity](visit_sensitivity.csv)

This is a corpus-transfer test of a classifier trained on short Colombian Spanish vowel recordings. The sample is small, speaker linkage is inferred, and these Italian study recordings were collected under controlled conditions. The results cannot establish microphone performance in a prospective screening population. Live screening remains disabled.

[Verification receipt](verification.json) · [Commands and private file map](../../docs/italian_validation_run.md)

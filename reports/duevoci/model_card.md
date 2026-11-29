# DueVoci v1 — Italian connected-passage research classifier

DueVoci uses six acoustic and timing measures from a spoken reading. The source codebooks identify B1 and B2 as readings of *Il ramarro della zia*. The fit uses the existing local Italian release and its frozen PD versus older-control assignments. It includes no vowels, isolated words, young controls or English recordings. Raw WAVs stay in the local source tree. Participant-level audit records and validation/test scores are under the private Italian research directory.

| Cohort | Speakers scored / enrolled | Correct | Sensitivity | Specificity | Balanced accuracy | Majority baseline correct |
|---|---:|---:|---:|---:|---:|---:|
| Historical internal validation | 5 / 5 | 5 / 5 | 3 / 3 | 2 / 2 | 100% | 3 / 5 |
| Historical internal test | 13 / 13 | 10 / 13 | 3 / 6 | 7 / 7 | 75% | 6 / 13 |

Test accuracy was 76.9% (two-sided exact binomial 95% interval 46.2–95.0%). Three PD speakers received the control label. Zero controls received the PD label. These denominators are too small to establish clinical screening performance. The label is based on the corpus diagnosis and the model outputs uncalibrated log-odds. English reading, spontaneous speech, laptop capture and external populations have not been evaluated.

The source scan matched 86 passage takes to eligible visits. The training partition had 27 assigned speakers, 26 with matched readings and 25 with usable readings. The fit used 51 takes from 14 PD and 11 control speakers. Both excluded training takes exceeded the clipping limit. Across partitions, two passages met the 50 Hz notch rule, including one training recording. The other 84 did not trigger narrowband suppression. Source sampling rate differed by diagnosis: all 42 matched control takes were 16 kHz, while 16 of 44 PD takes were 44.1 kHz. Common-rate processing reduces bandwidth differences but cannot remove all acquisition effects.

From the project root, train with the existing research environment:

```sh
.venv-phase9/bin/python -m italian_validation.duevoci
```

Score a connected-passage WAV using the saved JSON:

```sh
.venv-phase9/bin/python -m italian_validation.duevoci --score "/path/to/reading.wav"
```

One acoustic fit, fixed regularization and cutoff. Reloading the saved parameters and re-extracting an original held-out WAV reproduced its saved score to floating-point precision. See [protocol](protocol.md), [evaluation](evaluation.csv), [processing flow](flow.csv) and [fitted parameters](DueVoci-v1.json).

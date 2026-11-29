# DueVoci v2

Trained on the local *Italian Parkinson’s Voice and Speech* B1/B2 passage readings from all three source folders. Young and older controls share the control label. V1 used the same source but excluded young controls. The prior trained parameters are preserved separately.

| Source directory | WAVs on disk, all tasks | B1/B2 on disk | B1/B2 after identity mapping, all splits | Speakers / takes used for fitting |
|---|---:|---:|---:|---:|
| 15 Young Healthy Control | 45 | 30 | 30 | 9 / 18 |
| 22 Elderly Healthy Control | 349 | 42 | 42 | 11 / 22 |
| 28 People with Parkinson's disease | 437 | 52 | 44 | 14 / 29 |

Of 124 passage readings, 8 PD recordings fell outside the resolved-identity cohort. Among the 116 mapped readings, 2 training control recordings exceeded the clipping limit. The noise detector applied a narrow mains notch to 9 training recordings and 6 evaluation recordings. Raw files were preserved. The frozen speaker partition keeps repeat visits together. One older control had no B1/B2. The 28 PD visit folders had previously yielded 25 rostered identities, including two unresolved identities excluded from the historical cohort.

The evaluated fit used 69 recordings from 34 speakers, with equal total weight per speaker. On first-visit B1, validation scored 7/7 and classified 7/7 correctly. Internal test scored 17/17 and classified 14/17 correctly. It flagged 3/6 PD speakers, cleared 7/7 older controls and 4/4 young controls. Balanced accuracy was 75%; the majority baseline classified 11/17 correctly. Sample size is small and the existing older-control and PD test partitions had been evaluated previously. Adding young controls increased the number of controls in the test set. Balanced accuracy and PD sensitivity were unchanged from v1; these experiments have different test cohorts. Acquisition and age differences can affect classification. English performance is unknown.

Run `.venv-phase9/bin/python -m italian_validation.duevoci --three-cohort` from the repository root. Add `--score "/path/to/passage.wav"` to use the saved model. Reload parity was verified on an original held-out WAV. [Protocol](protocol.md) · [Metrics](evaluation.csv) · [Processing flow](flow.csv) · [Parameters](DueVoci-v2.json)

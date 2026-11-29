| Model | Evaluation cohort | PD/control speakers | Scored/enrolled | Sensitivity | Specificity | Balanced accuracy [95% CI] | Baseline BA |
|---|---|---:|---:|---:|---:|---:|---:|
| App logistic | Pooled historical test | 18/19 | 13/37 | 5/5 | 6/8 | 87.5% [70.6–100] | 50% |
| Same model | Figshare | 12/12 | 8/24 | 3/3 | 4/5 | 90.0% [66.7–100] | 50% |
| Same model | Italian | 6/7 | 5/13 | 2/2 | 2/3 | 83.3% [50–100] | 50% |
| Short-window logistic | PC-GITA | 15/15 | 30/30 | 5/15 | 14/15 | 63.3% [50–76.7] | 50% |

## One recording per person

| Evaluated model | Actual group | Predicted PD | Predicted control | Abstained |
|---|---|---:|---:|---:|
| App | PD | 5 | 0 | 13 |
| App | Control | 2 | 6 | 11 |
| Short window | PD | 5 | 10 | 0 |
| Short window | Control | 1 | 14 | 0 |

The app returned a result for 35.1% of enrolled speakers. It flagged 5/18 PD speakers (27.8%) and cleared 6/19 controls (31.6%). Twenty-three rejected test recordings failed the open-vowel check and one clipped. On scored speakers, accuracy was 11/13 (84.6%), precision 5/7 (71.4%), F1 83.3%, ROC-AUC 0.800 and average precision 0.630 (stepwise PR area). The constant prevalence baseline cleared everyone it scored, including all five scored PD speakers. The paired accuracy gain was 23.1 percentage points (95% bootstrap interval −13.4 to +54.6). Participant bootstrap intervals condition on the observed participants and estimable resamples. Perfect sensitivity on five scored PD speakers gives a degenerate percentile interval. An exact binomial 95% interval for 5/5 is 47.8–100%.

On short recordings the model flagged 5/15 PD speakers, missed ten and falsely flagged one control. Accuracy was 19/30, precision 5/6, F1 47.6%, ROC-AUC 0.693 and average precision 0.756. Historical PC-GITA results averaged takes per speaker and used a different fitted model.

## Training and transfer

The app training partition offered 105 recordings from 76 people. The quality gate yielded 28 takes from 22 people for acoustic fitting. Validation selected logistic regression at cutoff 0.6 on six scorable primaries. The separate short arm trained on 180 takes from 60 people. Both arms completed 15 grouped fold fits and two family finalist fits apiece. Each had one prevalence estimate and one all-data refit. One age/sex fit used 68 complete training profiles and achieved 71.6% balanced accuracy on 35/37 test speakers with demographics. It has different coverage. Two additional single-source fits measured historical transfer.

Training on Italian alone and testing on Figshare yielded 63.3% balanced accuracy on 8/24. Training on Figshare alone and testing on Italian yielded 33.3% on 5/13, missing both scored PD speakers. Consistent cross-dataset transfer has yet to be demonstrated. All test speakers were excluded from fitting and selection of the evaluated models, but prior NeuroVox studies examined these cohorts. No genuinely untouched external cohort was available.

Averaging scores from accepted repeat takes gave 87.5% pooled app balanced accuracy on 13/37 and 63.3% short-window balanced accuracy on 30/30. Individual take decisions differed for 1/4 app speakers and 8/30 PC-GITA speakers with at least two measurable test takes.

## Eligibility and refits

Italian and Figshare together supplied 172 eligible original takes from 126 people. Across all partitions 52 takes from 41 people passed the app procedure. Of 120 failures, 114 failed the vowel check, five clipped and one had insufficient continuous voicing. The other Italian tasks and eight /a/ recordings with ambiguous identity are excluded. The real PC-GITA pilot and the telephone Figshare cohort have different release provenance and recording protocols. Figshare is exactly the source of the prior Figshare screening pilot; it adds no second copy of those participants. All 472 included original files matched historical source hashes. The decoded signals were unique. A same-duration correlation search found no near-identical signals. Different takes by one person across releases cannot be ruled out without a shared identity roster.

The app all-data artifact fitted 52 measurable takes from 41 people. The short-window all-data artifact fitted 300 takes from 100 people. NeuroVoz remains reserved. mPower voice and demographics require authorized downloads before a participant join or class counts are possible. Scores are uncalibrated. Final all-data model: independent performance not yet measured.

## Files and reproduction

From the repository root using the Phase 9 environment with requirements-screening.txt installed, run:

```sh
.venv-phase9/bin/python -m screening.multicorpus
.venv-phase9/bin/python -m screening.multicorpus_audit
```

The original local datasets and historical manifests are required. In ~/.local/share/neurovox/multicorpus-v1/ the split.csv records all eligible takes, measurements.csv includes per-recording failures, and app-test.csv and short-test.csv contain held-out predictions. The four .joblib bundles use the arm and evaluated/all-data suffix. Load a trusted bundle and call screening.multicorpus.wav_score(bundle, wav_bytes) for the research score; a Retake signals abstention. Both evaluated and refitted artifacts reproduced a held-out WAV score. The frozen procedure, cohort inventory, features, flow, transfer results, hashes and metrics are beside this card. Evaluation JSON arrays contain the estimate and lower/upper 95% participant limits. Null denotes undefined.

# UCI 174 single-recording research classifier

The UCI-trained candidate increased the observed healthy-control false positives from 3/5 to 5/5 on the app’s scored telephone test recordings. The live backend continues to use its previous configuration. Neither model has demonstrated laptop-microphone screening accuracy.

| Evaluation on one take | Healthy scored / eligible | False positives | PD scored / eligible | False negatives | Balanced accuracy on scored |
|---|---:|---:|---:|---:|---:|
| UCI candidate, UCI out-of-fold | 8/8 | 2/8 | 24/24 | 7/24 | 72.9% |
| Training-majority baseline, UCI out-of-fold | 8/8 | 8/8 | 24/24 | 0/24 | 50.0% |
| UCI candidate, Figshare telephone WAVs | 5/12 | 5/5 | 3/12 | 1/3 | 33.3% |
| Previous Figshare classifier, same WAVs | 5/12 | 3/5 | 3/12 | 0/3 | 70.0% |

On the UCI table, specificity was 75.0% (descriptive exact 95% interval 34.9–96.8%) and sensitivity was 70.8% (48.9–87.4%). On scored telephone WAVs, specificity was 0% (0–52.2%) and sensitivity was 66.7% (9.4–99.2%). Seven telephone controls and nine PD cases received no score. The prior results on these 24 recordings were known. This comparison measures transfer on a small historical cohort. The live recording quality gate cannot be applied retrospectively to UCI’s feature table.

## Fit and compatibility

Eight speaker-grouped fits each used 28 training codes and tested one take from each of the other four codes. The final transfer model used all 195 recordings (48 control and 147 PD), grouped under 8 control and 24 PD codes. All takes for a code stayed together. The published description lists 23 PD participants. This release supplies no additional identity key for reconciling the difference. The protocol fixes feature selection, regularization, class weights and decision cutoff before training. [Protocol](../../docs/uci174_protocol.md) · [UCI release, Max Little, CC BY 4.0](https://doi.org/10.24432/C59C74)

| Measurement | UCI stored value → app unit | App extractor |
|---|---|---|
| Local jitter | MDVP:Jitter(%) × 100 → % | Praat local period perturbation |
| Absolute jitter | MDVP:Jitter(Abs) × 1,000,000 → µs | Praat absolute period perturbation |
| Local shimmer | MDVP:Shimmer × 100 → % | Praat local amplitude perturbation |
| HNR | HNR × 1 → dB | Mean valid frame harmonicity in the selected segment |

The median ratio of UCI absolute jitter × mean pitch to its stored relative jitter was 1.0001, consistent with fractional relative jitter. Naming and unit conversion alone cannot verify that UCI and Praat measure the same values on the same waveform. For example, median local shimmer across the 48 UCI control rows was 1.67%, versus 8.93% among the five scored telephone controls. Microphone, software, speaker mix and segment selection all differ or are incompletely documented. The comparison cannot isolate a cause. No independent labeled two-class cohort of built-in laptop recordings was available in the checkout.

The saved scorer returns a research class at a fixed cutoff of zero, the intercept, and the four contributions in model points. The output has no calibration for an individual’s disease probability. Reloaded coefficients reproduced the reference estimator’s scores on all 195 rows to absolute tolerance 1e−12. A separate CLI process reproduced a scored held-out telephone WAV, including its contribution sum; malformed audio produced an abstention.

## Reproduce

From the project root, use the app interpreter with requirements-screening.txt installed. The build uses the root parkinsons.data from the UCI 174 archive and the existing frozen Figshare test roster and WAVs. The SHA-256 checks in the script validate the training CSV, roster and each telephone test WAV. For a fresh UCI download, save the archive under datsets/uci-parkinsons-174/ and extract the two root files listed in the source metadata.

```sh
.venv-phase9/bin/python -m screening.uci174 build
.venv-phase9/bin/python -m screening.uci174 score "/path/to/one-recording.wav"
```

Portable coefficients and aggregate counts are in [model.json](model.json) and [evaluation.json](evaluation.json). The private folder ~/.local/share/neurovox/uci174/v1/ contains the out-of-fold predictions, fold assignments and paired telephone results. A fresh laptop study would need known PD and control speakers recorded under the same app protocol, a frozen decision rule, and reporting of false positives and abstentions for everyone enrolled.

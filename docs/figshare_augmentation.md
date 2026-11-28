# Figshare real-only and BigVSAN augmentation experiment

Use Zenodo record 17753641 and its authors' tagged BigVSAN release assets. Inspect the central directories, ignore AppleDouble sidecars, checksum nested archives, and distinguish PC-GITA reference audio from generated sounds. Use the WAV headers and the Phase 9 input rules. No change in playback rate, stretching, padding or joining clips is allowed. The BigVSAN class comes from its release asset. The real evaluation cohort comes exclusively from Figshare 23849127 v1. Use its demographic Sample ID/Label join and verify archive class agreement. The source study reports selecting one recording per participant. This supports using the unique joined sample as the participant key in this release.

Before acoustic processing, stratify sorted real IDs with the project's seed-42 participant splitter. Allocate 60% train, 10% validation and 30% test using largest remainders within class. Pilot in training only. Keep the Phase 9 quality and sustained-vowel checks and the eleven complete inputs in screening.features. For illustration only, compute median voiced F0 using the app's pitch settings on the accepted segment. Pitch is outside the model inputs.

Both arms use a standardized L2 logistic regression with fixed C=1, seed 42 and the same real training rows. Each real participant contributes weight one. In B give generated samples a combined weight equal to the real training weight within their respective class. Fit both standardization and regression on the corresponding training rows only. Choose a log-odds threshold on real validation by balanced accuracy from 0, −0.5, +0.5, −1, +1 in that tie order. Use 0 if either class has no usable validation clip. Freeze threshold, model, input order and fit counts before extracting real test audio. Each participant has one released clip. Report results conditional on passing with enrollment and retake counts alongside. Compare paired differences on the identical usable real speakers. If there are zero usable generated samples, B has identical inputs to A and the augmentation effect is unestimable. Preserve that result instead of assigning a second model name to A.

Run from the repository root using the existing screening environment and, for browser checks, the Phase 9 verification requirements. The source and private results directories must be outside the checkout. The runner downloads missing published assets with checksum verification. Supply the local Zenodo source ZIP with `--zip`. The pilot writes one accepted real training WAV for the browser check. Use the verified pilot before the full run.

~~~sh
unset PHASE8_UNLOCK
PY=.venv-phase9/bin/python
ZIP=parkinson-tda-rmt-spectral-v1.0.0-synthetic-data.zip
DATA="$HOME/.local/share/neurovox/augmentation"
$PY -m augmentation.run pilot --zip "$ZIP" --work "$DATA"
# Start the app in a separate terminal
.venv-phase9/bin/streamlit run streamlit_app.py --server.port=8509 --server.address=127.0.0.1
$PY -m screening.verify_parity "$DATA/pilot.wav"
$PY -m phase9.verify_browser "$DATA/pilot.wav" --engine chrome
$PY -m augmentation.run evaluate --zip "$ZIP" --work "$DATA"
~~~

The full run writes the private split, QC per clip, model bundles and predictions into a new results directory. Use a fresh work directory to replicate. The aggregate JSON and CSVs can be shared without recording identifiers. The app continues to use its existing screening status.

Render the Markdown tables with `$PY -m augmentation.report "$DATA/results/aggregate"`. The published report is [here](../reports/figshare_augmentation/report.md). The [browser receipt](../reports/figshare_augmentation/browser_parity.json) records the pilot WAV checksum, selected segment in samples and the comparison with the browser CSV. Generated filenames encode source tokens and iteration numbers. The experiment used no synthetic test partition and made no claim about generalization to unseen synthetic source speakers.

Sources: [Zenodo snapshot](https://zenodo.org/records/17753641), [tagged generated waveforms](https://github.com/ardominguezm/parkinson-tda-rmt-spectral/releases/tag/v1.0.0-synthetic-data), [Figshare v1](https://doi.org/10.6084/m9.figshare.23849127.v1), [original telephone study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10667335/).

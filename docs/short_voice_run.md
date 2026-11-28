# Reproduce the short sustained /a/ experiment

From the checkout, use the supplied Zenodo repository folder and the snapshot ZIP. The previous augmentation workflow stores the two unmodified generated release ZIPs under `~/.local/share/neurovox/augmentation/source/`. On a new machine, obtain the ZIP from [Zenodo](https://zenodo.org/records/17753641) and the two `pretrained_40_1e5_BigVSAN_generated_*.zip` assets from the [tagged release](https://github.com/ardominguezm/parkinson-tda-rmt-spectral/releases/tag/v1.0.0-synthetic-data). Put the source WAVs and archives in private storage. Set `SHORTVOICE_ZIP` to the snapshot file and `SHORTVOICE_SOURCE` to its extracted repository folder if outside the checkout. Those overrides are optional on this Mac. The number of duplicate loose-file occurrences depends on which nested ZIPs were manually unpacked. Unpacking the nested ZIPs is unnecessary for model reproduction. The runner verifies release and checkpoint checksums.

Use Python 3.12. This isolated environment keeps the study and Streamlit dependencies intact.

~~~sh
SV="$HOME/.local/share/neurovox/short-voice"
python3.12 -m venv "$SV/env"
"$SV/env/bin/python" -m pip install -r requirements-shortvoice.txt
env -u PHASE8_UNLOCK MPLBACKEND=Agg "$SV/env/bin/python" -m shortvoice.run
~~~

The command audits and splits the cohort, runs the training pilot, extracts all real clips, audits development measurements, encodes true-length audio, trains and freezes the heads, evaluates, checks the bundles and writes the illustrated report. Network access is needed only to fetch an absent pinned encoder checkpoint. Reuse the saved environment for subsequent runs.

| Location | Contents |
|---|---|
| `reports/short_voice/` | Aggregate [report](../reports/short_voice/report.md), figures, schema, model card, run versions, counts and uncertainty |
| `$SV/run/inventory.csv`, `occurrences.csv` | One row per decoded waveform, source classification, IDs, and mapping back to every observed occurrence |
| `$SV/run/speaker_split.csv`, `eligible.csv` | Private person assignments and distinct genuine /a/ recordings |
| `$SV/run/features.csv`, `crops.csv`, `pilot.csv`, `pilot.png` | Original and cropped features, segment times, missing reasons and training pilot |
| `$SV/run/embeddings.npy`, `encoder_intervals.csv` | Ordered frozen WavLM vectors and valid frame counts; row order checked by file identifier |
| `$SV/run/frozen.joblib`, `freeze.json` | Fitted acoustic pipeline, embedding head, training-prior baseline, input order, thresholds and checksums |
| `$SV/run/test_predictions.csv` | Private held-out predictions and actual intervals |
| `$SV/checkpoint/` | Verified WavLM Base checkpoint and processor config needed to use the embedding head |

For a clean independent run, set `SHORTVOICE_PRIVATE` and `SHORTVOICE_REPORT` to fresh directories outside the checkout. Use the same command. The verification module tests actual saved fit reload, speaker isolation, short-clip parity, differentiated failures and decoded-audio duplicate handling. No microphone input is required for this offline study.

On this Mac, the independent comparison used these commands from the project root.

~~~sh
SV="$HOME/.local/share/neurovox/short-voice"
env -u PHASE8_UNLOCK MPLBACKEND=Agg SHORTVOICE_PRIVATE="$SV/reproduction" SHORTVOICE_REPORT="$SV/reproduction-public" "$SV/env/bin/python" -m shortvoice.run
env -u PHASE8_UNLOCK "$SV/env/bin/python" -m shortvoice.compare "$SV/reproduction" "$SV/reproduction-public"
~~~

The comparison checks every private and aggregate file by SHA-256 and writes [the reproduction receipt](../reports/short_voice/reproduction.json). The report has no identifying filenames. The private source inventory records the generated filename's donor token separately from the real speaker field. Repeated synthesis iterations are never additional people.

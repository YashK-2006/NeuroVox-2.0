<h1 align="center">NeuroVox 2.0</h1>

<p align="center"><strong>A voice-analysis workspace for Parkinson’s research</strong></p>

<p align="center">
  <a href="#run-locally">Run locally</a> &nbsp;·&nbsp;
  <a href="#read-the-waveform">Read the waveform</a> &nbsp;·&nbsp;
  <a href="#research-results">Research results</a> &nbsp;·&nbsp;
  <a href="#reproduce-the-studies">Reproduce the studies</a>
</p>

Record a sustained “ah” or upload a WAV. NeuroVox lets you hear the exact segment that Praat measured, inspect individual vocal pulses, and export measurements of timing variation (jitter), loudness variation (shimmer), and harmonicity.

![NeuroVox voice workspace](docs/voice-ui/home-1440-900.jpg)

## Run locally

From the repository root on macOS or Linux, use Python 3.12 and a separate environment for the app.

```sh
python3.12 -m venv .venv-phase9
.venv-phase9/bin/python -m pip install -r requirements.txt
env -u PHASE8_UNLOCK -u NEUROVOX_FIGSHARE_RESEARCH .venv-phase9/bin/streamlit run streamlit_app.py \
  --server.address=127.0.0.1 --server.port=8541
```

Configure Google, PostgreSQL and private audio storage using the [account deployment guide](docs/accounts/deployment.md). Choose **Open voice lab**, sign in and accept the recording-access terms. Then record one steady “ah” for 2–4 seconds or upload a WAV, then select **Analyze sample**. Listen to the selected segment and export its measurements. Study Results presents historical cohort evaluations. Voice Lab includes research classification by default. Choose MedialVox or AccuVox for a sustained vowel. For connected speech, select **DueVoci · Italian connected speech** before recording. Voice Lab and Recording guide then show the passage instructions, an optional Italian practice passage and the WAV limits. DueVoci v2 reports six passage measurements and its research score; English performance is unknown. [Open the local workspace](http://localhost:8541/) · [Design and verification](docs/voice-ui/README.md)

### Deploy the voice workspace

Use Python 3.12, install the root `requirements.txt`, and select `streamlit_app.py` as the entry point. For a host that supplies a port, the start command is:

```sh
streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port="${PORT:-8501}" --server.headless=true
```

Serve the app over HTTPS for microphone access. Visitors can read the guide, study results, Terms and Privacy. Signed-in members can explicitly save an analyzed take and reopen, compare, rename or delete it in My Recordings. Authorized administrators can inspect and play every explicitly saved take. The [deployment guide](docs/accounts/deployment.md) covers the release bundle, secrets, migrations, administrator provisioning, recovery and live verification.

## Read the waveform

| View | What to look for |
| :--- | :--- |
| **Waveform & playback** | Compare the full recording with the shaded segment. Zoom or pan to inspect its boundaries. |
| **Pitch** | Follow the estimated fundamental frequency in hertz. Gaps show where Praat found no voiced pitch. |
| **Pulses** | Each mark is a detected vocal pulse. The central 70 ms view aligns those marks with individual cycles of the waveform. |

If the vowel check requests a retake after choosing a window, the app labels it **Candidate segment** so you can listen to what the check rejected. [Recording protocol and acoustic settings](docs/phase9_app.md#what-is-measured) · [Blinded vowel-quality audit](reports/italian_vowel_audit/report.md)

## Research results

| Research question | Result |
| :--- | :--- |
| How often did the Figshare classifier flag a healthy control? | Of 24 held-out telephone recordings, 8 received a score. The model labeled **3 of the 5 scored controls** as PD. [Figshare report](reports/figshare_augmentation/report.md) |
| Did training on UCI 174 improve that result? | The candidate flagged **2 of 8** control speaker codes in UCI cross-validation and **5 of 5** scored controls on the same telephone WAVs. It remains a separate experiment. [UCI 174 evaluation](reports/uci174/report.md) |
| Did voice features improve the UCI 189 motor-change forecast? | On 13 held-out patients, the model’s mean absolute error was **1.229 motor UPDRS points**, compared with **1.209** using time alone. The target was change in the dataset’s interpolated motor scores. [Frozen Phase 8 results](reports/phase_08/report.md) |

The scoring denominators matter here. A recording that fails quality checks contributes to coverage and receives no class prediction. A research class cannot establish a speaker’s diagnosis.

**More studies** &nbsp; [MaxAccuVocal — NeuroVoz PD screening](docs/neurovoz/RESULTS.md) · [MaxAccuVocal parameter & test reference](neurovoz-train.md) · [Italian sustained vowels](reports/italian_long_voice/model_card.md) · [Short-vowel experiments](reports/short_voice/report.md) · [Observed motor progression feasibility](reports/observed_motor/report.md) · [Dataset inventory](datsets/README.md)

> **NeuroVoz (`MaxAccuVocal`) citation & disclaimer:** If you use the `MaxAccuVocal` NeuroVoz screening experiments (`make train-neurovoz`), cite Mendes-Laureano et al., *Scientific Data* 11, 1367 (2024) and Zenodo record [`10.5281/zenodo.10777657`](https://doi.org/10.5281/zenodo.10777657) / [`10.5281/zenodo.13647600`](https://doi.org/10.5281/zenodo.13647600) (CC BY-NC-ND 4.0). Outputs are from a **research screening prototype, not a medical device.**

## Reproduce the studies

The telemonitoring study follows 42 people with early Parkinson’s disease across 5,875 recordings. Its frozen patient splits, data definitions and verification receipts are preserved below. [Study report](ProjectReport_draft.md) · [Data dictionary](data/data_dictionary.md)

<details>
<summary><strong>Phases 2–3 · Patient splits, training audit and patient-day data</strong></summary>

From this directory, using Python 3.12 and the packages pinned in requirements.txt, run the following commands. The clone includes the frozen Phase 2 inputs and verification outputs. Run Phase 3 directly from the project root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MPLBACKEND=Agg .venv/bin/python run_phase3.py
```

The bundled UCI files support offline reruns. A clean data directory triggers a download of the official archive. Ingestion verifies both original member hashes and retains the retrieval timestamp in Asia/Kolkata. The names file and data file are preserved byte-for-byte. The study authors are Athanasios Tsanas and Max Little. UCI distributes the dataset under CC BY 4.0. [UCI dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) · [Original study](https://pubmed.ncbi.nlm.nih.gov/19932995/) · [Provenance](data/raw/provenance.json) · [Data dictionary](data/data_dictionary.md)

### Phase 3 outputs

Phase 1 is the Review-0 presentation. The Phase 3 design specifies the day, targets, feature groups, anchor uncertainty, tests and gate. One CSV per partition contains predictors, outcomes and audit fields. Select inputs by the registry. For voice-only analyses use the groups `voice_today` and `voice_history`. Both keys (`subject#`, `day`) are required to identify a row. `motor_UPDRS` is T1 and `change_motor_UPDRS` is T2 for matched origins. `phase3.patient_days.eligible_at_boundary` restricts training rows to labels whose required day has arrived.

Each generated Phase 3 CSV starts with a single provenance line followed by the ordinary column header. Read these CSVs with `pd.read_csv(path, skiprows=1)`. The original UCI data and Phase 2 CSVs use ordinary headers on the first line. The release commit is named by the Git tag `phase-03`. The runner writes its resolved hash to `reports/phase_03/run_provenance.json` and verifies every product against a second independent run before publishing. Use a clone with tags to resolve the release. The embedded metadata includes the release revision, configuration, data checksum, split checksum and software versions.

[Design decisions](docs/phase_03_design.md) · [Phase 3 report](reports/phase_03/phase_03_report.md) · [Partition tables and feature registry](data/processed/phase_03/) · [All output paths and checksums](reports/phase_03/artifacts.json) · [Test results](reports/phase_03/verification.json) · [Phase 4 checklist](reports/phase_03/phase_04_checklist.md)

### Phase 2 assignment and analysis

Shuffle numerically sorted subject IDs with NumPy Generator(PCG64(42)). Assign the first 25 to train, the next 13 to test, and the final 4 to validation. Save one row per patient sorted by ID. Each rerun independently computes the expected assignment, compares it to the existing manifest, and reuses the file if it matches. A mismatch raises an error. Figure 1 receives aggregate partition counts. The remaining figure and audit functions receive only training records or summaries derived from those records.

Elapsed day is floor(test_time), including for negative values. Rank training patients by distinct days, then integer-day follow-up span, then patient ID. Select the first, middle, and last ranks before analyzing scores or biomarkers. All acoustic summaries retain UCI's original numeric scales. The full report describes within-day aggregation, patient weighting, outlier flagging, and interpretation.

### Phase 2 outputs

| Deliverable | Location |
|---|---|
| Patient assignment and actual counts | [Manifest](split_manifest.csv) · [Split summary](reports/phase_02/split_summary.csv) |
| Figure-by-figure findings | [Audit report](reports/phase_02/audit_report.md) · [Six PNGs](reports/figures/phase_02/) |
| All 16 voice measurements | [Summary and percentiles](reports/phase_02/acoustic_summary.csv) · [Flagged values](reports/phase_02/acoustic_review_flags.csv) |
| Patient coverage and data quality | [Patient coverage](reports/phase_02/patient_coverage.csv) · [Column quality](reports/phase_02/column_quality.csv) · [Same-day spread](reports/phase_02/within_day_ranges.csv) |
| Verification and next phase | [Run checks](reports/phase_02/verification.json) · [Phase 3 checklist](reports/phase_02/phase_03_checklist.md) |

The flag table uses one-based source recording numbers, excluding the CSV header. Every run checks 5,875 input rows and 42 patients, partition coverage and overlap, training IDs in audit inputs and exported patient tables, figure decoding, and local report links.

### Verification from the executed audit

A clean run on 26 November 2026 downloaded the UCI archive into an empty raw directory and rebuilt the split and all reports. An offline rerun reused the manifest without rewriting it. Both runs reproduced the same SHA-256 hashes for all 19 files comprising the manifest and report outputs. A third run replaced every held-out value except subject ID with zero in a temporary in-memory copy. All 19 hashes still matched, including each of the six PNGs.

The verified manifest SHA-256 is `f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d`.

</details>

<details>
<summary><strong>Phases 5–7 · Model comparison, associations and prediction ranges</strong></summary>

### Phase 5 · Nested voice-model comparison

From the repository root, use the Phase 3 and Phase 4 artifacts bundled with the clone and the local Git tags. Install the additional pinned Python packages. LightGBM requires its OpenMP runtime (libomp on macOS).

```sh
.venv/bin/python -m pip install -r requirements-phase5.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python run_phase5.py
```

The runner uses the guarded training loader, the registered model grid and the frozen outer folds. Each output CSV includes a provenance line before the header (`skiprows=1`). The run log references the corresponding preprocessing record by key. LightGBM consumes raw values with missing entries, Random Forest uses medians and indicators, and linear models additionally standardize them. Load trusted task bundles from `models/phase_05` with joblib and call `phase5.models.predict_frozen(bundle, patient_days)` for predictions on the specified ordered features.

[Registration](docs/phase_05_plan.md) · [Results and limitations](reports/phase_05/report.md) · [Frozen configuration](models/phase_05/frozen_config.json) · [Artifact checksums](reports/phase_05/artifacts.json)

### Phase 6 · Exploratory within-patient associations

From the pinned Phase 5 environment run `env -u PHASE8_UNLOCK .venv/bin/python run_phase6.py`. The runner verifies the local amendment tag and frozen inputs, analyzes training patient-days, and requires two byte-identical builds before publishing the tables, figures and report. Read the CSVs with `skiprows=1`. Run the verification suite with `.venv/bin/python -m unittest discover -s tests`.

[Registered amendment](docs/phase6_amendment.md) · [Exploratory findings](reports/phase_06/report.md) · [Output checksums](reports/phase_06/artifacts.json)

### Phase 7 · Descriptive motor UPDRS ranges

Run `env -u PHASE8_UNLOCK .venv/bin/python run_phase7.py` with the pinned Phase 5 environment. The runner leaves out whole training patients for point prediction and estimates each held patient's range using calibration fits that also exclude that patient. CSVs contain one provenance line before the header.

[Protocol](docs/phase7_protocol.md) · [Results and figures](reports/phase_07/report.md) · [Daily errors and intervals](reports/phase_07/daily_errors.csv) · [Verification](reports/phase_07/verification.json)

</details>

### Interface verification

Open the local demo and navigate to [the component library](http://localhost:8541/#styleguide). With the Python app dependencies, Playwright, Chrome and Ruff installed, run the following from the repository root. The check starts a credential-isolated Streamlit process, builds the Cloud package, runs browser and accessibility checks, and applies Lighthouse budgets. Node packages are development tools only.

```sh
npm ci --prefix tools/ui
.venv-phase9/bin/python scripts/ui_check.py
```

See [the UI overhaul report](docs/UI_OVERHAUL.md) for evidence, limits and screenshots.

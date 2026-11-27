# Parkinsons Telemonitoring · Data preparation

Reproduce the patient split, training audit, and patient-day feature and target construction for *Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson’s Disease Using Voice Biomarkers*.

## Run

From this directory, using Python 3.12 and the packages pinned in requirements.txt, run the following commands. The clone includes the frozen Phase 2 inputs and verification outputs. Run Phase 3 directly from the project root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MPLBACKEND=Agg .venv/bin/python run_phase3.py
```

The bundled UCI files support offline reruns. A clean data directory triggers a download of the official archive. Ingestion verifies both original member hashes and retains the retrieval timestamp in Asia/Kolkata. The names file and data file are preserved byte-for-byte. The study authors are Athanasios Tsanas and Max Little. UCI distributes the dataset under CC BY 4.0. [UCI dataset](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring) · [Original study](https://pubmed.ncbi.nlm.nih.gov/19932995/) · [Provenance](data/raw/provenance.json) · [Data dictionary](data/data_dictionary.md)

## Phase 3 outputs

Phase 1 is the Review-0 presentation. The Phase 3 design specifies the day, targets, feature groups, anchor uncertainty, tests and gate. One CSV per partition contains predictors, outcomes and audit fields. Select inputs by the registry. For voice-only analyses use the groups `voice_today` and `voice_history`. Both keys (`subject#`, `day`) are required to identify a row. `motor_UPDRS` is T1 and `change_motor_UPDRS` is T2 for matched origins. `phase3.patient_days.eligible_at_boundary` restricts training rows to labels whose required day has arrived.

Each generated Phase 3 CSV starts with a single provenance line followed by the ordinary column header. Read these CSVs with `pd.read_csv(path, skiprows=1)`. The original UCI data and Phase 2 CSVs use ordinary headers on the first line. The release commit is named by the Git tag `phase-03`. The runner writes its resolved hash to `reports/phase_03/run_provenance.json` and verifies every product against a second independent run before publishing. Use a clone with tags to resolve the release. The embedded metadata includes the release revision, configuration, data checksum, split checksum and software versions.

[Design decisions](docs/phase_03_design.md) · [Phase 3 report](reports/phase_03/phase_03_report.md) · [Partition tables and feature registry](data/processed/phase_03/) · [All output paths and checksums](reports/phase_03/artifacts.json) · [Test results](reports/phase_03/verification.json) · [Phase 4 checklist](reports/phase_03/phase_04_checklist.md)

## Phase 2 assignment and analysis

Shuffle numerically sorted subject IDs with NumPy Generator(PCG64(42)). Assign the first 25 to train, the next 13 to test, and the final 4 to validation. Save one row per patient sorted by ID. Each rerun independently computes the expected assignment, compares it to the existing manifest, and reuses the file if it matches. A mismatch raises an error. Figure 1 receives aggregate partition counts. The remaining figure and audit functions receive only training records or summaries derived from those records.

Elapsed day is floor(test_time), including for negative values. Rank training patients by distinct days, then integer-day follow-up span, then patient ID. Select the first, middle, and last ranks before analyzing scores or biomarkers. All acoustic summaries retain UCI's original numeric scales. The full report describes within-day aggregation, patient weighting, outlier flagging, and interpretation.

## Phase 2 outputs

| Deliverable | Location |
|---|---|
| Patient assignment and actual counts | [Manifest](split_manifest.csv) · [Split summary](reports/phase_02/split_summary.csv) |
| Figure-by-figure findings | [Audit report](reports/phase_02/audit_report.md) · [Six PNGs](reports/figures/phase_02/) |
| All 16 voice measurements | [Summary and percentiles](reports/phase_02/acoustic_summary.csv) · [Flagged values](reports/phase_02/acoustic_review_flags.csv) |
| Patient coverage and data quality | [Patient coverage](reports/phase_02/patient_coverage.csv) · [Column quality](reports/phase_02/column_quality.csv) · [Same-day spread](reports/phase_02/within_day_ranges.csv) |
| Verification and next phase | [Run checks](reports/phase_02/verification.json) · [Phase 3 checklist](reports/phase_02/phase_03_checklist.md) |

The flag table uses one-based source recording numbers, excluding the CSV header. Every run checks 5,875 input rows and 42 patients, partition coverage and overlap, training IDs in audit inputs and exported patient tables, figure decoding, and local report links.

## Verification from the executed audit

A clean run on 26 November 2026 downloaded the UCI archive into an empty raw directory and rebuilt the split and all reports. An offline rerun reused the manifest without rewriting it. Both runs reproduced the same SHA-256 hashes for all 19 files comprising the manifest and report outputs. A third run replaced every held-out value except subject ID with zero in a temporary in-memory copy. All 19 hashes still matched, including each of the six PNGs.

The verified manifest SHA-256 is `f0523392a406f164146f729e567ec8cfc32fffc17ccb53277ba50e58e077207d`.

## Phase 5 · Nested voice-model comparison

From the repository root, use the Phase 3 and Phase 4 artifacts bundled with the clone and the local Git tags. Install the additional pinned Python packages. LightGBM requires its OpenMP runtime (libomp on macOS).

```sh
.venv/bin/python -m pip install -r requirements-phase5.txt
.venv/bin/python -m unittest discover -s tests
.venv/bin/python run_phase5.py
```

The runner uses the guarded training loader, the registered model grid and the frozen outer folds. Each output CSV includes a provenance line before the header (`skiprows=1`). The run log references the corresponding preprocessing record by key. LightGBM consumes raw values with missing entries, Random Forest uses medians and indicators, and linear models additionally standardize them. Load trusted task bundles from `models/phase_05` with joblib and call `phase5.models.predict_frozen(bundle, patient_days)` for predictions on the specified ordered features.

[Registration](docs/phase_05_plan.md) · [Results and limitations](reports/phase_05/report.md) · [Frozen configuration](models/phase_05/frozen_config.json) · [Artifact checksums](reports/phase_05/artifacts.json)

## Phase 6 · Exploratory within-patient associations

From the pinned Phase 5 environment run `env -u PHASE8_UNLOCK .venv/bin/python run_phase6.py`. The runner verifies the local amendment tag and frozen inputs, analyzes training patient-days, and requires two byte-identical builds before publishing the tables, figures and report. Read the CSVs with `skiprows=1`. Run the verification suite with `.venv/bin/python -m unittest discover -s tests`.

[Registered amendment](docs/phase6_amendment.md) · [Exploratory findings](reports/phase_06/report.md) · [Output checksums](reports/phase_06/artifacts.json)

## Phase 7 · Descriptive motor UPDRS ranges

Run `env -u PHASE8_UNLOCK .venv/bin/python run_phase7.py` with the pinned Phase 5 environment. The runner leaves out whole training patients for point prediction and estimates each held patient's range using calibration fits that also exclude that patient. CSVs contain one provenance line before the header.

[Protocol](docs/phase7_protocol.md) · [Results and figures](reports/phase_07/report.md) · [Daily errors and intervals](reports/phase_07/daily_errors.csv) · [Verification](reports/phase_07/verification.json)

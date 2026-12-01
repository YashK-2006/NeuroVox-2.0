# NeuroVoz Training, Parameter, & Test Reference (`neurovoz-train.md`)

> **Disclaimer & Scope:** **Research screening prototype, not a medical device.** This document records the exact code parameters, dataset counts, statistical tests, training configurations, robustness checks, one-shot test evaluation, exported model artifact, and software verification unit tests from the NeuroVoz research pipeline (`neurovoz/`). Every reported number comes verbatim from executed runs saved on disk under `results/neurovoz/`, `data/neurovoz_cache/`, `models/neurovoz/`, and verified source files. NeuroVoz is cross-sectional (PD vs healthy control); findings reflect statistical associations in this cohort and do not support clinical diagnosis, causal inference, severity (UPDRS/H-Y) estimation, or disease-progression claims.

> **Data Integrity Separation:**
> - **Sections 2–9** report **real-corpus measurements only** executed on `datsets/NeuroVoz/`, `datsets/italian/`, and `datsets/ah-phonation-classification/hotdesk-vowels/`.
> - **Section 10** documents **automated software-contract & parity unit tests** (`tests/test_neurovoz.py`, `phase9/test_acoustics.py`, `tests/test_motor_demo.py`, `screening/test_workflow.py`), explicitly distinguishing synthetic signal fixtures from real-corpus integrity checks. No synthetic audio or Gaussian fixture metrics are mixed into clinical/cohort results.

---

## 1. Readiness Status, Session Chronology, & Environment

### 1.1 Screening Model Readiness
- **Research screening model (`MaxAccuVocal` / `neurovoz-screening-v1.0.0`):** **READY** for offline CLI/API inference (`neurovoz.inference.predict_screening`) and interactive sustained-`/a/` selection in the live web workspace (`phase9/ui/workspace.html` -> `#modelChoice` `maxaccuvocal`; `streamlit_app.py` -> `result["maxaccuvocal"]` via `neurovoz.inference.classify_sample(sample)`). Default inference loads the portable pure-NumPy JSON artifact (`models/neurovoz/MaxAccuVocal.json`), eliminating runtime dependencies on `joblib`, `scikit-learn`, `pandas`, and `lightgbm` so Streamlit Community Cloud (`requirements.txt`) runs cleanly.
- **Pre-existing models retained intact in `streamlit_app.py`:** Sustained `/a/` also continues to score `screening` (`MedialVox · Figshare`) and `bigvsan` (`AccuVox · Figshare + BigVSAN`), passage reading continues to run `duevoci` (`DueVoci v2`), and the `?task=motor` tab keeps `phase9/motor_demo.py` (`stub-0.1`).
- **Operational caveats before any deployment:** Sustained `/a/` standalone screening achieves **0.737 [0.624, 0.841]** development nested-CV AUROC and **0.686 [0.471, 0.893]** one-shot locked-test AUROC (`n = 22` speakers; sensitivity `0.545`, specificity `0.727`, Bayesian PPV `1.98%` at `1%` prevalence and `3.92%` at `2%` prevalence), degrades under `5–10 dB` SNR noise and lossy compression, fails cross-corpus transfer onto Italian Elderly `/a/` (`0.138` AUROC unadjusted), and reflects a predominantly ON-medication (`51/53`), age-confounded (`+7.1 yr` PD), and session-date-confounded hospital cohort. Connected speech (`listen_repeat`, `ddk`) and 6-task late fusion (`0.926` test AUROC) separate groups substantially better than `/a/` alone, but `/a/` recordings also carry non-voice quality/session artifacts (`0.740` artifact AUROC on `/a/`, `0.894` on `listen_repeat`).

### 1.2 Git Commit Chronology (`main`, Ahead of `origin/main`)
| Commit | Phase | Summary |
|---|---|---|
| `40e71a9` | Baseline | Pre-existing NeuroVox app checkout before NeuroVoz pipeline work |
| `1bb25c3` | Phase 0 | Corpus audit (`neurovoz/audit.py`), `DATA_AUDIT.md`, `ASSUMPTIONS.md`, `audit_*.csv`, `fig01–fig03` |
| `699eff2` | Phase 1 | Pre-registered `ANALYSIS_PLAN.md`, `neurovoz/splits.py`, locked `split_manifest.json` + `.sha256` |
| `b2ce0ab` | Phase 2 | Shared extractor (`neurovoz/features.py`), stats/metrics helpers, `neurovoz/explore.py`, `FINDINGS.md`, `fig04–fig10` |
| `ce8adfe` | Phase 3 | Demographic, single-feature, and 500-permutation null baselines (`neurovoz/baselines.py`, `fig11`) |
| `2aecdf6` | Phase 4 | `neurovoz/wavlm.py` (Branch B), `neurovoz/train.py` (5×3 nested CV, calibration, fusion, SHAP, `fig12–fig14`) |
| `1df6c81` | Phase 5 | `neurovoz/robustness.py` (10 degradations, 16 kHz Italian cross-corpus, Hotdesk channel shift, `fig15–fig16`) |
| `a84bf83` | Phase 6 | `neurovoz/inference.py`, `neurovoz/final_test.py`, frozen `.joblib`, one-shot test log & `fig17` |
| `e2a3e46` | Phase 7 | `neurovoz/report.py`, `Makefile`, `RESULTS.md`, `NEUROVOZ_REPORT.md`, `MODEL_CARD.md`, `results.json`, LaTeX tables |

### 1.3 Verified Software Environment (`.venv-neurovoz`)
- **Python:** `3.12.16` (CPU-only execution)
- **Audio & DSP:** `praat-parselmouth==0.4.7`, `soundfile==0.14.0`, `av==19.0.2`, `scipy==1.17.1`, `numpy==2.3.5`
- **Tabular & Serialization:** `pandas==2.3.3`, `pyarrow==26.0.1`, `joblib==1.6.0`
- **ML & Pretrained Embeddings:** `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `torch==2.9.1`, `transformers==4.57.3`
- **Plotting & Static Checks:** `matplotlib==3.11.2`, `ruff==0.17.6`, `mypy==2.4.1`

### 1.4 Master Pipeline Constants (`neurovoz/constants.py`)
| Parameter | Value | Description |
|---|---:|---|
| `SEED` | `42` | Global RNG seed for splits, bootstraps, permutations, t-SNE, PCA, estimators |
| `TEST_FRACTION` | `0.20` | Speaker-level locked test fraction (`22 / 108 = 20.37%`) |
| `OUTER_SPLITS` | `5` | Outer `StratifiedGroupKFold` folds per repeat |
| `OUTER_REPEATS` | `3` | Independent outer CV repeats (`seed = 42, 43, 44`) |
| `INNER_SPLITS` | `5` | Inner `StratifiedGroupKFold` folds (`min(5, min_class_spk, n_spk)`) |
| `BOOTSTRAP_DRAWS` | `2000` | Stratified speaker-cluster bootstrap resamples for 95% CIs |
| `PERMUTATION_DRAWS` | `500` | Speaker-level label permutation null draws in Phase 3 |
| `FDR_ALPHA` | `0.05` | Benjamini-Hochberg false discovery rate threshold |
| `MODEL_NAME` | `"MaxAccuVocal"` | Official NeuroVoz screening model identifier |
| `MODEL_VERSION` | `"neurovoz-screening-v1.0.0"` | Frozen artifact semantic version |

---

## 2. Phase 0 — Corpus Audit, Exclusions, & Signal Quality (`neurovoz/audit.py`)

### 2.1 Corpus Provenance & Parsing Rules
- **Source & Licence:** `datsets/NeuroVoz/` (git-ignored), Mendes-Laureano et al., *Scientific Data* 11, 1367 (2024); Zenodo DOI `10.5281/zenodo.10777657` / v3 `10.5281/zenodo.13647600`, **CC BY-NC-ND 4.0**. Zero re-identification attempted; zero audio files or derived audio committed.
- **Filename Parsing Regex (`NAME_RE`):** `^(HC|PD)_(.+)_(\d{4})\.wav$` (case-insensitive); skips macOS AppleDouble files (`._*`).
- **Task Taxonomy (`TASK_FAMILY_MAP`, 33 tasks across 8 families):**
  - Sustained vowels (3 repetitions each unless missing): `vowel_a` (`A1, A2, A3`), `vowel_e` (`E1, E2, E3`), `vowel_i` (`I1, I2, I3`), `vowel_o` (`O1, O2, O3`), `vowel_u` (`U1, U2, U3`).
  - DDK: `ddk` (`PATAKA`).
  - Listen & repeat (16 Castilian sentences): `ABLANDADA`, `ACAMPADA`, `BARBAS`, `BURRO`, `CALLE`, `CARMEN`, `DIABLO`, `GANGA`, `MANGA`, `PAN_VINO`, `PATATA_BLANDA`, `PERRO`, `PETACA_BLANCA`, `PIDIO`, `SOMBRA`, `TOMAS`.
  - Monologue: `monologue` (`FREE` in `audios/` and `grbas/Free.csv`; listed as `ESPONTANEA` inside `metadata_*.csv`).
- **Auxiliary Joins:** `metadata/metadata_hc.csv` (`1,444` rows, `23` cols) + `metadata/metadata_pd.csv` (`1,459` rows, `23` cols); 33 per-task CSVs in `grbas/` (`GRBAS_FILE_FOR_TASK`); transcripts in `transcriptions/<stem>.txt`.
- **Frame-Level Audit Metrics (`_frame_quality_metrics`):** Non-overlapping `20 ms` frames (`win = max(1, round(0.02 * rate))`), clipping threshold `max(|data|) >= 0.99`, RMS in dBFS `20 * log10(max(rms, 1e-12))`, peak in dBFS, DC offset `mean(mono)`, silence ratio = fraction of frames with `frame_rms < max(10**(-45/20), 0.01 * max(frame_rms))`, estimated SNR proxy = `10 * log10(max(P95(frame_pow), 1e-12) / max(P10(frame_pow), 1e-12))`, raw SHA-256 + decoded `<f8` PCM SHA-256.

### 2.2 Cohort Integrity, Quarantined IDs, & Metadata Anomalies
| Metric | Value | Notes |
|---|---:|---|
| Total WAVs scanned (`audios/`) | `2,976` | Zero corrupt WAVs (`0`), zero SHA-256 duplicates (`0`), zero PCM duplicates (`0`) |
| Audio encoding uniformity | `44,100 Hz`, `1 ch`, `PCM_16` | Uniform across all `2,976` files |
| Distinct filename 4-digit IDs | `112` | Matches `108` paper speakers + `4` unverified IDs |
| **Verified metadata cohort** | **`108` speakers (`2,905` WAVs)** | **`55 HC` (`1,445` WAVs), `53 PD` (`1,460` WAVs)**; includes `HC_I2_0063.wav` & `PD_E2_0078.wav` missing from metadata `Audio` paths |
| **Quarantined unverified IDs** | **`4` IDs (`71` WAVs)** | `0059` (`5` PD WAVs), `0068` (`25` WAVs: `HC_*` + `PD_PATAKA_0068`), `0069` (`26` WAVs: `HC_*` + `PD_PATAKA_0069`), `0084` (`15` HC WAVs). Zero metadata rows in CSVs -> `verified_cohort = False` |
| Clipping `>= 0.5%` frames | `16` recordings | Across verified cohort |
| GRBAS rows matched | `2,811 / 2,905` | Matched across `(task, speaker_id)` |
| Transcription files matched | `1,769 / 2,905` | `.txt` files matching WAV stems |
| HC `Medication status='ON'` anomaly | `1` speaker (`0045`) | `Medication=NaN`; retained as verified HC |
| Missing demographics (HC only) | `2` speakers | `0121` missing Sex & Age; `0135` missing Age |

### 2.3 Task Counts Across Verified 108 Speakers (`audit_task_counts.csv`)
| Task Family | Task Codes | HC WAVs | PD WAVs | Total |
|---|---|---:|---:|---:|
| `vowel_a` | `A1` (`55/52`), `A2` (`52/52`), `A3` (`3/29`) | `110` | `133` | `243` |
| `vowel_e` | `E1` (`25/52`), `E2` (`53/44`), `E3` (`2/24`) | `80` | `120` | `200` |
| `vowel_i` | `I1` (`55/52`), `I2` (`44/52`), `I3` (`1/26`) | `100` | `130` | `230` |
| `vowel_o` | `O1` (`55/44`), `O2` (`52/52`), `O3` (`2/28`) | `109` | `124` | `233` |
| `vowel_u` | `U1` (`55/47`), `U2` (`23/5`), `U3` (`0/1`) | `78` | `53` | `131` |
| `ddk` | `PATAKA` (`50/49`) | `50` | `49` | `99` |
| `listen_repeat` | `ABLANDADA`..`TOMAS` (`53–55` HC, `50–52` PD per sentence) | `867` | `828` | `1,695` |
| `monologue` | `FREE` (`51/23`) | `51` | `23` | `74` |
| **Total Verified** | **33 tasks** | **`1,445`** | **`1,460`** | **`2,905`** |

> **Class-imbalanced task missingness:** Repetition-3 vowels (`A3, E3, I3, O3`) are overwhelmingly PD (`1–3` HC vs `24–29` PD), whereas `U2` (`23` HC vs `5` PD) and `FREE` (`51` HC vs `23` PD) are heavily HC-skewed.

### 2.4 Metadata Columns (`audit_metadata_columns.csv`, 46 Entries)
- **HC CSV (`metadata_hc.csv`, 1,444 rows):** `ID` (1,444 non-null), `Group` (1,444), `Date ` (1,415), `Sex` (1,416), `Age` (1,388), `Diagnosis` (1,444), `Vocal tremor`..`Hypophonic voice` (6 binary flags, 1,444), `Occupation` (1,056), `Fiber/VocalFolds` (1,444), `Observations` (768), `Medication status` (25), `Audio` (1,444), plus all-null columns `Time Disease (years)`, `UPDRS scale`, `H-Y Stadium`, `Date Evaluation Scales `, `Medication `, `Doctor`.
- **PD CSV (`metadata_pd.csv`, 1,459 rows):** same schema (`Vocal folds analysis` replaces `Fiber/VocalFolds`), all non-null on `ID`..`Hypophonic voice`, plus `Time Disease (years)` (1,315), `UPDRS scale` (1,289; 47/53 PD speakers), `H-Y Stadium` (1,431; 52/53 PD speakers), `Date Evaluation Scales ` (1,079), `Medication ` (1,136), `Medication status` (1,459: `50 ON`, `1 'ON '`, `2 OFF`), `Occupation` (1,400), `Observations` (924), `Doctor` (1,150).
- **Strict exclusion rule:** `UPDRS scale`, `H-Y Stadium`, `Time Disease (years)`, `Medication `, `Medication status`, `Date `, and `Doctor` are **never** supplied as features or targets in any screening model.

### 2.5 Signal Quality & Confound Tests (`audit_summary.json`, `audit_quality_summary.csv`)
| Quantity | HC Verified | PD Verified | Test & p-value |
|---|---:|---:|---|
| Age (years, `53` HC w/ age, `53` PD) | `64.04 ± 10.36` | `71.13 ± 10.72` | Two-sided Mann-Whitney $U$, $p = 4.597 \times 10^{-4}$ |
| Sex distribution | `28 M, 26 F, 1 Unknown` | `33 M, 20 F` | Fisher exact OR = `1.532`, $p = 0.3306$ |
| Recording date ordinal | `2016-05` to `2018-06` | `2016-01` to `2017-11` | Speaker Mann-Whitney $U$, $p = 1.906 \times 10^{-11}$ |
| Recording duration (s) | `5.44 ± 9.15` (med `3.54`, IQR `2.80–4.40`) | `3.94 ± 4.27` (med `3.38`, IQR `2.41–4.03`) | Speaker-mean MW $U$, $p = 4.072 \times 10^{-9}$ |
| Estimated SNR proxy (dB) | `21.97 ± 13.37` (med `27.68`, IQR `4.92–32.59`) | `19.78 ± 12.54` (med `23.27`, IQR `5.63–30.19`) | Speaker-mean MW $U$, $p = 2.812 \times 10^{-4}$ |
| Silence ratio | `0.273 ± 0.219` (med `0.309`) | `0.211 ± 0.199` (med `0.208`) | Speaker-mean MW $U$, $p = 4.824 \times 10^{-7}$ |
| RMS level (dBFS) | `-33.44 ± 5.54` (med `-33.92`) | `-33.71 ± 5.93` (med `-34.02`) | Audited (range `-52.33` to `-5.87`) |
| Clipping ratio (`>=0.99`) | `9.0e-6 ± 2.07e-4` (max `0.00541`) | `6.7e-5 ± 6.19e-4` (max `0.00796`) | Audited (`16` files `>=0.005`) |

### 2.6 Sibling Corpora Detected Under `datsets/` (`audit_other_corpora.csv`, `rglob("*.wav")` / `rglob("*.csv")`)
| Folder | Symlink | `*.wav` Count | `*.csv` Count | Notes |
|---|---|---:|---:|---|
| `NeuroVoz` | No | `3,639` | `36` | Includes `audios/` (`2,976` usable `.wav` + `._*`/subtree entries) and `33` GRBAS + `2` metadata + features CSVs |
| `italian` | No | `831` | `0` | Elderly HC (`44` `VA` takes) & PD (`55` `VA` takes on disk, `54` extracted); `15 Young HC` has `B1/B2/PR1` only |
| `ah-phonation-classification` | No | `139` | `0` | Contains `hotdesk-vowels` (`3` WAVs: `P01_VWL.wav`, `P03_VWL.wav`, `P04_VWL.wav`) & links |
| `figshare-and-bigvsan` | No | `12,079` | `0` | Present under `datsets/`; not used in NeuroVoz training |
| `pc-gita` | No | `900` | `0` | Present under `datsets/`; excluded from NeuroVoz study |
| `saarbruecken-vowels` | Yes | `36` | `0` | Linked auxiliary vowel samples |
| `vocalset` | Yes | `100` | `0` | Linked auxiliary singing vowel samples |
| `mpower-synthetic-fixture` | No | `191` | `4` | Synthetic mPower test fixture |
| `uci-parkinsons-174`, `uci-telemonitoring`, `watch-pd` | No | `0` | `0` | Metadata / non-WAV tabular folders |

---

## 3. Phase 1 — Split Design & Zero-Leakage Manifest (`neurovoz/splits.py`)

- **Partitioning Rule:** Stratified speaker-level `train_test_split` with `test_size = 0.20`, `random_state = 42` on `108` verified speakers (`sort_values("speaker_id")`).
- **Strata Construction (`_build_strata`):** `class_label + "_" + sex_label + "_" + age_band`, where `age_band = "ge68"` (`>=68.0`), `"lt68"` (`<68.0`), or `"unknown"` (`NaN`); any stratum with `<2` speakers falls back to `class_label + "_" + sex_label`, then `class_label`.
- **Manifest Verification & Checksum:** Saved to `results/neurovoz/split_manifest.json` with SHA-256 `eade7a2efd62f488e639627439c50beca74f1473fb6bc91ecc8deca37f94a22a`.

| Partition | Speakers | Class Counts | Sex Counts (Total) | Non-Null Age Mean ± SD | Recordings (`manifest`) | `extract_ok` |
|---|---:|---|---|---|---:|---:|
| **Development** | `86` | `44 HC, 42 PD` | `F: 36 (20 HC, 16 PD)`, `M: 49 (23 HC, 26 PD)`, `Unknown: 1 HC` (`0121`) | `HC F: 66.90±11.33` (`n=20`), `HC M: 62.23±7.44` (`n=22`), `PD F: 69.63±8.08` (`n=16`), `PD M: 71.54±12.04` (`n=26`); `0121` & `0135` HC missing age | `2,320` | `2,298` (`85/86` speakers have `/a/`; PD `0108` has `FREE` only) |
| **Locked Test** | `22` | `11 HC, 11 PD` | `F: 10 (6 HC, 4 PD)`, `M: 12 (5 HC, 7 PD)` | `HC F: 65.50±16.34`, `HC M: 58.80±7.98`, `PD F: 75.00±8.45`, `PD M: 70.86±13.28` | `585` | `577` (`22/22` speakers have `/a/`, `45/47` takes ok) |

- **Outer 5×3 Repeat Fold Sizes (Verified HC / PD per Fold):**
  - `repeat_0` (`random_state=42`): HC `{0:9, 1:9, 2:9, 3:8, 4:9}`, PD `{0:9, 1:8, 2:8, 3:9, 4:8}`
  - `repeat_1` (`random_state=43`): HC `{0:9, 1:9, 2:8, 3:9, 4:9}`, PD `{0:8, 1:9, 2:9, 3:8, 4:8}`
  - `repeat_2` (`random_state=44`): HC `{0:9, 1:9, 2:9, 3:8, 4:9}`, PD `{0:8, 1:9, 2:8, 3:9, 4:8}`
- **Inner CV (`inner_cv_folds`):** `StratifiedGroupKFold(n_splits=min(5, min_class_speakers, n_spk), shuffle=True, random_state=inner_seed)` on outer training recordings grouped by `speaker_id`, with `inner_seed = 42 + 100 + rep_idx*10 + fold` inside CV (`SEED+200+fold` in degradation, `SEED+300` in cross-corpus, `SEED+500` in primary bundle refit, `SEED+600` in secondary test refits).

---

## 4. Shared Acoustic Feature Extraction (`neurovoz/features.py` & `neurovoz/wavlm.py`)

### 4.1 Direct Reuse of `phase9/acoustics.py`
- **Frozen Shared Constants (`phase9.acoustics`):** `FLOOR = 60.0 Hz`, `CEILING = 600.0 Hz`, `STEP = 0.01 s`, `MIN_VOICED = 0.7 s`, `MAX_BYTES = 12,582,912` (12 MiB). `phase9/acoustics.py` was **not edited** (checksum preserved for `italian_validation`).
- **Decoding (`decode`):** `max_seconds = 30` for vowels (`task_family.startswith("vowel_")`), `max_seconds = 120` for DDK / listen-and-repeat / monologue.
- **Segment Selection Rules (`extract_from_sample`):**
  1. For `vowel_a` with `enforce_ah_gate=True`, `phase9.acoustics.prepare(sample)` is attempted first (`accepts_ah` strict app gate). If it raises `Retake` or `PraatError`, the failure reason is stored in `app_gate_reason`, `app_gate_passed=False`, and `_longest_voiced_bounds` is applied without failing extraction.
  2. `_longest_voiced_bounds(sample, min_voiced=0.7)`: rejects `clipping >= 0.005` (`0.5%`), `rms < 10**(-50/20)` (`-50 dBFS`), or `duration < min_voiced`; computes `sound.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=600.0)`; selects longest continuous voiced run `>= min_voiced` and crops centered window up to `min(3.0 s, end - start)`.
  3. `_active_speech_bounds(sample, min_duration=0.7)` (DDK, listen-and-repeat, monologue): rejects `clipping >= 0.01` (`1%`) or `duration < 0.7 s`; flags 20 ms win / 10 ms hop frames active if `db > max(p10 + 8.0, p90 - 35.0)` or AC pitch `f0 > 0`; requires `>= 20` active frames and `>= 0.7 s` active span from first to last active frame.

### 4.2 Feature Set Inventory (`81` Vowel / `91` Speech Features)
1. **Core App Voice Quality (`phase9.acoustics.measure`, 13 extracted -> 11 non-redundant in Branch A):**
   - For vowels: `measure(sample, bounds)` directly on `(start_sample, end_sample)`.
   - For DDK & connected speech: `measure(sample, v_bounds)` where `v_bounds = _longest_voiced_bounds(sample, min_voiced=0.30)` (`NaN` if no `>=0.30 s` voiced run exists, e.g. rapid stop bursts in DDK).
   - **Included in `CORE_NONREDUNDANT_FEATURES` (11):** `jitter_local_pct`, `jitter_abs_us`, `jitter_rap_pct`, `jitter_ppq5_pct`, `shimmer_local_pct`, `shimmer_db`, `shimmer_apq3_pct`, `shimmer_apq5_pct`, `shimmer_apq11_pct`, `hnr_db`, `nhr_ratio`.
   - **Extracted for app parity check but excluded from multivariate models (2):** `jitter_ddp_pct` (`= 3 * RAP`), `shimmer_dda_pct` (`= 3 * APQ3`).
2. **Prosody & Formants (`PROSODY_FEATURES`, 12 features on selected segment):**
   - `f0_mean_hz`, `f0_sd_hz`, `f0_range_hz`, `f0_median_hz`, `f0_iqr_st` (in semitones `12*log2(f0)`, computed when `>=3` voiced frames exist from `to_pitch_ac(0.01, 60.0, 600.0)`).
   - `cpps_db`: Praat `"To PowerCepstrogram"` `(pitch_floor=60.0, time_step=0.002, max_freq=5000.0, pre_emphasis=50.0)` -> `"Get CPPS"` `(subtract_tilt=False, time_avg_win=0.02, quef_avg_win=0.0005, peak_search_pitch_floor=60.0, 330.0, tolerance=0.05, "Parabolic", 0.001, 0.0, "Straight", "Robust")`.
   - `f1_median_hz`, `f2_median_hz`, `f3_median_hz`, `f1_sd_hz`, `f2_sd_hz`, `f3_sd_hz`: Praat `to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500.0, window_length=0.025, pre_emphasis_from=50.0)` sampled at voiced frames (`>=3` finite positive values required).
3. **Spectral & Cepstral (`MFCC_FEATURES` 52 + `SPECTRAL_FEATURES` 6 = 58 features):**
   - Framing: `win_len = max(64, round(0.025 * rate))`, `hop = max(16, round(0.010 * rate))`, Hamming window, `nfft = next_pow2(win_len)`.
   - Bandwidth harmonization: spectrum restricted to `freqs <= min(8000.0, rate / 2.0)` so `44.1 kHz` and `16 kHz` share the `0–8 kHz` spectral band.
   - `spectral_centroid_mean_hz` / `std`, `spectral_rolloff85_mean_hz` / `std`, `spectral_flux_mean` / `std` (Euclidean diff of L2-normalized magnitude spectra).
   - `40`-band triangular mel filterbank from `50.0 Hz` to `min(8000.0, rate/2 - 50.0)` -> log power -> orthonormal DCT-II for `mfcc_1..13` (`mean` & `std` = 26) -> HTK-style delta (`N = 2`, edge-padded when `n_frames >= 5`, denominator `10.0`) for `dmfcc_1..13` (`mean` & `std` = 26).
4. **Rhythm & Pause (`RHYTHM_FEATURES`, 10 speech-only features added for `SPEECH_BRANCH_A_FEATURES` = 91 total):**
   - `20 ms` win / `10 ms` hop dB contour + aligned AC pitch mask; inactive runs `>= 0.20 s` counted as pauses (`pause_count`, `pause_rate_hz`, `pause_ratio`, `pause_duration_mean_s`, `pause_duration_std_s`).
   - 7-point Hanning-smoothed dB contour peak picking (`scipy.signal.find_peaks` with `height=max(p15+6.0, max-25.0)`, `distance=8`, `prominence=2.5`), ISIs filtered `<= 1.5 s`: `syllable_count`, `syllable_rate_hz`, `isi_cv` (`>=2` clean ISIs), `voiced_fraction`, `intensity_iqr_db` (IQR of active frame dB, `>=4` frames).

### 4.3 Extraction Coverage & Strict `accepts_ah` Pass Rate (Observed)
| Partition & Task | Total WAVs | `extract_ok` | Failed | Unique Speakers OK | `app_gate_passed` | Recorded Failure Messages |
|---|---:|---:|---:|---:|---:|---|
| Dev `vowel_a` | `196` | `195` | `1` | `85 / 86` (`0108` has `FREE` only) | `106 / 195` (`54.4%`) | `HC_A2_0056.wav`: Duration `0.53 s < 0.70 s` |
| Dev `vowel_e` | `158` | `148` | `10` | `85` | `0` | Clipping `>0.5%`, too little voiced, duration `<0.70 s` |
| Dev `vowel_i` | `184` | `182` | `2` | `85` | `0` | Same QC rules across all non-`/a/` dev fails (`22` total) |
| Dev `vowel_o` | `187` | `184` | `3` | `85` | `0` | (`Clipping ratio` / `Too little voiced` / `Duration`) |
| Dev `vowel_u` | `104` | `104` | `0` | `83` | `0` | — |
| Dev `ddk` | `79` | `79` | `0` | `79` | `0` | — |
| Dev `listen_repeat` | `1,354` | `1,348` | `6` | `85` | `0` | QC rejection on `6` sentences |
| Dev `monologue` | `58` | `58` | `0` | `58` | `0` | — |
| **Test `vowel_a`** | **`47`** | **`45`** | **`2`** | **`22 / 22`** | **`16 / 45` (`35.6%`)** | `PD_A1_0070.wav` (too little voiced), `PD_A1_0078.wav` (`RMS < -50 dBFS`) |
| Test other tasks | `538` | `532` | `6` | `16–22` | `0` | `vowel_e` (`4` fail), `vowel_o` (`2` fail); `21 e`, `22 i`, `22 o`, `19 u`, `20 ddk`, `22 lr`, `16 mono` |

### 4.4 Branch B — Frozen `WavLM-base` Embeddings (`neurovoz/wavlm.py`)
- **Model & Checkpoint:** Local offline `~/.local/share/neurovox/short-voice/checkpoint` (`model_type="wavlm"`, `_name_or_path="./wavlm-base"`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `feat_extract_norm="group"`, `conv_stride=[5, 2, 2, 2, 2, 2, 2]`), `eval().requires_grad_(False)`, `torch.manual_seed(42)`, `torch.set_num_threads(2)`.
- **Preprocessing & Pooling:** Uses exact same `(start_sample, end_sample)` segment as Branch A, resampled via `scipy.signal.resample_poly` to `16,000 Hz` (`float32`), capped at `15 s` (`240,000` samples), batched in size `16` with `Wav2Vec2FeatureExtractor`, mean-pooled over attention-masked non-padded frames of `last_hidden_state` -> `768` dimensions.
- **Extracted Scope:** Development `extract_ok` recordings across `vowel_a` (`195`), `ddk` (`79`), and `listen_repeat` (`1,348`) = **`1,622` rows × `775` columns** saved in `data/neurovoz_cache/dev_wavlm.parquet`.

---

## 5. Phase 2 — Exploratory Statistical Tests & Findings (`neurovoz/explore.py`, `n = 86` Dev Speakers)

> **Statistical Conventions:** Two-sided Mann-Whitney $U$ (`scipy.stats.mannwhitneyu`), Cliff's $\delta = P(X_{\text{PD}} > X_{\text{HC}}) - P(X_{\text{PD}} < X_{\text{HC}})$ with `2,000`-draw stratified bootstrap 95% CIs (`seed=42`), directional single-feature AUROC = $\max(U/(n_1 n_0), 1 - U/(n_1 n_0))$, and Benjamini-Hochberg FDR ($\alpha = 0.05$). Speaker-level arithmetic means per task family are used unless noted otherwise.

### 5.1 Test 1 & Test 2 — Per-Task Feature Effects & Task Signal Comparison
Task-level 5×3 speaker-grouped `LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=42)` (threshold `0.50`, `SimpleImputer(median)` + `StandardScaler` inside folds) sorted by CV AUROC:

| Task Family | Speakers (HC / PD) | FDR-Sig / Total Features | Top Feature | Top $\delta$ [95% CI] ($q$-value) | Task LogReg CV AUROC [95% CI] | Task Bal. Acc. [95% CI] |
|---|---:|---:|---|---|---:|---:|
| `ddk` | `79` (`40/39`) | `16 / 91` | `spectral_centroid_mean_hz` | `-0.612` `[-0.795, -0.409]` ($2.71\times 10^{-4}$) | **`0.901`** `[0.824, 0.957]` | `0.823` `[0.733, 0.899]` |
| `listen_repeat` | `85` (`44/41`) | `31 / 91` | `voiced_fraction` | `+0.834` `[+0.694, +0.942]` ($3.52\times 10^{-9}$) | `0.864` `[0.782, 0.930]` | `0.750` `[0.655, 0.835]` |
| `monologue` | `58` (`42/16`) | `2 / 91` | `syllable_count` | `-0.613` `[-0.815, -0.390]` ($0.0318$) | `0.804` `[0.646, 0.930]` | `0.734` `[0.601, 0.859]` |
| `vowel_e` | `85` (`44/41`) | `8 / 81` | `mfcc_11_std` | `+0.538` `[+0.328, +0.721]` ($1.65\times 10^{-3}$) | `0.760` `[0.650, 0.853]` | `0.683` `[0.578, 0.778]` |
| `vowel_o` | `85` (`44/41`) | `19 / 81` | `dmfcc_1_std` | `+0.500` `[+0.283, +0.710]` ($6.02\times 10^{-3}$) | `0.752` `[0.636, 0.850]` | `0.740` `[0.634, 0.826]` |
| `vowel_u` | `83` (`44/39`) | `4 / 81` | `mfcc_1_std` | `+0.563` `[+0.351, +0.758]` ($8.67\times 10^{-4}$) | `0.741` `[0.624, 0.847]` | `0.710` `[0.610, 0.805]` |
| `vowel_i` | `85` (`44/41`) | `21 / 81` | `mfcc_6_mean` | `-0.599` `[-0.778, -0.404]` ($1.69\times 10^{-4}$) | `0.711` `[0.594, 0.815]` | `0.671` `[0.565, 0.766]` |
| **`vowel_a`** | **`85` (`44/41`)** | **`25 / 81`** | **`mfcc_8_std`** | **`+0.569` `[+0.369, +0.750]` ($5.32\times 10^{-4}$)** | **`0.701` `[0.581, 0.807]`** | **`0.634` `[0.529, 0.736]`** |

- **Top `/a/` separators (`explore_feature_effects.csv`):** `#1 mfcc_8_std` ($\delta=+0.569$, $q=5.32\times 10^{-4}$, AUROC `0.784`), `#2 mfcc_9_std` ($\delta=+0.529$, `[+0.308, +0.716]`, $q=1.13\times 10^{-3}$, AUROC `0.764`), `#3 dmfcc_1_std` ($\delta=+0.494$, `[+0.266, +0.707]`, $q=2.02\times 10^{-3}$, AUROC `0.747`).

### 5.2 Test 3 — Within-Speaker Repetition Consistency (`45` Tests: 9 Features × 5 Vowels)
- **Parameters:** Computed across speakers with `>= 2` valid repetitions per vowel; sample `CV = std(ddof=1) / max(|mean|, 1e-6)` for `jitter_local_pct`, `shimmer_local_pct`, `f0_mean_hz`, `cpps_db`, `f1_median_hz`, `f2_median_hz`, `spectral_centroid_mean_hz`, and sample `SD` for `hnr_db`, `mfcc_1_mean`.
- **Result:** Only **`1 / 45` test survived BH-FDR**: `vowel_e:f0_mean_hz` CV ($\delta = -0.634$, `[-0.863, -0.397]`, $p = 2.40\times 10^{-4}$, $q = 0.0108$), with **HC more variable than PD** (`HC med = 0.0394` vs `PD med = 0.0146`). Next smallest nominal $p$ was `vowel_a:hnr_db` SD ($\delta = -0.380$, `[-0.611, -0.138]`, $p = 0.00294$, $q = 0.0662$, NS). Caveat: repetition-3 takes (`A3, E3, I3, O3`) are mostly PD while `HC` usually has only `2` takes.

### 5.3 Test 4 — Age & Sex Confounding and Inside-Fold OLS Residualization (`81` `/a/` Features)
- **Parameters:** Spearman $r$ vs Age (`age_fdr_sig`); Mann-Whitney Male vs Female (`500` bootstrap draws, `sex_fdr_sig`); inside-fold OLS design `X = [1, age, is_male]` (`np.linalg.lstsq`, training-fold median Age / mode Sex) pooled over `5×3` folds to test speaker-mean residuals (`adj_fdr_sig`); plus sex-stratified Cliff's $\delta$.
- **Observed counts (`explore_confounding.csv`):** **`42 / 81`** features correlate with Age (FDR), **`28 / 81`** differ by Sex (FDR), **`25 / 81`** unadjusted PD vs HC (FDR), and **`13 / 81` survive inside-fold OLS Age+Sex adjustment (BH-FDR $q < 0.05$)**:
  - Top surviving features (`abs_adj_delta`): `mfcc_8_std` ($\delta_{\text{raw}}=+0.569 \to \delta_{\text{adj}}=+0.465$ `[+0.245, +0.680]`, $q=0.0188$; Male $\delta=+0.586$, Female $\delta=+0.475$), `f0_median_hz` ($\delta_{\text{raw}}=+0.266 \text{ NS} \to \delta_{\text{adj}}=+0.410$ `[+0.177, +0.615]`, $q=0.0262$; M vs F sex $\delta=-0.854$, $q=2.13\times 10^{-9}$ — sex confounding suppressed the PD higher-F0 shift), `f0_mean_hz` ($\delta_{\text{adj}}=+0.407$, $q=0.0262$), `dmfcc_1_std` ($\delta_{\text{adj}}=+0.400$, $q=0.0262$), `mfcc_9_std` ($\delta_{\text{adj}}=+0.398$, $q=0.0262$), plus `dmfcc_7_std`, `mfcc_5_std`, `dmfcc_8_std`, `dmfcc_11_std`, `dmfcc_10_std`, `mfcc_13_std`, `mfcc_1_std`, `dmfcc_9_std` ($q \in [0.0303, 0.0499]$).

### 5.4 Test 5 — Unsupervised Embedding Structure (`fig07_embedding_structure`)
- **Parameters:** `SimpleImputer(median)` + `StandardScaler` on `85` dev `/a/` speakers (`81` features); `PCA(n_components=2, random_state=42)` and `TSNE(n_components=2, perplexity=20, init="pca", learning_rate="auto", random_state=42)`.
- **Observed Variance Explained:** `PC1 = 30.71%`, `PC2 = 10.48%` (`41.20%` total across first 2 PCs). Visual coloring confirms clustering strongly aligns with **Sex** (F0/formant shift) and **Recording Date** alongside disease class.

### 5.5 Test 6 — DDK & Connected-Speech Rhythm/Prosody (`39` Tests: `13` Features × `3` Tasks)
- **FDR-Significant Separators (`explore_ddk_prosody.csv`):**
  - `ddk` (`8 / 13` sig): `syllable_rate_hz` ($\delta=-0.471$, `[-0.674, -0.231]`, $q=0.00264$; PD `6.22` vs HC `6.90 Hz`), `syllable_count` ($\delta=-0.463$, PD `58` vs HC `86`), `voiced_fraction` ($\delta=+0.446$, PD `0.571` vs HC `0.480`), `f0_sd_hz` ($\delta=+0.365$), `f0_iqr_st` ($\delta=+0.335$), `pause_rate_hz` ($\delta=+0.288$), `pause_ratio` ($\delta=+0.285$), `isi_cv` ($\delta=+0.297$, PD `0.372` vs HC `0.284`, $q=0.0377$).
  - `listen_repeat` (`11 / 13` sig): `voiced_fraction` ($\delta=+0.834$, $q=5.02\times 10^{-10}$; PD `0.800` vs HC `0.724`), `pause_rate_hz` ($\delta=-0.626$), `pause_count` ($\delta=-0.593$), `syllable_count` ($\delta=-0.584$), `pause_ratio` ($\delta=-0.527$), `intensity_iqr_db` ($\delta=-0.456$), `pause_duration_mean_s` ($\delta=-0.435$), `pause_duration_std_s` ($\delta=-0.405$), `f0_range_hz` ($\delta=-0.406$), `f0_sd_hz` ($\delta=-0.330$), `isi_cv` ($\delta=-0.327$). *(Caveat: higher `voiced_fraction` and lower pause counts in PD `listen_repeat` may reflect shorter silence padding around clips as well as speech rate differences — cross-check against Artifact Detector §5.7.)*
  - `monologue` (`4 / 13` sig, caveats `16 PD` vs `42 HC`): `syllable_count` ($\delta=-0.613$, PD `66.5` vs HC `121.5`, $q=0.00454$), `f0_range_hz` ($\delta=-0.539$, PD `452.1` vs HC `518.3 Hz`, $q=0.0110$), `pause_count` ($\delta=-0.451$), `pause_duration_mean_s` ($\delta=+0.426$, PD `0.877 s` vs HC `0.639 s`, $q=0.0428$).

### 5.6 Test 7 — GRBAS Clinical Validity (`54` Tests, `/a/` Dev Speakers)
- **GRBAS vs Class (`6` scales):** `grbas_G` ($\delta=+0.341$, `[+0.122, +0.554]`, $q=0.00733$), `grbas_A` ($\delta=+0.286$, `[+0.075, +0.493]`, $q=0.0124$), `grbas_TOTAL` ($\delta=+0.353$, `[+0.135, +0.565]`, $q=0.00569$) separate PD from HC; `grbas_R` ($q=0.117$) and `grbas_B` ($q=0.111$) were NS; `grbas_S` was constant `0` ($\delta=0.0$, $p=1.0$).
- **Top Acoustic–GRBAS Spearman Correlations (`48` tests):** `cpps_db` vs `grbas_G` ($r=-0.594$, $q=1.44\times 10^{-7}$), `cpps_db` vs `grbas_TOTAL` ($r=-0.576$, $q=2.85\times 10^{-7}$), `cpps_db` vs `grbas_B` ($r=-0.535$, $q=2.86\times 10^{-6}$), `jitter_local_pct` vs `grbas_B` ($r=+0.499$, $q=1.68\times 10^{-5}$), `f0_sd_hz` vs `grbas_A` ($r=+0.496$, $q=1.68\times 10^{-5}$), `jitter_local_pct` vs `grbas_TOTAL` ($r=+0.474$) & `grbas_G` ($r=+0.465$), `hnr_db`/`nhr_ratio` vs `grbas_B`/`G`/`TOTAL` ($|r|=0.421–0.445$).

### 5.7 Test 8 — Non-Voice Artifact Detector (`explore_artifact_detector.csv`)
8 non-voice features (`duration_s`, `estimated_snr_db`, `rms_dbfs`, `peak_dbfs`, `silence_ratio`, `clipping_ratio`, `dc_offset`, `file_size_bytes`) ± `date_ordinal` evaluated with identical `5×3` CV `LogisticRegression`:

| Scope | Feature Set | Speakers | AUROC [95% CI] | Bal. Acc. [95% CI] |
|---|---|---:|---:|---:|
| `vowel_a_only` | `signal_quality_only` | `85` | **`0.740`** `[0.626, 0.844]` | `0.683` `[0.588, 0.779]` |
| `vowel_a_only` | `signal_quality_plus_date` | `85` | **`0.877`** `[0.794, 0.944]` | `0.812` `[0.720, 0.893]` |
| `listen_repeat_only` | `signal_quality_only` | `85` | **`0.894`** `[0.809, 0.965]` | `0.871` `[0.790, 0.941]` |
| `listen_repeat_only` | `signal_quality_plus_date` | `85` | `0.911` `[0.833, 0.975]` | `0.848` `[0.766, 0.919]` |
| `all_tasks_mean` | `signal_quality_only` | `86` | `0.877` `[0.788, 0.953]` | `0.801` `[0.717, 0.882]` |
| `all_tasks_mean` | `signal_quality_plus_date` | `86` | `0.899` `[0.814, 0.970]` | `0.895` `[0.825, 0.953]` |

### 5.8 Test 9 — Feature Collinearity & VIF Pruning (`explore_redundancy_vif.csv`)
- **All `81 / 81` `/a/` features** have full-set `VIF >= 10` (highest: `shimmer_db` `4,271.3`, `f0_median_hz` `4,150.6`, `f0_mean_hz` `4,068.4`, `jitter_local_pct` `3,788.8`, `jitter_rap_pct` `3,643.4`, `shimmer_local_pct` `2,920.3`).
- **Greedy `VIF < 10` Pruning:** Drops highest-VIF feature iteratively until all remaining features have `VIF < 10`, retaining **`47` features** (maximum remaining `VIF = 9.929` on `mfcc_8_std`).

---

## 6. Phase 3 — Baselines & 500-Permutation Null (`neurovoz/baselines.py`)

### 6.1 Baseline Configurations & Results (`5×3` Dev Speaker CV, `baselines_summary.csv`)
`logreg` = `SimpleImputer(median)` + `StandardScaler` + `LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)`; `lgbm` = `SimpleImputer(median)` + `LGBMClassifier(class_weight="balanced", n_estimators=100, learning_rate=0.05, num_leaves=7, random_state=42)`; threshold chosen by development pooled Youden's $J$ (`0.50` for `majority_class`).

| Baseline | Speakers | Threshold | AUROC [95% CI] | Bal. Acc. [95% CI] | Sens. | Spec. | AUPRC | MCC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority_class` | `86` | `0.500` | `0.500` `[0.500, 0.500]` | `0.500` `[0.500, 0.500]` | `0.000` | `1.000` | `0.488` | `0.000` | `0.488` | `0.488` |
| `age_plus_sex_logreg` | `86` | `0.568` | **`0.637`** `[0.512, 0.750]` | `0.681` `[0.588, 0.765]` | `0.476` | `0.886` | `0.700` | `0.399` | `0.237` | `0.104` |
| `age_plus_sex_lgbm` | `86` | `0.450` | `0.615` `[0.492, 0.735]` | `0.662` `[0.558, 0.756]` | `0.619` | `0.705` | `0.591` | `0.325` | `0.240` | `0.117` |
| `single_jitter_local` | `85` | `0.537` | `0.535` `[0.411, 0.660]` | `0.581` `[0.486, 0.676]` | `0.366` | `0.795` | `0.575` | `0.179` | `0.247` | `0.048` |
| `single_shimmer_local` | `85` | `0.497` | `0.548` `[0.424, 0.666]` | `0.622` `[0.517, 0.721]` | `0.585` | `0.659` | `0.516` | `0.245` | `0.253` | `0.070` |
| `single_hnr_db` | `85` | `0.527` | `0.249` `[0.148, 0.359]` | `0.502` `[0.455, 0.549]` | `0.049` | `0.955` | `0.369` | `0.008` | `0.259` | `0.185` |
| `vowel_a_logreg_default` | `85` | `0.321` | `0.701` `[0.581, 0.807]` | `0.699` `[0.598, 0.791]` | `0.829` | `0.568` | `0.680` | `0.410` | `0.250` | `0.191` |
| `vowel_a_plus_demographics_check` | `85` | `0.362` | `0.701` `[0.581, 0.805]` | `0.686` `[0.583, 0.780]` | `0.780` | `0.591` | `0.685` | `0.377` | `0.254` | `0.179` |

### 6.2 Label-Permutation Null (`500` Draws, `permutation_null.csv`)
- **Protocol:** `500` speaker-level permutations (`np.random.default_rng(42).permutation`) of `y` on `85` dev `/a/` speakers evaluated across the identical `5×3` CV folds with `LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)`.
- **Observed vs Null:**
  - Null AUROC: `0.4917 ± 0.0883`, 95th percentile = `0.6409`.
  - Observed `/a/` LogReg AUROC (`0.7012`): exceeded by `4 / 500` null draws -> empirical **$p = (1 + 4) / 501 = 0.00998$**.
  - Observed `/a/` LogReg Bal. Acc. (`0.6987`): exceeded by `0 / 500` null draws -> empirical **$p = (1 + 0) / 501 = 0.001996$**.

---

## 7. Phase 4 — Nested 5×3 CV Training, Calibration, & Explainability (`neurovoz/train.py`)

### 7.1 Training Pipeline, Weighting, & Hyperparameter Grids
- **Sample Weighting (`speaker_balanced_weights`):** Assigns equal total weight per speaker within each class, balanced across classes:
  $$w_i = \frac{0.5 \cdot (N_{\text{HC,spk}} + N_{\text{PD,spk}}) / N_{\text{class}(i),\text{spk}}}{\text{recordings\_of\_speaker}_i}$$
- **Preprocessing Inside Every Fold:** `SimpleImputer(strategy="median")` -> `StandardScaler()`. Zero test/validation statistics leak into imputer/scaler/hyperparameter selection/Platt scaling.
- **Branch A Hyperparameter Grids (`model_grid`, `21` configs × `15` outer folds = `315` fits per task):**
  1. `logreg_l2`: `LogisticRegression(C=c, class_weight=None, max_iter=3000, random_state=42)` for `C in {0.01, 0.1, 1.0, 10.0}` (`4` configs -> `60` inner fits/task).
  2. `svm_linear`: `SVC(kernel="linear", C=c, probability=False, random_state=42)` for `C in {0.01, 0.1, 1.0, 10.0}` (`4` configs -> `60` inner fits/task).
  3. `svm_rbf`: `SVC(kernel="rbf", C=c, gamma="scale", probability=False, random_state=42)` for `C in {0.1, 1.0, 10.0}` (`3` configs -> `45` inner fits/task).
  4. `rf`: `RandomForestClassifier(n_estimators=300, max_depth=d, min_samples_leaf=m, random_state=42, n_jobs=1)` for `max_depth in {4, 8, None}` × `min_samples_leaf in {2, 5}` (`6` configs -> `90` inner fits/task).
  5. `lgbm`: `LGBMClassifier(n_estimators=200, learning_rate=lr, num_leaves=nl, subsample_for_bin=20000, min_child_samples=5, random_state=42, n_jobs=1)` for `learning_rate in {0.03, 0.08}` × `num_leaves in {7, 15}` (`4` configs -> `60` inner fits/task).
- **Inner Selection & Platt Calibration (`fit_calibrated_model`):**
  - Inner `StratifiedGroupKFold(5)` produces inner OOF raw scores (`decision_function(x)` or `logit(clip(predict_proba(x)[:, 1], 1e-6, 1-1e-6))`), averaged per speaker -> maximizes inner speaker AUROC.
  - Platt sigmoid `LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=42)` is fit on best inner OOF raw scores weighted by `speaker_balanced_weights`.
  - Final base estimator with `best_params` + imputer + scaler refit on full outer training fold.
- **Total Inner Configurations Evaluated (`train_summary.json`):** **`2,760`** (`8 Branch A tasks × 315` + `60 vowel_a_app_gate_only` + `3 × 60 Branch B WavLM`).
- **Thresholds & Calibration Evaluation:** Pooling averages predictions per `(repeat, speaker_id)` then across the 3 repeats (`spk_pooled`); `select_youden_threshold` maximizes `Sens + Spec - 1` breaking ties toward `0.50`; `select_spec_threshold` finds lowest threshold with `Spec >= 0.90`; `ECE` uses `10` uniform bins; CIs use `2,000` speaker-cluster bootstrap draws.

### 7.2 Complete Nested-CV Results Table (`train_nested_cv_results.csv`, All `45` Rows)
| Task | Branch | Model | Spk / Rec | $t_J$ | $t_{90}$ | Spk AUROC [95% CI] | Bal. Acc. [95% CI] | Sens | Spec | AUPRC | MCC | Brier | ECE | Sens@S90 | Rec AUROC | Rep SD | Configs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vowel_a` | `branch_a` | `logreg_l2` | 85 / 195 | 0.459 | 0.694 | 0.737 [0.625, 0.839] | 0.720 [0.617, 0.815] | 0.780 | 0.659 | 0.699 | 0.442 | 0.208 | 0.074 | 0.220 | 0.726 | 0.024 | 60 |
| **`vowel_a`** | **`branch_a`** | **`svm_linear`** | **85 / 195** | **0.564** | **0.666** | **0.737 [0.624, 0.841]** | **0.714 [0.618, 0.807]** | **0.610** | **0.818** | **0.698** | **0.439** | **0.207** | **0.092** | **0.244** | **0.729** | **0.029** | **60** |
| `vowel_a` | `branch_a` | `svm_rbf` | 85 / 195 | 0.505 | 0.646 | 0.696 [0.576, 0.812] | 0.743 [0.646, 0.833] | 0.780 | 0.705 | 0.595 | 0.486 | 0.217 | 0.134 | 0.146 | 0.692 | 0.040 | 45 |
| `vowel_a` | `branch_a` | `rf` | 85 / 195 | 0.378 | 0.650 | 0.725 [0.611, 0.835] | 0.702 [0.611, 0.783] | 0.927 | 0.477 | 0.635 | 0.449 | 0.213 | 0.083 | 0.146 | 0.707 | 0.008 | 90 |
| `vowel_a` | `branch_a` | `lgbm` | 85 / 195 | 0.437 | 0.617 | 0.709 [0.595, 0.822] | 0.713 [0.623, 0.796] | 0.902 | 0.523 | 0.610 | 0.456 | 0.223 | 0.125 | 0.195 | 0.687 | 0.009 | 60 |
| `vowel_e` | `branch_a` | `logreg_l2` | 85 / 148 | 0.557 | 0.634 | 0.723 [0.604, 0.829] | 0.701 [0.598, 0.795] | 0.561 | 0.841 | 0.709 | 0.420 | 0.220 | 0.094 | 0.293 | 0.722 | 0.010 | 60 |
| `vowel_e` | `branch_a` | `svm_linear` | 85 / 148 | 0.533 | 0.678 | 0.721 [0.603, 0.829] | 0.727 [0.630, 0.821] | 0.659 | 0.795 | 0.678 | 0.459 | 0.220 | 0.110 | 0.195 | 0.729 | 0.025 | 60 |
| **`vowel_e`** | **`branch_a`** | **`svm_rbf`** | **85 / 148** | **0.558** | **0.632** | **0.735 [0.615, 0.844]** | **0.727 [0.632, 0.821]** | **0.659** | **0.795** | **0.673** | **0.459** | **0.214** | **0.127** | **0.317** | **0.752** | **0.016** | **45** |
| `vowel_e` | `branch_a` | `rf` | 85 / 148 | 0.546 | 0.640 | 0.683 [0.560, 0.802] | 0.692 [0.587, 0.789] | 0.634 | 0.750 | 0.643 | 0.387 | 0.225 | 0.082 | 0.244 | 0.696 | 0.025 | 90 |
| `vowel_e` | `branch_a` | `lgbm` | 85 / 148 | 0.492 | 0.613 | 0.662 [0.539, 0.778] | 0.685 [0.582, 0.780] | 0.756 | 0.614 | 0.636 | 0.373 | 0.233 | 0.057 | 0.146 | 0.667 | 0.068 | 60 |
| `vowel_i` | `branch_a` | `logreg_l2` | 85 / 182 | 0.410 | 0.760 | 0.755 [0.645, 0.853] | 0.746 [0.652, 0.828] | 0.878 | 0.614 | 0.722 | 0.507 | 0.200 | 0.126 | 0.244 | 0.741 | 0.018 | 60 |
| `vowel_i` | `branch_a` | `svm_linear` | 85 / 182 | 0.410 | 0.750 | 0.764 [0.654, 0.862] | 0.747 [0.654, 0.828] | 0.902 | 0.591 | 0.734 | 0.516 | 0.199 | 0.153 | 0.293 | 0.742 | 0.039 | 60 |
| `vowel_i` | `branch_a` | `svm_rbf` | 85 / 182 | 0.550 | 0.717 | 0.759 [0.648, 0.853] | 0.742 [0.646, 0.835] | 0.756 | 0.727 | 0.737 | 0.483 | 0.198 | 0.063 | 0.317 | 0.741 | 0.017 | 45 |
| **`vowel_i`** | **`branch_a`** | **`rf`** | **85 / 182** | **0.459** | **0.751** | **0.789 [0.678, 0.885]** | **0.791 [0.699, 0.872]** | **0.878** | **0.705** | **0.739** | **0.589** | **0.188** | **0.104** | **0.195** | **0.762** | **0.011** | **90** |
| `vowel_i` | `branch_a` | `lgbm` | 85 / 182 | 0.508 | 0.715 | 0.775 [0.662, 0.873] | 0.751 [0.656, 0.835] | 0.707 | 0.795 | 0.693 | 0.505 | 0.191 | 0.113 | 0.415 | 0.757 | 0.026 | 60 |
| `vowel_o` | `branch_a` | `logreg_l2` | 85 / 184 | 0.559 | 0.700 | 0.768 [0.657, 0.864] | 0.750 [0.647, 0.836] | 0.659 | 0.841 | 0.755 | 0.509 | 0.196 | 0.074 | 0.293 | 0.781 | 0.016 | 60 |
| **`vowel_o`** | **`branch_a`** | **`svm_linear`** | **85 / 184** | **0.549** | **0.706** | **0.771 [0.662, 0.866]** | **0.738 [0.642, 0.833]** | **0.659** | **0.818** | **0.765** | **0.484** | **0.200** | **0.084** | **0.317** | **0.772** | **0.010** | **60** |
| `vowel_o` | `branch_a` | `svm_rbf` | 85 / 184 | 0.525 | 0.648 | 0.760 [0.649, 0.859] | 0.740 [0.635, 0.825] | 0.707 | 0.773 | 0.739 | 0.481 | 0.200 | 0.082 | 0.488 | 0.767 | 0.010 | 45 |
| `vowel_o` | `branch_a` | `rf` | 85 / 184 | 0.383 | 0.678 | 0.748 [0.634, 0.845] | 0.700 [0.608, 0.783] | 0.878 | 0.523 | 0.729 | 0.426 | 0.205 | 0.077 | 0.341 | 0.752 | 0.002 | 90 |
| `vowel_o` | `branch_a` | `lgbm` | 85 / 184 | 0.544 | 0.631 | 0.750 [0.635, 0.845] | 0.702 [0.606, 0.794] | 0.585 | 0.818 | 0.711 | 0.416 | 0.210 | 0.087 | 0.341 | 0.749 | 0.013 | 60 |
| `vowel_u` | `branch_a` | `logreg_l2` | 83 / 104 | 0.496 | 0.712 | 0.755 [0.639, 0.859] | 0.787 [0.691, 0.869] | 0.846 | 0.727 | 0.690 | 0.574 | 0.205 | 0.171 | 0.179 | 0.730 | 0.030 | 60 |
| **`vowel_u`** | **`branch_a`** | **`svm_linear`** | **83 / 104** | **0.497** | **0.669** | **0.765 [0.648, 0.867]** | **0.774 [0.679, 0.858]** | **0.821** | **0.727** | **0.704** | **0.548** | **0.204** | **0.159** | **0.333** | **0.745** | **0.027** | **60** |
| `vowel_u` | `branch_a` | `svm_rbf` | 83 / 104 | 0.417 | 0.710 | 0.754 [0.643, 0.855] | 0.744 [0.652, 0.825] | 0.897 | 0.591 | 0.720 | 0.507 | 0.200 | 0.119 | 0.205 | 0.735 | 0.019 | 45 |
| `vowel_u` | `branch_a` | `rf` | 83 / 104 | 0.482 | 0.676 | 0.755 [0.642, 0.855] | 0.754 [0.659, 0.837] | 0.872 | 0.636 | 0.702 | 0.518 | 0.201 | 0.137 | 0.256 | 0.756 | 0.021 | 90 |
| `vowel_u` | `branch_a` | `lgbm` | 83 / 104 | 0.473 | 0.647 | 0.712 [0.595, 0.812] | 0.696 [0.601, 0.781] | 0.846 | 0.545 | 0.655 | 0.407 | 0.219 | 0.085 | 0.231 | 0.714 | 0.041 | 60 |
| **`ddk`** | **`branch_a`** | **`logreg_l2`** | **79 / 79** | **0.619** | **0.612** | **0.903 [0.826, 0.956]** | **0.834 [0.757, 0.911]** | **0.744** | **0.925** | **0.915** | **0.681** | **0.129** | **0.074** | **0.744** | **0.903** | **0.004** | **60** |
| `ddk` | `branch_a` | `svm_linear` | 79 / 79 | 0.502 | 0.597 | 0.880 [0.799, 0.945] | 0.835 [0.746, 0.911] | 0.821 | 0.850 | 0.892 | 0.671 | 0.140 | 0.117 | 0.744 | 0.880 | 0.009 | 60 |
| `ddk` | `branch_a` | `svm_rbf` | 79 / 79 | 0.662 | 0.662 | 0.899 [0.826, 0.955] | 0.834 [0.758, 0.911] | 0.744 | 0.925 | 0.913 | 0.681 | 0.136 | 0.101 | 0.744 | 0.899 | 0.015 | 45 |
| `ddk` | `branch_a` | `rf` | 79 / 79 | 0.320 | 0.699 | 0.855 [0.763, 0.929] | 0.812 [0.724, 0.887] | 0.923 | 0.700 | 0.849 | 0.638 | 0.151 | 0.068 | 0.538 | 0.855 | 0.019 | 90 |
| `ddk` | `branch_a` | `lgbm` | 79 / 79 | 0.465 | 0.626 | 0.837 [0.743, 0.924] | 0.810 [0.721, 0.898] | 0.795 | 0.825 | 0.838 | 0.620 | 0.161 | 0.080 | 0.641 | 0.837 | 0.025 | 60 |
| `listen_repeat` | `branch_a` | `logreg_l2` | 85 / 1348 | 0.507 | 0.560 | 0.868 [0.783, 0.936] | 0.810 [0.717, 0.891] | 0.756 | 0.864 | 0.887 | 0.625 | 0.162 | 0.142 | 0.707 | 0.788 | 0.024 | 60 |
| `listen_repeat` | `branch_a` | `svm_linear` | 85 / 1348 | 0.514 | 0.546 | 0.874 [0.792, 0.942] | 0.821 [0.736, 0.894] | 0.756 | 0.886 | 0.892 | 0.650 | 0.157 | 0.132 | 0.732 | 0.801 | 0.016 | 60 |
| `listen_repeat` | `branch_a` | `svm_rbf` | 85 / 1348 | 0.547 | 0.586 | 0.873 [0.792, 0.938] | 0.821 [0.738, 0.894] | 0.756 | 0.886 | 0.872 | 0.650 | 0.155 | 0.108 | 0.732 | 0.811 | 0.017 | 45 |
| **`listen_repeat`** | **`branch_a`** | **`rf`** | **85 / 1348** | **0.463** | **0.593** | **0.886 [0.809, 0.948]** | **0.837 [0.756, 0.907]** | **0.878** | **0.795** | **0.889** | **0.674** | **0.154** | **0.151** | **0.707** | **0.805** | **0.016** | **90** |
| `listen_repeat` | `branch_a` | `lgbm` | 85 / 1348 | 0.540 | 0.577 | 0.844 [0.754, 0.924] | 0.810 [0.725, 0.891] | 0.756 | 0.864 | 0.833 | 0.625 | 0.169 | 0.114 | 0.707 | 0.793 | 0.030 | 60 |
| `monologue` | `branch_a` | `logreg_l2` | 58 / 58 | 0.522 | 0.674 | 0.783 [0.619, 0.915] | 0.768 [0.638, 0.885] | 0.750 | 0.786 | 0.682 | 0.498 | 0.182 | 0.205 | 0.500 | 0.783 | 0.020 | 60 |
| `monologue` | `branch_a` | `svm_linear` | 58 / 58 | 0.515 | 0.672 | 0.778 [0.616, 0.914] | 0.768 [0.638, 0.885] | 0.750 | 0.786 | 0.685 | 0.498 | 0.178 | 0.198 | 0.500 | 0.778 | 0.016 | 60 |
| **`monologue`** | **`branch_a`** | **`svm_rbf`** | **58 / 58** | **0.693** | **0.687** | **0.821 [0.682, 0.935]** | **0.777 [0.647, 0.894]** | **0.625** | **0.929** | **0.678** | **0.593** | **0.177** | **0.186** | **0.625** | **0.821** | **0.011** | **45** |
| `monologue` | `branch_a` | `rf` | 58 / 58 | 0.545 | 0.648 | 0.818 [0.685, 0.926] | 0.780 [0.653, 0.893] | 0.750 | 0.810 | 0.700 | 0.526 | 0.182 | 0.198 | 0.500 | 0.818 | 0.018 | 90 |
| `monologue` | `branch_a` | `lgbm` | 58 / 58 | 0.459 | 0.642 | 0.711 [0.552, 0.841] | 0.716 [0.582, 0.830] | 0.813 | 0.619 | 0.556 | 0.386 | 0.215 | 0.217 | 0.313 | 0.711 | 0.069 | 60 |
| `vowel_a_app_gate_only` | `branch_a` | `svm_linear` | 56 / 106 | 0.510 | 0.623 | 0.695 [0.552, 0.835] | 0.708 [0.583, 0.823] | 0.667 | 0.750 | 0.593 | 0.417 | 0.236 | 0.199 | 0.083 | 0.656 | 0.074 | 60 |
| **`late_fusion_6tasks`** | **`branch_a_fusion`** | **`mean_best_per_task`** | **85 / 85** | **0.478** | **0.536** | **0.885 [0.807, 0.950]** | **0.812 [0.720, 0.894]** | **0.829** | **0.795** | **0.869** | **0.624** | **0.164** | **0.143** | **0.707** | **0.885** | **0.011** | **0** |
| `vowel_a` | `branch_b_wavlm` | `logreg_l2` | 85 / 195 | 0.487 | 0.597 | 0.702 [0.585, 0.804] | 0.695 [0.600, 0.787] | 0.732 | 0.659 | 0.673 | 0.391 | 0.226 | 0.091 | 0.244 | 0.682 | 0.036 | 60 |
| `ddk` | `branch_b_wavlm` | `logreg_l2` | 79 / 79 | 0.610 | 0.679 | 0.833 [0.730, 0.919] | 0.771 [0.670, 0.860] | 0.667 | 0.875 | 0.865 | 0.555 | 0.164 | 0.084 | 0.615 | 0.833 | 0.009 | 60 |
| **`listen_repeat`** | **`branch_b_wavlm`** | **`logreg_l2`** | **85 / 1348** | **0.572** | **0.528** | **0.960 [0.916, 0.991]** | **0.904 [0.843, 0.964]** | **0.854** | **0.955** | **0.957** | **0.815** | **0.087** | **0.119** | **0.854** | **0.917** | **0.006** | **60** |

> Primary `/a/` winner note: `svm_linear` and `logreg_l2` tied to 3 decimals (`0.736696`), and `svm_linear` was selected via `argmax` loop order tie (`>`), confirmed `best_auc` (`0.7367`, `confusion: TN=36, FP=8, FN=16, TP=25` at speaker level; `TN=71, FP=17, FN=53, TP=54` at recording level).

### 7.3 Subgroup & Residualized Confound Checks (`/a/` Primary Model, `train_subgroups.csv`)
| Subgroup | Speakers (`HC / PD`) | AUROC [95% CI] | Bal. Acc. [95% CI] | Sens. | Spec. |
|---|---:|---:|---:|---:|---:|
| Sex `F` | `36` (`20 / 16`) | `0.722` `[0.544, 0.881]` | `0.738` `[0.581, 0.875]` | `0.625` | `0.850` |
| Sex `M` | `48` (`23 / 25`) | `0.725` `[0.567, 0.863]` | `0.691` `[0.561, 0.813]` | `0.600` | `0.783` |
| Age `< 68` | `40` (`26 / 14`) | `0.712` `[0.547, 0.860]` | `0.690` `[0.544, 0.835]` | `0.571` | `0.808` |
| Age `>= 68` | `43` (`16 / 27`) | `0.704` `[0.535, 0.859]` | `0.721` `[0.584, 0.851]` | `0.630` | `0.813` |
| Age-matched `55–80` | `66` (`33 / 33`) | `0.681` `[0.537, 0.811]` | `0.682` `[0.561, 0.788]` | `0.606` | `0.758` |

- **Probability vs Age Spearman:** All dev `r = +0.376` ($p = 4.55\times 10^{-4}$), within HC `r = +0.300` ($p = 0.0537$), within PD `r = +0.358` ($p = 0.0215$).
- **Inside-Fold OLS Age+Sex Residualized `/a/` `logreg_l2` CV:** Speaker **AUROC = `0.708` `[0.591, 0.817]`**, **Bal. Acc. = `0.709` `[0.613, 0.802]`** — retaining `~96%` of raw `0.737` AUROC without demographic leakage.

### 7.4 Explainability (`train_explainability_vowel_a.csv`, Across `15` Outer Folds)
- **Top 5 LightGBM `TreeSHAP` Mean |SHAP| ± SD:** `dmfcc_1_std` (`0.904 ± 0.445`), `mfcc_12_mean` (`0.689 ± 0.390`), `mfcc_10_std` (`0.435 ± 0.385`), `mfcc_13_mean` (`0.384 ± 0.347`), `mfcc_8_std` (`0.364 ± 0.281`), followed by `mfcc_1_mean` (`0.352`), `f0_mean_hz` (`0.306`).
- **Top 5 Standardized `logreg_l2` Coefficients (Mean ± SD):** `mfcc_12_mean` (`-0.140 ± 0.180`), `mfcc_8_std` (`+0.132 ± 0.157`), `dmfcc_1_std` (`+0.123 ± 0.137`), `mfcc_9_std` (`+0.116 ± 0.187`), `f0_mean_hz` (`+0.107 ± 0.092`), aligning directly with Phase 2 top discriminators (`mfcc_8_std`, `dmfcc_1_std`, `mfcc_9_std`, `f0_mean_hz`).

---

## 8. Phase 5 — Signal Degradation & Cross-Corpus Transfer (`neurovoz/robustness.py`)

### 8.1 Signal Degradation Suite (Clean `repeat_0` `svm_linear` Fold Models, Held-Out Dev `/a/`)
- **Parameters:** `clean` reference threshold frozen (`t_clean` via Youden's $J$ on `clean` OOF); noise std = `rms / 10**(snr_db/20)` with `seed = 42 + rec_idx`; `codec_opus_24k` via PyAV `libopus` Ogg at `48 kHz` / `24 kbps`; `codec_mp3_64k` via `libmp3lame` MP3 at `44.1 kHz` / `64 kbps`; gain `-12 dB` (`*10**(-12/20)`), `+6 dB` (`clip(..., -1, 1)`); `short_silences` prepending/inserting/appending `0.15 s` silence gaps; all written to in-memory `PCM_16` WAVs and re-decoded via `phase9.acoustics.decode`.

| Condition | Extracted (`/195`) | Coverage % | Strict `accepts_ah` % | Spk Scored | AUROC [95% CI] | Bal. Acc. [95% CI] | Sens | Spec | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 195 | 100.0% | 54.4% | 85 | `0.800` `[0.699, 0.894]` | `0.745` `[0.651, 0.829]` | 0.854 | 0.636 | 0.190 |
| `resample_16k` | 195 | 100.0% | 54.4% | 85 | `0.799` `[0.696, 0.892]` | `0.745` `[0.651, 0.829]` | 0.854 | 0.636 | 0.191 |
| `noise_snr_20db` | 195 | 100.0% | 40.5% | 85 | `0.739` `[0.627, 0.844]` | `0.614` `[0.529, 0.698]` | 0.341 | 0.886 | 0.240 |
| `noise_snr_10db` | 195 | 100.0% | 26.7% | 85 | `0.665` `[0.534, 0.779]` | `0.576` `[0.502, 0.649]` | 0.220 | 0.932 | 0.272 |
| `noise_snr_5db` | 193 | 99.0% | 12.3% | 85 | `0.645` `[0.522, 0.764]` | `0.589` `[0.506, 0.663]` | 0.268 | 0.909 | 0.271 |
| `codec_opus_24k` | 193 | 99.0% | 51.3% | 85 | `0.771` `[0.666, 0.866]` | `0.613` `[0.543, 0.682]` | 0.976 | 0.250 | 0.211 |
| `codec_mp3_64k` | 195 | 100.0% | 51.8% | 85 | `0.761` `[0.655, 0.860]` | `0.690` `[0.598, 0.772]` | 0.902 | 0.477 | 0.203 |
| `gain_-12db` | 146 | 74.9% | 45.6% | 71 | `0.811` `[0.705, 0.901]` | `0.714` `[0.611, 0.812]` | 0.813 | 0.615 | 0.185 |
| `gain_+6db` | 195 | 100.0% | 54.4% | 85 | `0.801` `[0.699, 0.896]` | `0.745` `[0.651, 0.829]` | 0.854 | 0.636 | 0.190 |
| `short_silences` | 194 | 99.5% | 53.8% | 85 | `0.771` `[0.667, 0.866]` | `0.674` `[0.570, 0.769]` | 0.780 | 0.568 | 0.197 |

*(Note: `repeat_0` 5-fold clean AUROC is `0.800`, slightly higher than `0.737` averaged across all 3 repeats `repeat_0..2`; quiet takes drop `gain_-12db` coverage to `74.9%` due to the `-50 dBFS` gate.)*

### 8.2 Cross-Corpus Transfer (`16 kHz` Harmonized `/a/`, `enforce_ah_gate=False`)
- **Italian Corpus Extracted:** `22 Elderly HC` (`44` `VA` takes) + `24 PD` speakers (`54` `VA` takes) = **`46` speakers (`98` recordings)**; `15 Young Healthy Control` contained `B1/B2/PR1` only and `0` `VA` takes.

| Direction | Non-Deployable Per-Corpus Z | Speakers (`Tr -> Te`) | Threshold | AUROC [95% CI] | Bal. Acc. [95% CI] | Sens | Spec | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `NeuroVoz -> Italian` | No (`svm_linear`) | `85 -> 46` | `0.492` | `0.138` `[0.030, 0.269]` | `0.294` `[0.188, 0.400]` | `0.542` | `0.045` | `0.436` |
| `Italian -> NeuroVoz` | No (`svm_linear`) | `46 -> 85` | `0.519` | `0.482` `[0.359, 0.613]` | `0.411` `[0.336, 0.494]` | `0.732` | `0.091` | `0.334` |
| `NeuroVoz -> Italian` | Yes (`logreg C=0.1`) | `85 -> 46` | `0.500` | `0.127` `[0.023, 0.252]` | `0.176` `[0.068, 0.288]` | `0.125` | `0.227` | `0.468` |
| `Italian -> NeuroVoz` | Yes (`logreg C=0.1`) | `46 -> 85` | `0.500` | `0.413` `[0.294, 0.543]` | `0.427` `[0.322, 0.530]` | `0.512` | `0.341` | `0.319` |

- **Channel-Shift Reference (`16 kHz`, `robustness_channel_shift.csv`, mean ± SD across speakers):**
  - `NeuroVoz_HC` (`n=44`): `jitter = 0.461 ± 0.180%`, `shimmer = 4.205 ± 2.244%`, `hnr = 20.93 ± 3.30 dB`, `cpps = 17.64 ± 3.05 dB`, `f0 = 143.8 ± 37.5 Hz`, `centroid = 844.0 ± 125.7 Hz`, `mfcc_1_mean = 20.04 ± 2.29`.
  - `Italian_Elderly_HC` (`n=22`): `jitter = 0.437 ± 0.182%`, `shimmer = 6.740 ± 3.420%`, `hnr = 18.00 ± 4.63 dB`, `cpps = 16.94 ± 2.65 dB`, `f0 = 144.7 ± 34.0 Hz`, `centroid = 1080.3 ± 232.4 Hz`, `mfcc_1_mean = 17.47 ± 3.51`.
  - `Hotdesk_public` (`n=1` usable `P01_VWL.wav`, `segment_s=3.0`; `P03_VWL.wav` failed `Clipping ratio 40.650% exceeds 0.5%`, `P04_VWL.wav` failed `Clipping ratio 2.379% exceeds 0.5%`): `jitter = 0.679%`, `shimmer = 6.222%`, `hnr = 15.34 dB`, `cpps = 17.05 dB`, `f0 = 95.6 Hz`, `centroid = 984.1 Hz`, `mfcc_1_mean = 18.03`. Zero human browser-recorded HC WAVs exist in the checkout (`browser_hc_available = False`).

---

## 9. Phase 6 & 7 — Frozen Model Bundle & One-Shot Locked Test (`neurovoz/final_test.py`)

### 9.1 Frozen Primary Bundle (`MaxAccuVocal`, `models/neurovoz/MaxAccuVocal.json` & `MaxAccuVocal.joblib` -> `neurovoz_screening_v1.joblib`)
- **Frozen Bundle SHA-256:** `12f0919ed97704aa43e70f16c948c3a7bccc1132ce56bb8ec7a1b1eca9c2e6c9`
- **Cloud Runtime JSON Artifact (`models/neurovoz/MaxAccuVocal.json`):** `format = "neurovoz-linear-json-v1"`, preserving `source_joblib_sha256` (`12f0919e...`), the exact 81 median imputation values (`impute_median`), `StandardScaler` `mean`/`scale`, calibrated linear weights `coefficients` and `intercept`, `probability_threshold`, and logit `threshold` so default inference needs only `json`, `numpy`, and `scipy.special.expit`. Across all `45` locked-test `/a/` WAVs in `final_test_vowel_a_predictions.csv`, JSON default `predict_screening()` matches `.joblib` and saved probabilities within `2.78e-16` max absolute difference (`0` label mismatches).
- **Access Log (`results/neurovoz/final_test_access.log`):**
  - `timestamp_utc`: `2026-12-01T17:44:53.101968+00:00`
  - `git_hash`: `1df6c811de7c67c5c57a6d014c05005737e470f4`
  - `split_manifest_sha256`: `eade7a2efd62f488e639627439c50beca74f1473fb6bc91ecc8deca37f94a22a`
- **Fitted Bundle Internals (`85` dev speakers, `195` `/a/` dev takes, `81` `VOWEL_BRANCH_A_FEATURES`, `inner_seed=542`):**
  - `model_name = "svm_linear"` (`model_brand = "MaxAccuVocal"`), selected `best_params = {'C': 0.01}` (`SVC(kernel='linear', C=0.01, probability=False, random_state=42)`).
  - `imputer = SimpleImputer(strategy='median')`, `scaler = StandardScaler()`.
  - `platt = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000, random_state=42)` with fitted `coef = [[1.185957496099201]]`, `intercept = [0.062035259841145496]`.
  - Pre-set operating thresholds: `probability_threshold = 0.5638105134359814` (Youden $J$; logit `threshold = 0.2566...`), `threshold_spec90 = 0.6660919404764668`.
  - Inference APIs: `neurovoz.inference.predict_screening(audio_path, bundle_path=None)` and UI-compatible `classify_sample(sample)` default to `models/neurovoz/MaxAccuVocal.json` (and continue supporting explicit `.joblib` paths lazily); in calibrated logit space (`score = a*(z@w + b) + c`), exact `sum(points) + intercept == score` matches `predict_screening()` probability (`expit(score)`) and label (`score >= logit(0.5638105...) = 0.2566...`), surfacing all `81` `FEATURE_DISPLAY` rows in `phase9/ui/workspace.html` (`maxaccuvocal`). On `Retake`/`PraatError`/`ValueError`/`OSError`, `predict_screening` returns `quality_ok=False, probability=None, label=None` and `classify_sample` returns `status="insufficient"`.

### 9.2 One-Shot Locked Test Results (`n = 22` Speakers: `11 HC`, `11 PD`, `final_test_metrics.csv`)
| Task | Model | Pre-Set $t$ | CV AUROC | Test Spk | Test AUROC [95% CI] | Test Bal. Acc. [95% CI] | Test Sens | Test Spec | AUPRC | MCC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`vowel_a_primary`** | **`svm_linear`** | **0.564** | **0.737** | **22** | **`0.686` `[0.471, 0.893]`** | **`0.636` `[0.455, 0.818]`** | **0.545** | **0.727** | **0.722** | **0.277** | **0.219** | **0.145** |
| `vowel_e` | `svm_rbf` | 0.558 | 0.735 | 21 | `0.655` `[0.400, 0.882]` | `0.573` `[0.377, 0.768]` | 0.600 | 0.545 | 0.709 | 0.145 | 0.232 | 0.105 |
| `vowel_i` | `rf` | 0.459 | 0.789 | 22 | `0.802` `[0.579, 0.967]` | `0.636` `[0.455, 0.818]` | 0.818 | 0.455 | 0.839 | 0.293 | 0.191 | 0.219 |
| `vowel_o` | `svm_linear` | 0.549 | 0.771 | 22 | `0.736` `[0.496, 0.934]` | `0.682` `[0.500, 0.864]` | 0.545 | 0.818 | 0.787 | 0.378 | 0.203 | 0.188 |
| `vowel_u` | `svm_linear` | 0.497 | 0.765 | 19 | `0.750` `[0.500, 0.943]` | `0.642` `[0.472, 0.813]` | 0.375 | 0.909 | 0.622 | 0.344 | 0.208 | 0.247 |
| **`ddk`** | **`logreg_l2`** | **0.619** | **0.903** | **20** | **`0.930` `[0.800, 1.000]`** | **`0.800` `[0.600, 0.950]`** | **0.700** | **0.900** | **0.935** | **0.612** | **0.115** | **0.219** |
| **`listen_repeat`** | **`rf`** | **0.463** | **0.886** | **22** | **`0.942` `[0.826, 1.000]`** | **`0.864` `[0.682, 1.000]`** | **0.818** | **0.909** | **0.956** | **0.730** | **0.139** | **0.244** |
| `monologue` | `svm_rbf` | 0.693 | 0.821 | 16 | `0.905` `[0.683, 1.000]` | `0.817` `[0.619, 1.000]` | 0.857 | 0.778 | 0.892 | 0.630 | 0.141 | 0.237 |
| **`late_fusion_6tasks`** | **`mean_best_per_task`** | **0.478** | **0.885** | **22** | **`0.926` `[0.752, 1.000]`** | **`0.909` `[0.773, 1.000]`** | **0.909** | **0.909** | **0.959** | **0.818** | **0.162** | **0.316** |

- **Primary `/a/` Confusion & Recording-Level Secondary:**
  - Speaker level (`n=22`): `TN = 8, FP = 3, FN = 5, TP = 6` (`predict_screening` passed `16/45` recordings under strict `accepts_ah`, scored `45/47` recordings across all `22` speakers).
  - Recording level (`n=45`): `AUROC = 0.663 [0.460, 0.863]`, `Bal. Acc. = 0.586 [0.431, 0.759]`, `Sens = 0.458`, `Spec = 0.714`, `TN = 15, FP = 6, FN = 13, TP = 11`, `Brier = 0.229`, `ECE = 0.110`.
- **6-Task Fusion Confusion:** `TN = 10, FP = 1, FN = 1, TP = 10`.
- **Real-World Screening PPV (`Sens = 0.5455`, `Spec = 0.7273` on `/a/`):** `1.98%` at `1%` prevalence; `3.92%` at `2%` prevalence; `9.52%` at `5%` prevalence.

---

## 10. Exhaustive Software Verification, Parity, & Unit Test Suite

> **Zero Mock-Data Ambiguity:** The tests below verify **software contracts, real-cache reproducibility, app-vs-training feature equivalence, and regression isolation**. Synthetic signals (e.g., `150–161 Hz` sine/harmonic arrays) and random Gaussian arrays used in isolated unit tests are explicitly labelled as **synthetic software test fixtures**, never empirical PD/HC cohort evidence.

### 10.1 Static Analysis & Reproducibility Commands (`Makefile`)
- **One-command full reproduction:** `make neurovoz` runs `neurovoz.audit -> splits -> features -> wavlm -> explore -> baselines -> train -> robustness -> final_test (allow_rerun=True) -> report -> unittest`.
- **Fast code/test verification:** `make test-neurovoz` runs:
  - `.venv-neurovoz/bin/ruff check neurovoz/ tests/test_neurovoz.py`
  - `.venv-neurovoz/bin/mypy --ignore-missing-imports neurovoz/ tests/test_neurovoz.py`
  - `.venv-neurovoz/bin/python -m unittest -v tests.test_neurovoz phase9.test_acoustics`

### 10.2 `tests/test_neurovoz.py` (8 Unit Tests Across 4 Classes)
| Class | Test Method | Data Type | Exact Assertions Verified |
|---|---|---|---|
| `AuditUnitTests` | `test_task_mapping_and_repetition` | Deterministic unit | Verifies `TASK_FAMILY_MAP` (`A1->vowel_a`, `PATAKA->ddk`, `PAN_VINO->listen_repeat`, `FREE->monologue`) and `_repetition_for_task` (`A3->3`, `PATAKA->1`). |
| `AuditUnitTests` | `test_frame_quality_metrics_on_sine_and_silence` | **Synthetic** 44.1 kHz `150 Hz` sine & zero-padded tone | Verifies `_frame_quality_metrics`: tone `silence_ratio < 0.05`, `rms_dbfs > -20.0`; 1 s silence + 1 s tone `silence_ratio > 0.45`, `estimated_snr_db > 30.0`. |
| `SplitTests` | `test_splits_leakage_balance_and_reproducibility` | **Real cached NeuroVoz** (`manifest.parquet`, `split_manifest.json`) | Verifies `create_splits(manifest, seed=42)` equals saved `split_manifest.json` verbatim; `len(dev)+len(test) == 108`; `dev_ids ∩ test_ids == ∅`; zero speaker overlap in verified recordings; every fold covers all `86` dev speakers once per repeat, all recordings of each speaker stay together, and `abs(n_pd - n_hc) <= 2` per fold. |
| `ExtractorEquivalenceTests` | `test_training_and_app_extract_identical_features` | **Synthetic** `155 Hz` harmonic vowel + Gaussian noise (`seed=42`) | Compares `phase9.acoustics.analyze(decode(blob))` vs `neurovoz.features.extract_from_wav_bytes(blob, task_family="vowel_a", enforce_ah_gate=True)`: `app_gate_passed == True`, exact equality of `start_sample` & `end_sample`, and exact float equality across all `13` `APP_COLUMN_MAP` Praat measurements. |
| `DeterminismAndExportTests` | `test_deterministic_fit_and_predict_screening_contract` | **Synthetic** `20`-spk × `2`-take Gaussian table + **Synthetic** `155 Hz` & zero WAVs | Verifies `fit_calibrated_model` determinism (`atol=1e-12`, `rtol=0`), `fit_and_save_bundle` (writing both `.joblib` and portable `.json`) + `predict_screening()` determinism & JSON parity on clean WAV (`quality_ok=True`, `model_name == "MaxAccuVocal"`, `"not a medical device"` disclaimer), and abstention on silent WAV (`quality_ok=False`, `probability=None`, `label=None`). |
| `DeterminismAndExportTests` | `test_exported_bundle_reproduces_locked_test_predictions` | **Real locked test** (`45` NeuroVoz `/a/` WAVs, `.json`, `.joblib`, `.log`) | Verifies `MaxAccuVocal.joblib` & `MaxAccuVocal.json` (`source_joblib_sha256`) match `neurovoz_screening_v1.joblib` SHA-256 & `.sha256` file, matches `final_test_access.log`, `run_final_test(allow_rerun=False)` raises `FileExistsError`, and both default JSON and `.joblib` `predict_screening()` on all `45` real locked-test `/a/` WAVs match `final_test_vowel_a_predictions.csv` within `1e-10` and exact `pred_label`. |
| `DeterminismAndExportTests` | `test_maxaccuvocal_ui_schema_and_parity` | **Synthetic** `155 Hz` & silent WAVs | Verifies `FEATURE_DISPLAY` covers all `81` `VOWEL_BRANCH_A_FEATURES` with non-empty units/names, default JSON `classify_sample()` matches `predict_screening()` and `.joblib` (`1e-10`), `intercept + sum(points) == score` (`1e-10`), and silent WAV returns `status == "insufficient"`. |
| `DeterminismAndExportTests` | `test_cloud_runtime_without_joblib_sklearn_pandas_lightgbm` | **Isolated subprocess** blocking `joblib`, `sklearn`, `pandas`, `lightgbm` via `sys.meta_path` | Verifies `neurovoz.inference.classify_sample`, `predict_screening`, `neurovoz.motor_updrs.predict_updrs_and_symptoms`, `phase9.motor_demo.predict`, and `phase9.study.screening_tables` import and score cleanly on Streamlit Cloud's dependency surface without `ModuleNotFoundError`. |
| `DeterminismAndExportTests` | `test_updrs_and_explainable_symptoms_contract` | **Synthetic** `155 Hz` harmonic vowel + Gaussian noise (`seed=42`) | Verifies `MaxAccuVocal_UPDRS.json` (`neurovoz-updrs-symptoms-json-v1`, 81 features, 6 symptoms) and `predict_updrs_and_symptoms()` range (`[0, 132]`), 90% conformal bounds, 8 UPDRS point drivers, 6 clinical symptom risk items with 3 acoustic drivers each, and non-voice rigidity limitation note. |

### 10.3 UPDRS Severity & Explainable Clinical Symptom Extension (`neurovoz/motor_updrs.py`)
- **Artifact:** [MaxAccuVocal_UPDRS.json](../../models/neurovoz/MaxAccuVocal_UPDRS.json) (`neurovoz-updrs-v1.0.0`), trained strictly on the `86` NeuroVoz development speakers over the `81` Branch A `/a/` features and evaluated once on held-out test speakers ([updrs_symptom_eval.csv](../../results/neurovoz/tables/updrs_symptom_eval.csv)):
  - **`motor_updrs_score` (Ridge `alpha = 100.0`, `44 HC=0` + `37 PD updrs_scale`, OOF 90% half-width `13.10` pts):** Dev CV MAE `7.60`, Spearman `r = 0.468` (PD-only `r = 0.324`); Held-out test (`n = 20`) MAE `8.09`, Spearman `r = 0.292` (PD-only `n = 9`: `r = -0.033`, empirical 90% coverage `95.0%`).
  - **Symptom Heads (Dev CV AUROC -> Held-out Test AUROC):** `hypophonic_voice` (`0.793 -> 0.667`, `n=20`), `dysphonia_grbas_g` (`0.755 -> 0.786`, `n=21`), `breathiness_grbas_b` (`0.762 -> 0.778`, `n=21`), `vocal_tremor` (`0.865 -> 1.000`, `1/20` test positive), `sialorrhoea` (`0.669 -> 0.656`, `n=20`), `dysphagia` (`0.635 -> 0.333`, `2/20` test positives — does not generalize reliably from `/a/` alone).
  - **UI Integration:** Rendered inline under sustained-`/a/` screening in Voice Lab ([figshare_panel.html](../../phase9/ui/figshare_panel.html)) and in the full Results & History tabs ([motor.js](../../phase9/ui/motor.js)).

### 10.4 Protected App & Sibling Regression Suites (`10` Tests)
- `phase9/test_acoustics.py` (`5` tests, **synthetic WAV fixtures + frozen study metadata**): `test_limited_wav_input` (invalid headers/31 s/3-ch/4 kHz rejection), `test_retake_reasons` (silence/clipping/short/unvoiced rejection messages), `test_segment_and_scale` (`160 Hz` padded synthetic vowel bounds & NHR/HNR inequality), `test_only_a_reaches_measurement` (rejects synthetic `/e, i, o, u/`, pure tone, diphthongs, discontinuous vowels; accepts `131 Hz` & `161 Hz`), `test_historical_cohorts` (`study_rows()` frozen checks).
- `tests/test_motor_demo.py` (`2` tests, **synthetic WAV contract fixtures**): `test_gate_failure_has_no_score`, `test_only_past_points_can_supply_change` (updated for `neurovoz-updrs-v1.0.0`, 6 symptom items, and `lower <= motor_updrs < upper`).
- `screening/test_workflow.py` (`3` tests, **temporary artificial 32-speaker synthetic WAV fixture**): `test_grouped_stages`, `test_metrics_aggregation_and_uncertainty`, `test_incomplete_inputs_abstain`.

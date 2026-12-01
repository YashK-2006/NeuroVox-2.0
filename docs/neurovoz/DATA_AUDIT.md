# NeuroVoz Corpus Data Audit

> **Scope note:** NeuroVoz is a cross-sectional Castilian Spanish Parkinson's disease (PD) vs healthy control (HC) speech corpus. This audit documents dataset composition, integrity checks, and confounding factors for a research screening prototype, not a medical device.

## 1. Corpus Version, Provenance, and Sibling Datasets

- **Local path:** `datsets/NeuroVoz/` (git-ignored; raw audio is never committed).
- **Published reference:** Mendes-Laureano et al., *Scientific Data* 11, 1367 (2024); Zenodo concept/record DOI `10.5281/zenodo.10777657` / v3 `10.5281/zenodo.13647600` (CC BY-NC-ND 4.0).
- **Paper vs local disk comparison:**
  - The 2024 paper reports **108 speakers (55 HC, 53 PD)**.
  - Local `metadata_hc.csv` and `metadata_pd.csv` contain exactly **108 unique speakers (55 HC, 53 PD)** across 2,903 metadata rows.
  - Local `audios/` contains **2,976 `.wav` files** across **112 4-digit speaker IDs** (matching later release discussions of 112 IDs, though not 58 HC / 54 PD cleanly):
    - **108 verified metadata speakers** contribute **2,905 WAV recordings** (`1,445` HC, `1,460` PD; includes `HC_I2_0063.wav` and `PD_E2_0078.wav` missing from metadata `Audio` paths, and note `metadata_*.csv` lists `ESPONTANEA` while `audios/` names those 74 files `FREE`).
    - **4 speaker IDs (`0059`, `0068`, `0069`, `0084`, 71 WAVs total)** have **zero rows** in `metadata_hc.csv`, `metadata_pd.csv`, and `audio_features.csv`. Critically, IDs `0068` and `0069` each contain **conflicting filename class prefixes** (`HC_*` for 24–25 tasks plus `PD_PATAKA_0068.wav` / `PD_PATAKA_0069.wav`). To prevent label corruption and speaker leakage, all 4 unverified IDs are quarantined in the audit manifest and excluded from modeling.
- **Sibling corpora present in `datsets/`:**
  - `italian/` (`1,656` WAVs, including sustained vowel `VA1`/`VA2` tasks from Young HC, Elderly HC, and PD — usable for Phase 5 cross-corpus validation).
  - `pc-gita/` (present in repo, 0 raw WAVs unpacked here; contains extracted scripts/metadata snapshot).
  - `figshare-and-bigvsan/` (`81` WAVs), `ah-phonation-classification/` (`3` Hotdesk WAVs, plus VocalSet/Saarbruecken metadata/links), `uci-parkinsons-174/`, `uci-telemonitoring/`, `watch-pd/` (metadata only), `mpower-synthetic-fixture/`.

## 2. Manifest Summary & Format Audit

- **Manifest location:** `data/neurovoz_cache/manifest.parquet` (git-ignored cache).
- **Corrupt / unreadable WAVs:** `0` out of `2976`.
- **Exact file SHA-256 duplicates:** `0` rows.
- **Exact decoded PCM SHA-256 duplicates:** `0` rows.
- **Audio format uniformity:** sample rates `[44100]` Hz, channels `[1]`, bit depths `[16]`-bit PCM (`PCM_16`).
- **Clipping (`>= 0.5%` frames with `|x| >= 0.99`):** `16` recordings across the verified cohort.
- **GRBAS perceptual ratings matched:** `2811` / `2905` verified recordings (across 33 per-task CSVs in `grbas/`).
- **Transcriptions matched:** `1769` / `2905` verified recordings.

![Corpus overview](../../results/neurovoz/figures/fig01_corpus_overview.png)

## 3. Metadata Columns Available

Every column from `metadata_hc.csv` and `metadata_pd.csv` is catalogued in `results/neurovoz/tables/audit_metadata_columns.csv`. Key fields:
- **Demographics & session:** `ID`, `Group`, `Date `, `Sex` (`0.0`=Female, `1.0`=Male, verified against fundamental frequency: Sex `0.0` sample mean F0 ~178 Hz vs `1.0` ~118 Hz), `Age` (2 HC speakers missing Age; 1 HC speaker missing Sex), `Occupation`, `Doctor`.
- **Clinical / perceptual notes:** `Diagnosis` (note PD cohort includes idiopathic PD plus parkinsonian syndromes such as `sindrome-parkinsoniano`, `sindrome-parkinsoniano-vascular`, and two HC rows marked `unknown`), tremor/bulbar flags (`Vocal tremor`, `Cephalic tremor`, `Mandibular tremor`, `Sialorrhoea`, `Dysphagia`, `Hypophonic voice`), `Time Disease (years)`, `Medication `, `Medication status` (50 PD `ON`, 1 `ON `, 2 `OFF`; anomaly: HC speaker `0045` is flagged `Medication status='ON'`), `UPDRS scale` (47/53 PD speakers non-null), `H-Y Stadium` (52/53 PD speakers non-null), `Date Evaluation Scales `, `Fiber/VocalFolds` / `Vocal folds analysis`, `Observations`, `Audio`.
- **Strict policy:** Per study rules, `UPDRS scale` and `H-Y Stadium` are **audited only** and **excluded** from all screening features, targets, and claims.

## 4. Task Coverage (Verified 108-Speaker Cohort, n = 2905 WAVs)

| Task Family | Tasks | HC WAVs | PD WAVs | Total |
|---|---|---:|---:|---:|
| `ddk` | PATAKA | 50 | 49 | 99 |
| `listen_repeat` | ABLANDADA, ACAMPADA, BARBAS, BURRO... | 867 | 828 | 1695 |
| `monologue` | FREE | 51 | 23 | 74 |
| `vowel_a` | A1, A2, A3 | 110 | 133 | 243 |
| `vowel_e` | E1, E2, E3 | 80 | 120 | 200 |
| `vowel_i` | I1, I2, I3 | 100 | 130 | 230 |
| `vowel_o` | O1, O2, O3 | 109 | 124 | 233 |
| `vowel_u` | U1, U2, U3 | 78 | 53 | 131 |

## 5. Confounds & Potential Artifacts Flagged

1. **Age imbalance (major confound):** PD speakers are substantially older than HC speakers (**PD mean 71.1 ± 10.7 yrs** vs **HC 64.0 ± 10.4 yrs**, Mann-Whitney $p = 0.0004597$). Two HC speakers (`0121`, missing Sex & Age; one other missing Age) lack age entries.
2. **Sex imbalance (moderate confound):** HC is `{'M': 28, 'F': 26, 'Unknown': 1}` vs PD `{'M': 33, 'F': 20}` (Fisher exact OR = `1.53`, $p = 0.3306$). Because pitch, formants, and spectral measures strongly depend on sex and age, Phase 2–4 explicitly evaluate an Age+Sex baseline and age/sex-adjusted features.
3. **Recording date separation (session/temporal confound):** HC dates span `2016-05-01` to `2018-06-01`, whereas PD dates span `2016-01-01` to `2017-11-01` (speaker-level date Mann-Whitney $p = 1.906e-11$). Nearly 70% of PD speakers were recorded in early 2016 before HC recruitment scaled up, and a late HC wave occurred in 2018 after PD recruitment ended. If acquisition hardware, room gain, or protocol shifted over time, temporal drift could confound class predictions.
4. **Task & repetition imbalance:** Repetition 3 vowels (`A3`: 3 HC vs 29 PD; `E3`: 2 vs 24; `I3`: 1 vs 26; `O3`: 2 vs 28) were collected primarily for PD, whereas `U2` (23 HC vs 5 PD) and `FREE` (51 HC vs 23 PD) are heavily HC-skewed. Recording-level models or repetition counts must never leak task availability; speaker-level probability aggregation and per-task evaluation prevent this shortcut.
5. **Recording quality / acoustic environment differences:** Speaker-mean estimated SNR ($p = 0.0002812$), duration ($p = 4.072e-09$), and silence ratio ($p = 4.824e-07$) are tested formally in the Phase 2 artifact detector.
6. **ON-medication status:** Almost all PD participants (51/53) were recorded in the **ON** medication state, which can attenuate motor speech symptoms and reduces generalizability to untreated/de-novo screening.

![Demographic and date confounds](../../results/neurovoz/figures/fig02_confounds_age_date.png)

![Signal quality distributions](../../results/neurovoz/figures/fig03_signal_quality.png)

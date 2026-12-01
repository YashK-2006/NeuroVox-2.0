# NeuroVoz Study Assumptions and Scope Decisions

> **Scope statement:** NeuroVoz is cross-sectional (PD vs healthy control). All findings reflect statistical associations in this Castilian Spanish cohort rather than causal mechanisms or clinical progression. Outputs belong to a **research screening prototype, not a medical device.**

## 1. Cohort Verification & Quarantine of Unverified IDs
- `metadata_hc.csv` (55 speakers) and `metadata_pd.csv` (53 speakers) define the verified 108-speaker cohort matching Mendes-Laureano et al. (*Scientific Data* 11, 1367, 2024).
- Four additional 4-digit IDs found in `audios/` (`0059`, `0068`, `0069`, `0084`, totaling 71 WAVs) have zero rows in `metadata_hc.csv`, `metadata_pd.csv`, and `audio_features.csv`. Two of them (`0068`, `0069`) carry **conflicting class labels** in their filenames (`HC_*` on 24–25 recordings and `PD_PATAKA_*` on 1 recording each).
- **Assumption:** All four unverified speaker IDs are retained in the Phase 0 audit manifest (`verified_cohort=False`) and strictly excluded from splitting, exploratory inference, training, and evaluation.

## 2. Metadata Coding & Exclusions
- **Sex coding:** `0.0` = Female (`F`), `1.0` = Male (`M`), verified empirically via acoustic fundamental frequency (F0) distributions across the cohort. Missing Sex (`n=1` HC speaker) and missing Age (`n=2` HC speakers) are imputed inside development folds using training-fold median/mode only for demographic baselines and confound adjustment; they are never used in the acoustic deployment model.
- **Task naming alignment:** `metadata_*.csv` lists spontaneous monologue files as `*_ESPONTANEA_*.wav`, whereas `audios/` and `grbas/Free.csv` store them as `*_FREE_*.wav`. We treat `FREE` as the spontaneous monologue task (`monologue`).
- **Clinical severity columns:** `UPDRS scale`, `H-Y Stadium`, and `Time Disease (years)` exist in `metadata_pd.csv`, but are strictly excluded from all screening targets, predictors, and progression claims.
- **Medication state:** 51/53 PD participants are marked `ON` (including `'ON '`), and 2 `OFF`; 1 HC participant (`0045`) carries `Medication status='ON'` in metadata. All verified speakers keep their cohort group label (`HC` vs `PD`), with medication state treated as a cohort limitation.

## 3. Shared Acoustic Extraction & Segment Selection
- `phase9/acoustics.py` is the repository's frozen, hash-verified app acoustic engine (`decode`, `prepare`, `measure`). We import and call it directly without modifying `phase9/acoustics.py` so existing app behaviour and frozen verification checksums remain intact.
- **Sample rate:** NeuroVoz WAVs are uniformly 44,100 Hz, 16-bit mono PCM. Per `phase9.acoustics.decode`, audio is processed at native sample rate (44,100 Hz) for primary models, matching live WAV uploads. Sample-rate sensitivity (downsampling to 16,000 Hz) is evaluated explicitly in Phase 5.
- **Primary `/a/` gate (`prepare`) vs relaxed voiced-segment fallback:** In the app, `phase9.acoustics.prepare` enforces clipping (`<0.5%`), RMS (`>=-50 dBFS`), duration (`>=0.70 s`), longest continuous voiced run (`<=3.0 s` centered), AND the offline `/a/` vowel recognizer (`accepts_ah`). Because `accepts_ah` was calibrated partly on English/sung exemplars, Phase 0/2 audit exact pass rates on NeuroVoz `/a/` and compare strict app-gate coverage against the same longest-voiced-run segmenter without `accepts_ah` for secondary sensitivity.
- **Other tasks (`/e, i, o, u/`, DDK, listen-and-repeat, monologue):** These tasks are not sustained `/a/` vowels and therefore cannot pass `accepts_ah`. For these tasks, `decode` and `measure` from `phase9.acoustics` are reused on the longest continuous voiced run (vowels) or active voiced span (DDK / connected speech), supplemented by task-appropriate prosodic/DDK metrics.

## 4. Quality Metrics & Cross-Corpus / Browser Channel-Shift Scope
- **Estimated SNR proxy:** Because ground-truth clean references do not exist for field recordings, SNR is approximated per recording from 20 ms frame powers as $10\log_{10}(P_{95} / \max(P_{10}, 10^{-12}))$.
- **Silence ratio:** Fraction of 20 ms frames whose RMS falls below $\max(10^{-45/20}, 0.01 \times \text{peak RMS})$.
- **Browser-recorded healthy controls:** No real human browser-recorded HC WAVs are stored in this repository. Rather than inventing or capturing unapproved participant audio, Phase 5 documents this gap explicitly and uses the public `datsets/ah-phonation-classification/hotdesk-vowels/` sustained `/a/` recordings as a non-NeuroVoz microphone/channel reference.

## 5. Privacy & Licensing
- NeuroVoz is governed by Zenodo record `10.5281/zenodo.10777657` / `13647600` (CC BY-NC-ND 4.0 and corpus Data Usage Agreement). Raw audio, derived audio, and speaker-linked parquet caches remain in git-ignored paths (`datsets/NeuroVoz/`, `data/neurovoz_cache/`) and are never committed or redistributed.

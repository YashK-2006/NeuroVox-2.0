# Model Card: MaxAccuVocal (`neurovoz-screening-v1.0.0`)

> **Research screening prototype, not a medical device.**

## Model Details
- **Model Name:** `MaxAccuVocal`
- **Runtime Artifact (Pure NumPy / Streamlit Cloud):** `models/neurovoz/MaxAccuVocal.json` (`neurovoz-linear-json-v1`, serialized losslessly from frozen `neurovoz_screening_v1.joblib`)
- **Frozen Research Bundle:** `models/neurovoz/MaxAccuVocal.joblib` (`models/neurovoz/neurovoz_screening_v1.joblib`, SHA-256: `12f0919ed97704aa43e70f16c948c3a7bccc1132ce56bb8ec7a1b1eca9c2e6c9`)
- **Algorithm:** `svm_linear` over 81 shared Branch A handcrafted acoustic features (`phase9.acoustics` jitter/shimmer/HNR/NHR + F0, CPPS, F1–F3, MFCC 1–13 + deltas, 0–8 kHz spectral centroid/rolloff/flux), standardized and Platt-calibrated inside development CV.
- **Inference API & App Wiring:** `neurovoz.inference.predict_screening(audio_path)` and `neurovoz.inference.classify_sample(sample)` (available in `streamlit_app.py` and `phase9/ui/workspace.html` under Research model -> `MaxAccuVocal · Castilian Spanish NeuroVoz`, with zero runtime dependency on `joblib`, `scikit-learn`, `pandas`, or `lightgbm`).
- **Pre-set Threshold:** `0.5638` (development Youden's J optimum).

## Intended Use & Out-of-Scope
- **Intended Use:** Offline academic research benchmarking on Castilian Spanish sustained `/a/` recordings.
- **Out-of-Scope:** Clinical diagnosis, patient triage, treatment monitoring, disease severity (UPDRS/H-Y) estimation, progression tracking, or deployment as a medical device.

## Training & Evaluation Data
- **Corpus:** NeuroVoz (`datsets/NeuroVoz/`, Mendes-Laureano et al. 2024; Zenodo `10.5281/zenodo.10777657` / `13647600`, CC BY-NC-ND 4.0).
- **Split:** 86 verified development speakers (44 HC, 42 PD) for nested 5×3 CV and final refit; 22 locked test speakers (11 HC, 11 PD) accessed once. Four unverified IDs (`0059`, `0068`, `0069`, `0084`) excluded.

## Performance Summary (Speaker-Level)
- **Development Nested 5×3 CV (`/a/`):** AUROC 0.737 [0.624, 0.841], Bal. Acc. 0.714 [0.618, 0.807], Brier 0.207, ECE 0.092.
- **One-Shot Locked Test (`/a/`, n=22):** AUROC 0.686 [0.471, 0.893], Bal. Acc. 0.636 [0.455, 0.818], Sens. 0.545 [0.273, 0.818], Spec. 0.727 [0.455, 1.000], Brier 0.219, ECE 0.145.
- **Age+Sex Baseline (Dev):** AUROC 0.637; **Age+Sex-residualized `/a/` CV:** AUROC 0.708 [0.591, 0.817].

## Robustness, Cross-Corpus, & Key Limitations
- Degrades under heavy additive noise (5–10 dB SNR) and lossy compression; see `results/neurovoz/tables/robustness_degradation.csv`.
- Cross-corpus transfer (`NeuroVoz <-> Italian`) drops relative to within-corpus CV due to recording channel, microphone, and language/cohort shift (`results/neurovoz/tables/robustness_cross_corpus.csv`).
- **Known Limitations:** PD cohort predominantly ON medication (51/53); age (+7.1 yr) and recording-date confounds; balanced 50/50 cohort inflates PPV compared to real-world screening prevalence (1–2% prevalence yields PPV 2.0%–3.9%); strict app `/a/` gate (`accepts_ah`) rejects 45.6% of development NeuroVoz `/a/` takes.

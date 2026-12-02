# Phase 2: Speaker-Grouped Gate Evaluation Set & Baseline

## 1. Dataset Composition & Speaker-Grouped Split (Local-Only Audio)

All audio remains in git-ignored local folders (`datsets/`). Speakers are partitioned deterministically (`seed=42`, `60% dev / 40% locked_eval` by speaker ID) so zero speakers overlap between calibration (`dev`) and final verification (`locked_eval`).

- **VALID Sustained `/a/`:**
  - **NeuroVoz** (`*_A[123]_*.wav`): Healthy Controls (`HC`) and Parkinson's Disease (`PD`) speakers.
  - **Italian Parkinson's Voice and Speech** (`*VA*.wav <= 30 s`): `HC` and `PD` speakers.
  - *Volunteer browser recordings note:* Live human volunteer recordings across 3+ microphone types were not collected in this sandbox session; device/room diversity is supplemented via synthetic resampling (`16 vs 48 kHz`), `±3 dB` gain, `±0.2 s` trim, and SNR perturbations.
- **INVALID (Labelled Cause):**
  - **Other vowels (`/e, i, o, u/`):** `100` real NeuroVoz vowel recordings (`49` in `dev`).
  - **Running speech:** `80` real NeuroVoz connected-speech/word recordings (`48` in `dev`).
  - **Synthetic gross failures (`10` synthetic speakers):** silence, noise-only, too-short (`0.45 s`), too-quiet (`-58 dBFS`), clipped (`12x` gain), several separate `"ah"`s (`0.55 s + 0.6 s pause + 0.55 s`), pure electronic tone, and low-SNR noise (`SNR ~ -3 dB`).

## 2. Baseline Metrics (`legacy` Gate on `dev` Split, `n = 374`)

95% confidence intervals are computed via **400-replicate speaker-cluster bootstrap** (resampling speakers, not clips).

| Metric | Legacy Gate (`dev`, `n=374`) | 95% Speaker Bootstrap CI | Target |
| :--- | :---: | :---: | :---: |
| **FRR — Valid `/a/` Overall (`n=213`)** | **58.2%** | `[48.7%, 66.5%]` | `<= 5.0%` |
| **FRR — Valid `/a/` Healthy (`n=88`)** | **54.5%** | `[43.5%, 69.1%]` | `<= 5.0%` |
| **FRR — Valid `/a/` PD (`n=125`)** | **60.8%** | `[48.4%, 73.6%]` | `<= 5.0%` |
| **FAR — Gross Failures (`n=112`)** | **0.0%** | `[0.0%, 0.0%]` | `<= 2.0%` |
| **FAR — Other Vowels (`/e,i,o,u/`, `n=49`)** | **2.0%** | `[0.0%, 6.5%]` | Report honestly |
| **Latency / Peak Traced Memory** | `19.48 ms/clip` | `41.03 MB` | Pi-4 friendly |

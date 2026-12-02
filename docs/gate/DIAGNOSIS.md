# Phase 1 Diagnosis: Why the Legacy Quality Gate Rejects Valid Recordings

**Local Fixtures Note:** `tests/local_fixtures/failing/` and `tests/local_fixtures/passing/` were empty at diagnosis time; all experiments below were executed against **363 real sustained `/a/` recordings** from **NeuroVoz** (`250` files: `116` HC, `134` PD) and **Italian Parkinson's Voice and Speech** (`113` files: `58` HC, `55` PD), plus controlled synthetic perturbations. *(If you have 5–10 personal failing/passing browser clips, place them in `tests/local_fixtures/{failing,passing}/` for local regression checks.)*

---

## 1. Real-Corpus False Rejection Breakdown (Legacy Gate)

| Dataset & Group | Total `/a/` | Passed | Failed (`VOWEL_IDENTITY`) | Failed (`NO_CONTINUOUS_VOICED`) | Failed (Other) | Overall False-Reject Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NeuroVoz HC** | 116 | 62 | **50 (43.1%)** | 3 (2.6%) | 1 (`TOO_SHORT`) | **46.6%** |
| **NeuroVoz PD** | 134 | 60 | **72 (53.7%)** | 1 (0.7%) | 1 (`TOO_QUIET`) | **55.2%** |
| **Italian HC** | 58 | 10 | **43 (74.1%)** | 2 (3.4%) | 3 (`>30s DECODE`) | **82.8%** |
| **Italian PD** | 55 | 19 | **35 (63.6%)** | 1 (1.8%) | 0 | **65.5%** |
| **Combined Real `/a/`** | **363** | **151** | **200 (55.1%)** | **7 (1.9%)** | **5 (1.4%)** | **58.4%** |

**Primary Root Cause:** `phase9/vowel.py:accepts_ah()` (`VOWEL_IDENTITY`) is responsible for **200 / 212 (94.3%)** of all rejections on real sustained `/a/` recordings!

---

## 2. Ranked Root Causes & Hypothesis Tests (`H1–H9`)

| Rank | Hypothesis | Status | Evidence & Measured Impact |
| :---: | :--- | :--- | :--- |
| **1** | **H6: Vowel-identity check (`accepts_ah`) fails by speaker, sex, dialect, and PD dysphonia** | **CONFIRMED (Primary)** | Rejects **55.1% (200/363)** of real `/a/` recordings (`53.7%` NeuroVoz PD, `43.1%` NeuroVoz HC, `74.1%` Italian HC, `63.6%` Italian PD). Trained only on VocalSet singing + 32 Saarbrücken speakers (`vowel_model.json`). Top failing sub-checks: `vowel_max_fail_run` (153), `vowel_match_interior` (141), `vowel_match_selected` (140), `vowel_formant_resolved` (61), `vowel_median_p_a` (48), `vowel_median_f1` (46). Synthetic fronted `/a/` `(650,1450,2550)` and backed `/a/` `(650,950,2400)` also fail. |
| **2** | **H5: Pitch/voicing/formant limits fail on high-F0 / dysphonic / creaky voices** | **CONFIRMED (Secondary)** | Synthetic `/a/` at `F0 = 280 Hz` fails `vowel_formant_resolved` (`F2-F1` vs Burg bandwidth); `14` Italian `/a/` clips fail `vowel_max_gap > 0.25 s` due to brief glottal breaks outside the main 2–3 s run. Meanwhile `F0 = 75..220 Hz` passes pitch tracking (`FLOOR=60, CEILING=600`). |
| **3** | **H7: DC offset & normalization order** | **CONFIRMED (Minor)** | Adding DC offset `+0.85` to a valid `/a/` causes `accepts_ah` to fail (`VOWEL_IDENTITY`) and inflates `clipping` (`>= 0.99`) and `RMS` because DC is not removed before checks. |
| **4** | **H9: Single generic error message hides true failure cause** | **CONFIRMED (UX/Observability)** | All 5 sub-checks inside `accepts_ah` raise `"We couldn’t verify a single sustained /a/..."`, giving users no actionable guidance. |
| **5** | **H4: Onset/offset & mid-clip gap sensitivity** | **PARTIALLY CONFIRMED** | `click` (200 samples >= 0.995) and `fading_tail` passed `prepare()`, **but** `accepts_ah` checks `max(diff(times)) <= 0.25` and `matches[interior]` across the *entire* clip rather than only the selected steady segment `[i, j]`, so a brief cough/breath before or after the main hold can fail the whole take. |
| **6** | **H1: Duration mismatch (`2–4 s` UI vs `3.0 s` window)** | **REJECTED** | `prepare()` requires `>= 0.70 s` continuous voicing (`1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 s` all `PASS`, picking `min(3.0, end-start)`). The `0.451–3.451 s` window in the walkthrough video is simply the middle `3.0 s` of a `3.592 s` recording. |
| **7** | **H2: Sample-rate assumptions (`8–96 kHz`)** | **REJECTED (for `prepare`)** | Resampled synthetic `/a/` passes at `8, 16, 22.05, 44.1, 48, 96 kHz` (`fail=[]`). |
| **8** | **H3: Browser processing (`EC/NS/AGC`) & codec** | **INCONCLUSIVE (Mitigated in code)** | `workspace.js` already sets `echoCancellation: false, noiseSuppression: false, autoGainControl: false` and prefers lossless PCM/WAV `AudioWorklet` (fallback `MediaRecorder` `audio/wav;codecs=1` or `audio/webm;codecs=pcm`). Real browser-specific driver/OS overrides cannot be tested without live mic captures in `tests/local_fixtures/`. |
| **9** | **H8: Upload path (bit depth, stereo, 96 kHz)** | **REJECTED (WAV) / CONFIRMED (Non-WAV)** | `PCM_U8`, `PCM_16`, `PCM_24`, `PCM_32`, `FLOAT`, `DOUBLE`, stereo, and 8–96 kHz decode cleanly when sample rate matches content. Non-WAV files (`.mp3`, `.m4a`) are rejected with a clear message. |

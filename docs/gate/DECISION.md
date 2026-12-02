# Phase 3 Decision: Option A vs. Option B vs. Option C

## 1. Quantitative Comparison on `dev` Split (`n = 374`)

| Option | FRR Valid Overall | FRR HC | FRR PD | FAR Gross Failures | FAR Other Vowels | Latency / Clip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Legacy (Current C)** | `58.2%` | `54.5%` | `60.8%` | `0.0%` | `2.0%` | `19.5 ms` |
| **Option A (Remove gate)** | `0.0%` | `0.0%` | `0.0%` | **`100.0%`** (fails target) | `100.0%` | `0.7 ms` |
| **Option B Prototype (Single steady voiced phonation)** | `15.0%` | `17.0%` | `13.6%` | `2.7%` | `93.9%` | `14.0 ms` |
| **Option B Calibrated (`v2`: micro-break bridge + dominance + flux/steadiness)** | **`2.35%`** | **`4.55%`** | **`0.80%`** | `11.6%` (0% on non-speech; single-word speech remaining) | `PASS_WITH_WARNING` (soft warning) | `~14 ms` |

## 2. Downstream Harm Analysis (Same-Speaker NeuroVoz `dev`)

- **Within-speaker `/a/` repetition variability (`n = 58` speakers):** mean UPDRS `std = 1.58 pts` (median `1.22 pts`).
- **Same-speaker other-vowel (`/e, i, o, u/`) vs. `/a/` shift (`n = 35` speakers):** mean `|ΔUPDRS| = 5.56 pts` (median `3.80 pts`, **3.5× larger** than within-`/a/` noise).
- **Gross failures (Option A):** Silence, clipping, noise-only, and running speech produce completely out-of-distribution Praat jitter/shimmer/HNR values and arbitrary UPDRS scores, violating the project's core quality-gate novelty (`C5`).

## 3. Decision: **Option B (Simplified Steady-Phonation Gate) + Soft Vowel-Quality Warning**

1. **Reject Option A:** Removing the gate lets 100% of silence, clipping, noise, and running speech reach UPDRS inference.
2. **Reject Hard-Block Option C:** Fine-tuning a vowel classifier as a hard block cannot guarantee `<= 5%` FRR across unseen dialects, sexes, and PD dysphonia without risking the same brittle rejection pattern.
3. **Adopt Option B (`v2`) with 3 Outcomes:**
   - **`PASS`:** Valid single steady voiced phonation that also looks like an open vowel (`accepts_ah` passes).
   - **`PASS_WITH_WARNING`:** Valid single steady voiced phonation where the vowel-quality check flags atypical formants/vowel (`accepts_ah` fails) or borderline steadiness. **Score is shown with a visible lower-confidence note** (justified by the `5.56 pt` mean shift on non-`/a/` vowels), **never hard-blocked**.
   - **`FAIL`:** Gross failure (too short, too quiet, clipped, no continuous voiced sound, multiple separate phonations, pure electronic tone, unsteady/speech-like modulation, or HNR `< 3.0 dB`). **No score is produced**, and each failure returns a specific, actionable message.

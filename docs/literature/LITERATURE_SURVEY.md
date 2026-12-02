# Literature Survey & Evidence Synthesis: Time-Aware Explainable ML for Early Parkinson's Disease Voice Biomarkers

**Review Window:** 2023-01-01 to 2026-12-02 (strict earliest-public-date enforcement)  
**Corpus Scope:** **72 NEW verified full-text papers** (>3 pages, title-verified, SHA-256 logged) + **5 seed base papers (`B1–B5`)** = **77 total library records**  
**Project Alignment:** Core goals `C1–C6` (*Time-Aware Explainable Machine Learning for Predicting Motor Symptom Progression in Early Parkinson's Disease Using Voice Biomarkers*, SRM IST Dept. of ECE).

---

## 1. Executive Summary & Corpus Overview

Across 38 logged queries in Europe PMC, OpenAlex, arXiv, and Crossref (`literature/search_log.csv`), 360 deduplicated 2023–2026 records were screened, yielding **72 new verified full-text PDFs** satisfying all 17 thematic minimums (`T1–T17`), year-balance targets (`2023: 7`, `2024: 13`, `2025: 24`, `2026: 28`), Tier-1 representation (`27/72`, `37.5%`), and the preprint cap (`16/72`, `22.2% <= 25%`). Of the 5 seed base papers, `B3`, `B4`, and `B5` were verified in full text, while `B1` (IEEE JBHI, paywalled) and `B2` (Springer/PMC, automated bot-block in sandbox) are recorded as `METADATA-ONLY` with legal OA/publisher links in `literature/download_list.csv`.

![PRISMA Selection Flow](prisma_flow.png)

![Corpus Year and Type Distribution](figures/year_and_type_dist.png)

![Theme Coverage T1-T17](figures/theme_coverage.png)

### Key Finding in One Paragraph
Voice-based Parkinson's disease (PD) ML is **saturated in within-dataset binary screening** (often reporting 90–99% accuracy under record-level or leaky validation), yet **severely under-validated for subject-independent longitudinal progression forecasting, calibrated uncertainty, home-microphone quality gating, and edge deployment**. Crucially, recent 2025–2026 studies (`2025_Starcke_TheEffectDataLeakage`, `2026_Casado_InterpretableAndAuditablePip`, `2026_Shahriar_UncertaintyAwarePersonalized`) demonstrate that removing data leakage collapses inflated accuracies, while simple persistence/LOCF baselines (`MAE = 0.591`, `R2 = 0.999` on UCI Telemonitoring in `2026_Shahriar_UncertaintyAwarePersonalized`) expose why predicting raw UPDRS without forecasting **future change (`ΔUPDRS`)** over a clinically meaningful horizon (e.g., 28 days) is insufficient.

---

## 2. Taxonomy of How Voice is Used as a PD Signal

| Paradigm | Representative Signals / Models | Verified Corpus Examples | Primary Strength | Primary Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **P1: Handcrafted Acoustic + Classical ML / Trees** | Jitter, shimmer, HNR, CPPS, MDVP, MFCC; XGBoost, RF, SVM | `2023_Scimeca_RobustAndLanguageIndependent`, `2025_NM_InterpretableAndBalancedMach`, `2026_Tsutsumi_DetectionCandidateAcousticBi` | High clinical interpretability (TreeSHAP), tiny footprint (<45 MB RAM) | Sensitive to recording conditions if uncalibrated |
| **P2: Spectrogram / CNN / RNN** | Mel-spectrograms, CNNs, LSTMs | `2023_Ibarra_TowardsCorpusAndLanguage`, `2025_Malekroodi_SpeechBasedParkinsonDetectio` | Captures local time-frequency patterns | Overfits small `N` corpora (`N < 100`) without subject splits |
| **P3: Speech Foundation Models (SSL)** | wav2vec 2.0, HuBERT, WavLM, Whisper, ParkMAE | `B1`, `B3`, `2024_Quatra_ExploitingFoundationModelsAn`, `2025_Ando_ParkmaeCrossLinguisticMasked`, `2026_LoaizaBonilla_VoiceBiomarkerFoundationMode` | Strong cross-lingual/cross-corpus binary AUC | Heavy compute (~100M–1.5B params), opaque embeddings, no severity calibration |
| **P4: Multimodal Fusion** | Voice + gait/IMU, handwriting, selfie video, clinical vars | `2023_Adams_UsingSmartwatchAndSmartphone`, `2025_A_DynamicContextAwareMulti`, `2026_V_MultimodalExplainableArtific` | Higher ceiling for clinical staging | Requires multi-sensor hardware unavailable in voice-only home settings |
| **P5: Longitudinal Trajectory & Mixed-Effects / Digital Twins** | GAMM, LMM, DAT-PD, Bayesian digital twins | `B4`, `2026_DR_LongitudinalVoiceBiomarkerTr`, `2026_Shahriar_UncertaintyAwarePersonalized`, `2026_Hemedan_ClinicUpdatedDigitalTwin` | Models within-subject temporal evolution | Rarely tested on unseen subjects with conformal 28-day Δ-forecasting |

---

## 3. Evidence-Based Analysis (Q1–Q5) & GRADE Certainty

### Q1. How promising is voice as a PD biomarker for screening vs. progression?
- **Binary PD vs. HC Screening — Certainty: MODERATE-TO-HIGH (with cross-corpus caveats):** Approximately 70–90% of PD patients exhibit hypokinetic dysarthria or vocal changes (`B5`; `2025_Dudek_AnalysisVoiceSpeechAnd`). Cross-corpus SSL approaches achieve ~91–92% sensitivity/specificity when domain-adapted (`B3`: `92.13%` spec, `91.22%` sens), and consensus acoustic features generalize across languages (`2026_Hossain_CrossCorpusConsensusFeature`).
- **Severity Estimation & Longitudinal Progression Forecasting — Certainty: LOW-TO-MODERATE:** Longitudinal voice studies remain sparse (`T3–T5`). On mPower smartphone data, domain-adaptive transfer learning (`DAT-PD`) reduced MDS-UPDRS estimation MAE from `5.21` (MFCC) to `2.74` units (`95% CI: 2.44–3.01`; `2026_DR_LongitudinalVoiceBiomarkerTr`). On UCI Telemonitoring (`N=42`), mixed-effects GAMM achieved `MSE 6.56 / MAE 2.00` (`B4`, same-subject last time point), while `2026_Shahriar_UncertaintyAwarePersonalized` showed `MAE 0.561, R2 0.989` — **nearly matched by simple LOCF persistence (`MAE 0.591, R2 0.999`)**. Forecasting **future 28-day change (`ΔUPDRS`)** strictly out-of-subject remains largely unaddressed.

### Q2. Why do published accuracies (86–99.7%) fail to transfer to real-world home use?
- **Internal Validation & Leakage Bias — Certainty: HIGH:** `B5` (PRISMA of 69 studies) found `53/69 (76.8%)` used internal validation only and only `9/69 (13.0%)` used external/federated validation. `2026_Casado_InterpretableAndAuditablePip` explicitly demonstrated that a leaky pipeline produces an artificial `AUC = 1.0`, whereas strict leakage-free subject splits drop performance to `AUC = 0.8836` (`88.60%` sens, `70.19%` spec) and permutation tests collapse to `0.556`. Similarly, `2025_Starcke_TheEffectDataLeakage` showed that excluding overt diagnostic clinical features causes specificity to collapse. `B5` also highlighted SMOTE-induced inflation (Hawi et al. [10]: `88.8%` accuracy vs. `71.1%` specificity).

### Q3. Handcrafted acoustic biomarkers vs. Speech Foundation Models (SSL)
- **Certainty: MODERATE:** SSL models (`B1`, `B3`, `2025_Malekroodi_SpeechBasedParkinsonDetectio`, `2026_LoaizaBonilla_VoiceBiomarkerFoundationMode`) outperform raw MFCCs on cross-corpus binary detection, and `2025_GimenoGmez_UnveilingInterpretabilitySel` explores post-hoc interpretability of SSL layers. However, SSL models require substantial memory/compute (limiting Raspberry Pi 4 deployment `<150 ms, <45 MB RAM`), whereas Praat/MDVP biomarkers (`jitter`, `shimmer`, `HNR`, `CPPS`) paired with gradient-boosted trees enable native **TreeSHAP** clinical attribution (`2025_NM_InterpretableAndBalancedMach`, `2026_Casado_InterpretableAndAuditablePip`) and sub-50 MB edge inference.

### Q4. Uncertainty Quantification, Audio Quality Gates, and Edge Deployment
- **Conformal Prediction — Certainty: LOW in PD Voice:** While conformal prediction is mature in clinical time-series and general healthcare UQ (`2024_Nolte_EfficientNormalizedConformal`, `2025_Hoblos_UncertaintyQuantificationMet`, `2025_Unknown_ConformalPredictionForOut`, `2026_Long_UnifiedPerspectiveConformalP`), **0/72** verified PD voice papers implement **subject-grouped conformal prediction intervals** for 28-day motor UPDRS forecasting.
- **Audio Quality Gates & Edge Deployment — Certainty: LOW:** `B5` and `2024_Bergh_TelemedicineAndRemoteMonitor` emphasize real-world home recording variability (background noise, mic distance, clipping), and TinyML surveys (`2023_Abadade_ComprehensiveSurveyTinyml`, `2024_Elhanashi_AdvancementsTinymlApplicatio`, `2025_Malche_VoiceActivatedHomeAutomation`) cover IoT edge inference, yet **integrated end-to-end PD voice pipelines combining an automated audio quality gate + SQLite longitudinal history + CUSUM alerts on Raspberry Pi 4** are absent in the 2023–2026 corpus.

### Q5. Modality Comparison: Voice vs. Alternative Digital & Clinical Modalities
| Modality | Early Sensitivity | Home Burden / Cost | Longitudinal Evidence | Key Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **Voice / Speech** | Moderate–High (70–90% prevalence) | Very low (mic/phone, passive/active) | Moderate (`B4`, `2026_DR_LongitudinalVoiceBiomarkerTr`) | Noise, mic variance, small `N` in UCI (`N=42`) |
| **Smartwatch / IMU / Gait** | High for bradykinesia/tremor (`2023_Adams_UsingSmartwatchAndSmartphone`, `2026_Chacko_LongitudinalMonitoringMotorS`) | Moderate (wearable adherence) | Growing (`2026_Chacko_LongitudinalMonitoringMotorS`) | Hardware cost & battery compliance |
| **Selfie Video / Facial** | Moderate (`2026_S_ParkinsonDiseaseAssessmentWi`) | Low–Moderate (camera) | Limited | Privacy & lighting sensitivity |
| **DaTscan / Neuroimaging** | Gold-standard dopaminergic (`B1` secondary ref) | Very high (clinical, invasive/radiotracer) | Low frequency (annual/biannual) | Unsuitable for weekly home tracking |

---

## 4. Methodological Quality & Risk-of-Bias Audit

Across our 72 verified papers (`literature/evidence_table.csv`), `21/72` rely on internal/unspecified splits and `14/72` on standard K-fold CV (which risks record-level leakage when multiple recordings per patient exist). Only `8/72` mention conformal/calibrated UQ (mostly general ML/UQ methodology papers in `T7`, not PD voice forecasting).

![Validation and Research Gaps](figures/validation_and_gaps.png)

---

## 5. Gap Register Mapped to Core Goals (`C1–C6`)

| Gap ID | Evidence-Backed Gap in 2023–2026 Literature | Mapped Goal | How Our Project Solves It |
| :--- | :--- | :--- | :--- |
| **G1** | >90% of PD voice studies do static binary screening; progression studies (`B4`, `2026_Shahriar_UncertaintyAwarePersonalized`) estimate current UPDRS without forecasting **28-day change (`ΔUPDRS`)** using strictly causal past features. | **C1** | Causal rolling features from a patient's own past recordings only; dual targets: current motor UPDRS and 28-day `ΔUPDRS`. |
| **G2** | `76.8%` internal-only validation (`B5`); record-level leakage inflates AUC to `1.0` (`2026_Casado_InterpretableAndAuditablePip`); persistence/LOCF ceiling (`R2=0.999`, `2026_Shahriar_UncertaintyAwarePersonalized`) is rarely reported as a baseline. | **C2** | Strict `GroupKFold` (subject-independent) + forward-chaining temporal split, benchmarked explicitly against persistence (LOCF) and linear-trend baselines. |
| **G3** | SSL foundation models (`B1`, `B3`, `2026_LoaizaBonilla_VoiceBiomarkerFoundationMode`) use 100M–1.5B opaque parameters lacking clinician-readable acoustic attribution. | **C3** | Interpretable Praat/Parselmouth biomarkers (`jitter`, `shimmer`, `HNR`, `CPPS`, MDVP) with **TreeSHAP** per-visit explanations. |
| **G4** | Point estimates dominate (`B4`, `2026_DR_LongitudinalVoiceBiomarkerTr`); no PD voice progression model provides finite-sample **subject-grouped conformal prediction** (90% coverage). | **C4** | Subject-grouped conformal prediction intervals calibrated for 90% coverage on unseen patients. |
| **G5** | Home/telemonitoring audio suffers SNR, clipping, and microphone variability (`B5`, `2024_Bergh_TelemedicineAndRemoteMonitor`) without automated pre-inference gating. | **C5** | Pre-inference audio quality gate (clipping, SNR/noise floor, mic-distance proxy) rejecting or flagging degraded captures. |
| **G6** | Telemedicine workflows are described conceptually (`B4`) rather than deployed as lightweight (<45 MB RAM, <150 ms) edge systems with longitudinal change-point alerts. | **C6** | Lightweight tree models deployed on Raspberry Pi 4 (<150 ms, <45 MB RAM) with web UI, SQLite patient history, and CUSUM trend alerts. |

---

## 6. Novelty-Threat Check

We audited the 5 closest 2025–2026 competitors against `C1–C6`:
1. **`2026_Shahriar_UncertaintyAwarePersonalized` (PLOS One, Aug 2026):** Closest in title (*uncertainty-aware personalized estimation of PD severity from longitudinal speech* on UCI Telemonitoring with patient-wise split). **Why our project remains novel:** (a) Shahriar estimates *current* motor UPDRS (where LOCF gets `MAE 0.591, R2 0.999`), not **28-day future `ΔUPDRS` forecasting** (`C1`); (b) uses `0` conformal prediction (`C4`); (c) lacks an audio quality gate (`C5`) and Raspberry Pi 4 edge deployment (`C6`).
2. **`2026_DR_LongitudinalVoiceBiomarkerTr` (Front Digit Health, Jul 2026):** Domain-adaptive transfer learning (`DAT-PD`) on mPower (`MAE 2.74`). Lacks 28-day Δ-forecasting, conformal intervals, and edge deployment.
3. **`B4` (`Tong et al., arXiv:2507.20058`):** Mixed-effects GAMM on UCI (`MSE 6.56, MAE 2.00`). Evaluated only at each existing patient's last time point (no unseen-subject test), point estimates only, no edge system built.
4. **`2026_Casado_InterpretableAndAuditablePip` (Preprint, 2026):** Leakage-free interpretable voice pipeline, but binary PD detection only (no UPDRS progression, no conformal UQ, no edge).
5. **`2026_Hemedan_ClinicUpdatedDigitalTwin` (medRxiv, 2026):** Bayesian progression digital twin, but multi-domain clinical/PPMI focus rather than lightweight voice-only edge telemonitoring.

---

## 7. Prioritized Plan Changes for Our Project

1. **Mandatory Persistence & Linear-Trend Baselines (High Priority):** Following `2026_Shahriar_UncertaintyAwarePersonalized` (`LOCF MAE = 0.591`), report persistence (LOCF) and linear-trend baselines alongside our model on both current UPDRS and 28-day `ΔUPDRS` so reviewers see honest incremental skill over inertia.
2. **Fix Base Paper Citations in Deck (High Priority):** Update `B1` DOI to `10.1109/JBHI.2025.3548917` (pp. `5181–5190`), remove the unverified `"UPDRS inter-rater kappa 0.65–0.75"` attribution to `B3`, replace DBN+ANFIS `"54.4% AUROC"` with its verified metric, and replace the Stanford Medicine news item on Slide 3 with `B5` (2025) + `2025_Dudek_AnalysisVoiceSpeechAnd` (`Sensors`, 2025).
3. **Explicitly Acknowledge UCI Constraints (Medium Priority):** Note `N=42` and linearly interpolated UPDRS labels, and position mPower (`2026_DR_LongitudinalVoiceBiomarkerTr`) as a future external validation target.

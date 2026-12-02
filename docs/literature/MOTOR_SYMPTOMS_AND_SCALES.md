# Motor Symptoms & Clinical Rating Scales Report (Parkinson's Disease)

**Evidence Basis:** Grounded in 2023–2026 verified corpus (`T17`, `T14`, `T5`, `T15`: `2025_N_MotorSymptomsParkinsonDiseas`, `2026_Chacko_LongitudinalMonitoringMotorS`, `2026_Tysz_ImpactSubthalamicNucleusDeep`, `2026_Hemedan_ClinicUpdatedDigitalTwin`, `2026_Shahriar_UncertaintyAwarePersonalized`, `2025_Dudek_AnalysisVoiceSpeechAnd`, `B5`), plus a clearly labelled **Foundational References (Outside 2023–2026 Corpus)** appendix for original scale definitions.

---

## 1. Cardinal Motor Symptoms of Parkinson's Disease & Voice Manifestation

As synthesized in `2025_N_MotorSymptomsParkinsonDiseas` (*Frontiers in Aging Neuroscience*, 2025) and `2026_Chacko_LongitudinalMonitoringMotorS` (*Scientific Reports*, 2026), Parkinson's disease (PD) is clinically characterized by four cardinal motor features resulting from nigrostriatal dopaminergic degeneration:
1. **Bradykinesia** (slowness of movement and progressive decrement in amplitude/speed — required for clinical diagnosis).
2. **Resting Tremor** (typically 4–6 Hz pill-rolling tremor, asymmetric at onset).
3. **Muscular Rigidity** (cogwheel or lead-pipe resistance to passive movement).
4. **Postural Instability & Gait Disturbance** (impaired balance, shuffling gait, freezing of gait).

### How Motor Impairment Manifests in Voice (Hypokinetic Dysarthria)
- Approximately **70–90% of PD patients** develop voice and speech impairment (`B5`; `2025_Dudek_AnalysisVoiceSpeechAnd`), driven by laryngeal rigidity, bradykinesia of the vocal folds and articulators, and reduced respiratory drive.
- **Acoustic Correlates (`C3`):**
  - **Phonation / Glottal Instability:** Elevated **jitter** (cycle-to-cycle fundamental frequency perturbation) and **shimmer** (amplitude perturbation), alongside reduced **HNR** (Harmonics-to-Noise Ratio) and **CPPS** (Cepstral Peak Prominence Smoothed) reflecting breathiness and incomplete glottal closure (`2026_Tsutsumi_DetectionCandidateAcousticBi`, `2023_Scimeca_RobustAndLanguageIndependent`).
  - **Articulation & Prosody:** Reduced vowel space area, monopitch/monoloudness, and articulatory timing deficits (`2026_LoaizaBonilla_VoiceBiomarkerFoundationMode`).

---

## 2. Clinical Rating Scales: UPDRS vs. MDS-UPDRS vs. Hoehn & Yahr

| Scale | Structure & Scope | Motor Subscale Range | Role in Our Project & Literature | Key Limitations Noted in 2023–2026 Corpus |
| :--- | :--- | :--- | :--- | :--- |
| **Unified Parkinson's Disease Rating Scale (UPDRS)** | Legacy 4-part clinical scale (Parts I–IV); **Part III = Motor Examination** (14 items, 0–4 each) | **0–108** (Motor UPDRS) | Target label in **UCI Parkinsons Telemonitoring** (`N=42`, 5,875 recordings, linearly interpolated between baseline/3-mo/6-mo visits; `B4`, `2026_Shahriar_UncertaintyAwarePersonalized`) | Rater subjectivity, episodic clinic snapshots, non-uniform item weighting, floor/ceiling effects (`2026_Chacko_LongitudinalMonitoringMotorS`, `2026_Shahriar_UncertaintyAwarePersonalized`). |
| **MDS-UPDRS** (Movement Disorder Society-sponsored revision) | Modernized 4-part scale: Part I (Non-motor), Part II (Motor ADLs), **Part III (Motor Exam, 33 scores across 18 items)**, Part IV (Motor complications) | **0–132** (MDS-UPDRS Part III) | Used in modern cohorts (e.g., PPMI, mPower/DAT-PD `2026_DR_LongitudinalVoiceBiomarkerTr` reporting `MAE 2.74` MDS-UPDRS units) | Still episodic, clinic-bound, and subject to inter-rater variability and medication ON/OFF state (`2024_MajdaZdancewicz_SpeechSignalAnalysisPatients`, `2026_Hemedan_ClinicUpdatedDigitalTwin`). |
| **Hoehn & Yahr (H&Y) Scale** | Global staging of functional disability & bilaterality | **Stages 1–5** (often with 1.5, 2.5) | Used for cohort stratification (early PD: H&Y 1–2; e.g., `2026_Shahriar_UncertaintyAwarePersonalized` 3-stage ordinal accuracy `0.92`) | Coarse ordinal steps; insensitive to short-term 28-day progression (`C1`). |

### Critical Caveat for Voice-Based Monitoring (`T15` & `T17`)
- **Medication & DBS Confounding:** Levodopa ON/OFF fluctuations (`2024_MajdaZdancewicz_SpeechSignalAnalysisPatients`) and Subthalamic Nucleus Deep Brain Stimulation (`2026_Tysz_ImpactSubthalamicNucleusDeep`) alter vocal acoustics independently of underlying disease progression.
- **Label Interpolation in UCI Telemonitoring:** Because UCI motor UPDRS labels were linearly interpolated between clinic visits (`B4`), high `R2` (`0.989–0.999` in `2026_Shahriar_UncertaintyAwarePersonalized`) partly reflects temporal smoothness of interpolated labels—reinforcing why **28-day `ΔUPDRS` forecasting** and **subject-grouped conformal intervals (`C1, C4`)** are essential.

---

## 3. Foundational References (Outside 2023–2026 Counted Corpus)

- **Fahn S, Elton RL, UPDRS Program Members (1987):** *Unified Parkinson's Disease Rating Scale.* In *Recent Developments in Parkinson's Disease*, Vol. 2, pp. 153–163. (Original UPDRS definition).
- **Goetz CG et al. (2008):** *Movement Disorder Society-sponsored revision of the Unified Parkinson's Disease Rating Scale (MDS-UPDRS): scale presentation and clinimetric testing results.* Movement Disorders, 23(15):2129–2170. (Original MDS-UPDRS definition).
- **Hoehn MM, Yahr MD (1967):** *Parkinsonism: onset, progression and mortality.* Neurology, 17(5):427–442. (Original H&Y staging).
- **Tsanas A, Little MA, McSharry PE, Ramig LO (2009/2010):** *Accurate telemonitoring of Parkinson's disease progression by noninvasive speech tests.* IEEE TBME / UCI Parkinsons Telemonitoring (`DOI: 10.24432/C5ZS3N`).

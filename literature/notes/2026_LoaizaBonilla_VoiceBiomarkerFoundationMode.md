# 2026_LoaizaBonilla_VoiceBiomarkerFoundationMode: A voice-biomarker foundation model for ALS monitoring and Parkinson’s screening

- **ID:** `2026_LoaizaBonilla_VoiceBiomarkerFoundationMode`
- **Authors & Year:** Arturo Loaiza‐Bonilla, Pranav Arora, Nathan Hayman, Andres Deik (2026; first public: 2026-09-04)
- **Venue / Type / Tier:** npj Digital Medicine | `article` [PEER-REVIEWED] | Tier-2
- **Identifier / URL:** `10.1038/s41746-026-03206-z` | https://www.nature.com/articles/s41746-026-03206-z_reference.pdf
- **Themes:** T1, T4
- **PDF Verification:** `literature/pdfs/2026_LoaizaBonilla_VoiceBiomarkerFoundationMode.pdf` (8 pages, SHA-256 `253be8854c44...`)

## Extracted Structured Summary
- **Abstract / Core Scope (p.1):** npj | digital medicine Perspective Published in partnership with Seoul National University Bundang Hospital Article in Press https://doi.org/10.1038/s41746-026-03206-z A voice-biomarker foundation model for ALSmonitoringandParkinson’sscreening Check for updates Arturo Loaiza-Bonilla 1,2,3 , Pranav Arora4, Nathan Hayman4 & Andres Deik5 Speech production integrates respiratory, laryngeal, articulato
- **Dataset(s) Detected:** NeuroVoz, mPower, UCI, Telemonitoring
- **Speech Task(s) Detected:** sustained vowel, reading, diadochokinetic, DDK, smartphone
- **Features / Representation:** jitter, shimmer, MFCC
- **Model(s) Detected:** wav2vec, HuBERT, WavLM, Whisper, Transformer
- **Validation Protocol:** Subject-independent/LOSO; Cross-corpus/External; K-fold CV
- **Uncertainty / Calibration:** Point estimates / none detected
- **Audio Quality / Noise:** Audio quality/noise addressed
- **Edge / Deployment:** Edge/mobile/latency discussed
- **Key Quantitative Snippets (verbatim numbers from text):** (p.2) The diagnostic AUROCs reviewed below are relevant chieﬂy as; (p.2) analytical-validity evidence feeding these CoUs, not as ends in themselves; (p.2) administer and have their own sensitivity and standardization limitations.
- **Limitations Noted:** (p.1) data partition, preventing identity leakage between training and testing).; (p.1) cautionary lessons about data leakage, modest real-world operating points, and the potential value of
- **Verified Short Quote (<=15 words, p.2):** "Established speech features Articulatorytimingis amongthe earliestand mostdiscriminatingcandidate signals."

## Risk-of-Bias & C1-C6 Mapping
- **Leakage / Split RoB:** Low/Unclear (subject-independent mentioned)
- **Relevance to C1-C6:** Mapped to themes T1, T4.

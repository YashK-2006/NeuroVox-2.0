# 2026_araldi_ParkinsonDiseaseDetectionFro: Parkinson's Disease Detection from Speech Signals: Comparison of Three Different Approaches with Cross-Corpus Evaluation

- **ID:** `2026_araldi_ParkinsonDiseaseDetectionFro`
- **Authors & Year:** Çetin Şaraldi, Zehra Bozdağ (2026; first public: 2026-09-30)
- **Venue / Type / Tier:** Harran Üniversitesi Mühendislik Dergisi | `article` [PEER-REVIEWED] | Tier-2
- **Identifier / URL:** `10.46578/humder.1923413` | https://dergipark.org.tr/en/download/article-file/5880115
- **Themes:** T8
- **PDF Verification:** `literature/pdfs/2026_araldi_ParkinsonDiseaseDetectionFro.pdf` (20 pages, SHA-256 `638bc5f7ce08...`)

## Extracted Structured Summary
- **Abstract / Core Scope (p.1):** 172 This work is licensed under a Creative Commons Attribution 4.0 International License (CC BY 4.0) Bu eser Creative Commons Atıf- 4.0 (CC BY 4.0) Uluslararası Lisansı ile Lisanslanmıştır. Öz Bu çalışma, konuşma sinyallerinden Parkinson hastalığının (PH) tespiti için üç farklı yaklaşımın çapraz veri kümesi (cross-corpus) değerlendirmesini sunmaktadır. Farklı kayıt ortamları, diller ve konuşma gör
- **Dataset(s) Detected:** PC-GITA, mPower, MDVR-KCL, UCI, Telemonitoring
- **Speech Task(s) Detected:** reading, diadochokinetic, DDK, smartphone
- **Features / Representation:** jitter, shimmer, MFCC, openSMILE, spectrogram, SHAP
- **Model(s) Detected:** wav2vec, Random Forest, SVM, CNN, LSTM, Transformer, GAMM
- **Validation Protocol:** Cross-corpus/External
- **Uncertainty / Calibration:** Point estimates / none detected
- **Audio Quality / Noise:** Audio quality/noise addressed
- **Edge / Deployment:** Edge/mobile/latency discussed
- **Key Quantitative Snippets (verbatim numbers from text):** (p.1) highest accuracy (88.91%) with 20-second segments, whereas the RF model obtained the highest AUC (0.961).; (p.1) The Hybrid CNN+ViT model attained an AUC of 0.935 and 85.81% accuracy with 15-second segments.; (p.1) scenario (Test: PC-GITA), the Wav2Vec 2.0-based Deep Neural Network (DNN) model achieved an AUC of 0.726,
- **Limitations Noted:** (p.1) generalizability was assessed using a Leave-One-Dataset-Out (LODO) protocol.; (p.1) for use in Parkinson’s disease screening applications; however, generalization across different speech tasks
- **Verified Short Quote (<=15 words, p.1):** None extracted

## Risk-of-Bias & C1-C6 Mapping
- **Leakage / Split RoB:** Low/Unclear (subject-independent mentioned)
- **Relevance to C1-C6:** Mapped to themes T8.

# 2025_Malche_VoiceActivatedHomeAutomation: Voice-activated home automation system for IoT edge devices using TinyML

- **ID:** `2025_Malche_VoiceActivatedHomeAutomation`
- **Authors & Year:** Timothy Malche, Sandeep Kumar Budhani, Pramod Kumar Soni, Govind Murari Upadhyay (2025; first public: 2025-06-06)
- **Venue / Type / Tier:** Discover Internet of Things | `article` [PEER-REVIEWED] | Tier-2
- **Identifier / URL:** `10.1007/s43926-025-00165-x` | https://link.springer.com/content/pdf/10.1007/s43926-025-00165-x.pdf
- **Themes:** T10
- **PDF Verification:** `literature/pdfs/2025_Malche_VoiceActivatedHomeAutomation.pdf` (24 pages, SHA-256 `32862b56cd9a...`)

## Extracted Structured Summary
- **Abstract / Core Scope (p.1):** Home automation systems are popular because they enhance the quality of life and the way users interact with the environment. Deploying complex machine learning models on Internet of Things (IoT) devices with limited resources is still difficult. This study proposes a home automation system based on a TinyML (Tiny Machine Learning) model to recognize specific spoken
- **Dataset(s) Detected:** UCI
- **Speech Task(s) Detected:** See text
- **Features / Representation:** MFCC, spectrogram, SHAP
- **Model(s) Detected:** CNN, LSTM
- **Validation Protocol:** See text (internal/unspecified)
- **Uncertainty / Calibration:** Point estimates / none detected
- **Audio Quality / Noise:** Audio quality/noise addressed
- **Edge / Deployment:** Edge/mobile/latency discussed
- **Key Quantitative Snippets (verbatim numbers from text):** (p.1) The model attains an 96.67% test accuracy.; (p.4) from Google Speech Commands dataset, achieving an accuracy of 96.4% using only 62,000 parameters.; (p.4) explored the latency and accuracy of the keyword spotting model in streaming and non-streaming modes on mobiles
- **Limitations Noted:** (p.1) Using TinyML, the limitations of memory size, processing power and latency associated with IoT devices are; (p.1) In future work, this limitation can be eliminated by integrating multilingual instructions.
- **Verified Short Quote (<=15 words, p.1):** "The model attains an 96.67% test accuracy."

## Risk-of-Bias & C1-C6 Mapping
- **Leakage / Split RoB:** High/Unclear (check split)
- **Relevance to C1-C6:** Mapped to themes T10.

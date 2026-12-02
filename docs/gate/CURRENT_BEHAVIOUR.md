# Current Sustained-Vowel Quality Gate Behaviour (Phase 0 Trace)

## 1. End-to-End Flow

```mermaid
flowchart TD
    A["Browser Capture (workspace.js)<br/>getUserMedia: channelCount=1, EC/NS/AGC=false<br/>MediaRecorder (audio/wav or webm;codecs=pcm) or AudioWorklet PCM"] --> B["WAV Blob (base64) or Upload WAV"]
    B --> C["streamlit_app.py (op='load') -> accounts/workspace/audio.py:validated()"]
    C --> D["phase9/acoustics.py:decode()<br/>RIFF/WAVE check, 1-2 ch, 8-96 kHz, <=30 s, <=12 MiB, finite & |x|<=8"]
    D --> E["phase9/acoustics.py:prepare(sample)<br/>1. clipping < 0.5% frames >= 0.99<br/>2. mono RMS >= -50 dBFS<br/>3. duration >= 0.70 s<br/>4. longest Praat voiced run >= 0.70 s (60-600 Hz)<br/>5. middle <=3.0 s window [i, j]<br/>6. phase9/vowel.py:accepts_ah(sound, pitch, i/sr, j/sr)"]
    E -->|Retake| F["UI #feedback: 'We couldn't verify a single sustained /a/...'"]
    E -->|Pass| G["op='analyze' -> phase9/motor_demo.py:quality_window()<br/>HNR CC mean >= 3.0 dB on [i, j]"]
    G -->|Pass| H["phase9/acoustics.py:measure() + predict_updrs_and_symptoms()"]
```

## 2. Every Check, Threshold, Units, and Failure Message

| Stage | Check | Threshold & Units | Failure Message |
| :--- | :--- | :--- | :--- |
| `audio.py:validated` | Container & subtype | `RIFF/WAVE` & subtype in `{PCM_U8, PCM_16, PCM_24, PCM_32, FLOAT, DOUBLE}` | `"Export the recording as an uncompressed PCM or floating-point WAV."` |
| `audio.py:validated` | Max decoded samples | `frames * channels <= 6,000,000` (default) | `"This WAV exceeds the decoded sample limit..."` |
| `acoustics.py:decode` | Size & duration | `0 < bytes <= 12 MiB`, `1 <= frames <= rate * 30 s`, `8000 <= rate <= 96000 Hz`, `channels in {1,2}` | Specific size/rate/channel/duration message |
| `acoustics.py:prepare` | Clipping | `mean(max_ch(|x|) >= 0.99) < 0.005` (`0.5%` frames) | `"{clipping:.1%} of frames reach near full scale..."` |
| `acoustics.py:prepare` | Minimum RMS | `RMS(mono) >= 10^(-50/20) = 0.003162` (`-50 dBFS`) | `"Signal level is too low..."` |
| `acoustics.py:prepare` | Minimum duration | `duration >= 0.70 s` | `"The clip is too short for a stable voiced segment..."` |
| `acoustics.py:prepare` | Longest voiced run | Praat AC pitch (`60–600 Hz`, `10 ms` step): max contiguous `F0 > 0` run `>= 0.70 s` | `"Too little continuous voiced sound..."` |
| `vowel.py:accepts_ah` | Voiced frame count & gap | `len(voiced_frames) >= 12` (`50 ms` step, `64 ms` win) & `max(diff(times)) <= 0.25 s` | **Generic:** `"We couldn’t verify a single sustained /a/. Please hold only one open “ah” (/a/, as in “father”) for 2–4 seconds, then try again."` |
| `vowel.py:accepts_ah` | Formant resolution (`selected`) | `mean(F2 - F1 > max(80 Hz, (BW1+BW2)/2)) >= 0.75` | **Same generic `/a/` message** |
| `vowel.py:accepts_ah` | Classifier median support (`selected`) | `median(P(class='a')) >= 0.58` | **Same generic `/a/` message** |
| `vowel.py:accepts_ah` | Frame match rate (`interior` & `selected`) | `plausible_open & ((P('a')>=0.50) | (open_vowel & P('a')>=0.10)) & (harm_frac>=0.05)` mean `>= 0.80` on both `interior` and `selected` | **Same generic `/a/` message** |
| `vowel.py:accepts_ah` | Max non-matching gap (`interior`) | Max consecutive failing frames in `interior` `< 5` (`< 0.25 s`) | **Same generic `/a/` message** |
| `motor_demo.py:quality_window` | Harmonicity (HNR) | `mean(HNR_cc[valid]) >= 3.0 dB` on `[i, j]` (`FLOOR=60 Hz`) | `"Too little periodic voice above noise..."` |

Note: **All 5 sub-checks inside `accepts_ah()` collapse into the single generic `"We couldn’t verify a single sustained /a/..."` message.**

## 3. Learned Vowel Model Details (`phase9/vowel_model.json`)

- **Exists:** Yes (`phase9/vowel_model.json`, built by `phase9/build_vowel_gate.py`).
- **Model Type:** `StandardScaler` + multinomial `LogisticRegression(C=5, max_iter=1000, random_state=42)` over 5 vowel classes (`a, e, i, o, u`).
- **Features (18):** 13 mel-cepstral coefficients (`100–3800 Hz`, 32 mel filters) + `log(F1, F2, F3)` + `(F1/F3, F2/F3)` from Praat Burg formants (`max_formant=5300 Hz`).
- **Training Data:**
  - VocalSet singing vowels (`f1..f9`, `m1..m11` minus held-out `{f2, f5, f8, m2, m5, m8}`; `_long_straight_{a,e,i,o,u}.wav`, DOI `10.5281/zenodo.1442513`).
  - Saarbrücken Voice Database normal-pitch spoken vowels (`32` sessions, `a/i/u`, DOI `10.5281/zenodo.16874898`).
  - **No Parkinson's disease speakers, no noisy/ordinary-mic home recordings, and no `/e, o/` spoken vowels in training.**
- **SHA-256 (`phase9/vowel_model.json`):** `1ae87f042fd30ea5425759b5322ae059a84d73d1c4b125e0c22191f6cc1ec146`.

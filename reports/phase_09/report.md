# Phase 9 · Voice-analysis app

The local Streamlit app records or uploads a WAV, plays it back and measures a highlighted voiced segment with Praat. The Study Results view presents the frozen severity and progression results for the test and validation cohorts separately. Screening is unavailable because the checkout contains neither suitable Parkinson’s/control recordings nor a compatible evaluated screening classifier. The acoustic values describe the recorded voice.

## A real recording through the app

The published sustained vowel **P01_VWL.wav** lasted 5.480 s. Praat measured 13 acoustic quantities over 1.240–4.240 s. Re-extraction gave identical values. The CSV exported by each browser contained the input recording’s SHA-256 checksum. [Hotdesk’s source dataset, CC BY 4.0](https://doi.org/10.5281/zenodo.7098345)

| Local jitter | Local shimmer | Mean HNR | Mean framewise NHR |
|---:|---:|---:|---:|
| 0.679% | 6.230% | 15.023 dB | 0.04459 |

![Published vowel with analyzed segment and measurements](screenshots/chrome_analyzed.png)

## Verification

| Check | Observed result |
|---|---|
| Acoustic tests | 4 passed. The tests cover supported WAV inputs, invalid files, retake criteria, segment bounds, measurement scale and the historical cohorts. |
| Chrome 158.0.8127.37 and Playwright WebKit 27.2 | Both passed the desktop and phone-width workflows. Playback advanced, waveform controls responded, replacements cleared prior results, and the CSV matched the sample. Both reported zero browser script errors. |
| Retakes | Silence prompted a microphone-level adjustment, clipping prompted a gain or distance adjustment, unvoiced noise prompted a sustained vowel, and an invalid upload prompted a WAV export. |
| Microphone | Chrome captured from the built-in MacBook Air microphone and the default OnePlus Buds Bluetooth input in separate runs. Stop released the audio tracks. A virtual microphone fed the published vowel through recording and extraction. Denied permission left WAV upload available. |
| Layout | Desktop and phone panels were reviewed at 1440 × 1050 and 390 × 844 CSS pixels. Both engines applied backdrop blur to the floating navigation, recorder and player. |
| Frozen work | The Phase 8 verifier passed with the holdout guard locked. The original 188 tracked files matched base commit `683a495`. The app reads the two checksummed aggregate CSVs for study results. |

Safari’s WebDriver refused automation because **Allow remote automation** is disabled. Playwright WebKit exercised the layout and WAV workflow. Native Safari and a physical iPhone remain unverified. Physical microphone tests established that capture and stop worked. The vowel used to verify extraction came from the published recording.

[Desktop empty](screenshots/chrome_empty.png) · [Retake](screenshots/chrome_retake.png) · [Phone layout](screenshots/webkit_phone_analyzed.png) · [Historical study view](screenshots/chrome_study.png) · [All screenshots](screenshots/)

[Launch instructions and acoustic definitions](../../docs/phase9_app.md) · [Machine-readable verification receipt](verification.json)

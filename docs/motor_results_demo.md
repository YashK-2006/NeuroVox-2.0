# Motor-score demo

Run the existing Streamlit entry point from the repository root with Python 3.12.

```sh
python -m streamlit run streamlit_app.py --server.port 8541
```

Sign in with Google and choose **Start voice test**, or choose **Try the demo without signing in** to open the voice test directly. Record or upload a sustained “ah” (`/a/`), then choose **Analyze sample**. Every sustained-`/a/` analysis (across `MaxAccuVocal`, `MedialVox`, `AccuVox`, and `Motor UPDRS`) now computes a pure-NumPy **NeuroVoz MDS-UPDRS Part III motor estimate (`0–132`)** and **explainable motor & bulbar symptom correlates**, shown both inline inside Voice Lab and in the full Results & History report tabs (`#results`, `#history`). Exiting the demo or signing out clears session history. Guest access is limited to the Motor UPDRS workflow. Uploaded and recorded audio is processed on the app server. Print / save PDF uses the browser’s print dialog.

## Authentication

The sign-in page uses a local SVG voice ring, a pointer-responsive idle animation and a glass action panel. The ring is decorative. The sign-in page never requests microphone permission. The logo is the repository's original four-colour Google SVG, inlined in the button.

The client-side `handleGoogleSignIn` in `accounts/workspace/gateway.js` emits a login action. Its server callback in `instrument_gateway.py` calls the existing native Streamlit OIDC handler. The GIS integration point is marked for future work. No provider credentials go to the component.

**Configuration.** Guest demo requires no credentials. Google OIDC uses `auth.client_id`, `auth.client_secret`, `auth.cookie_secret`, `auth.redirect_uri` and `auth.server_metadata_url` in Streamlit secrets. `GOOGLE_CLIENT_ID` is an optional server environment variable; when supplied, it must match the configured OIDC client ID. For details see [.streamlit/secrets.example.toml](../.streamlit/secrets.example.toml). Register the exact callback for the deployment, including `http://localhost:8541/oauth2callback` for the local command above.

**Gateway checks.** Tested the normal Streamlit entry at 320, 390, 1440 and 1920 pixels. Verified the static reduced-motion ring, initial error-free page, unavailable-provider fallback, keyboard-only activation, guest WAV analysis, result badge and exit back to sign-in. An isolated component check exercised the connecting spinner, login trigger and stalled-redirect fallback. A real provider round trip and Raspberry Pi performance remain unverified. Screenshots are stored in `Runtime Images/instrument-gateway/`.

## Prediction adapter

`phase9.motor_demo.predict(wav_bytes, patient_id, history)` returns a JSON-compatible dictionary powered by `neurovoz.motor_updrs.predict_updrs_and_symptoms` and [MaxAccuVocal_UPDRS.json](../models/neurovoz/MaxAccuVocal_UPDRS.json) (`neurovoz-updrs-v1.0.0`) with zero runtime dependency on `joblib`, `scikit-learn`, `pandas`, or `lightgbm`. The Streamlit callback uses a verified Google subject or an opaque guest session identifier and supplies only the current session’s history. It can reuse decoded PCM and the already selected vowel window. A failed gate yields issues and an absent score. The existing gate checks format, duration, clipping, level, voicing, vowel identity, and mean segment HNR of at least 3 dB (unavailable ambient SNR is returned as null).

In `neurovoz-updrs-v1.0.0`, the motor UPDRS estimate (`0–132` scale) comes from a Ridge model (`alpha = 100.0`) over the 81 Branch A sustained-`/a/` features fitted strictly on the 81 verified NeuroVoz development speakers with known UPDRS/control status (`MAE = 7.60` dev CV / `8.09` held-out test, Spearman `r = 0.468` CV / `0.292` test, 90% empirical OOF conformal half-width `±13.1` pts yielding `95.0%` held-out test coverage). Each prediction surfaces the top 8 exact linear acoustic UPDRS point contributors and 6 L2 logistic motor/bulbar symptom correlates (`Hypophonic voice`, `GRBAS-G dysphonia`, `GRBAS-B breathiness`, `Vocal tremor`, `Sialorrhoea correlate`, and `Dysphagia correlate`), combining recording-level acoustic drivers with observed NeuroVoz dev prevalence inside the predicted UPDRS severity tier. Research prototype only: sustained `/a/` acoustics directly reflect laryngeal and bulbar motor involvement, while limb bradykinesia, rigidity, and gait require physical examination. A 28-day change requires a prior test within three days of the target date, and CUSUM uses a session-baseline rule (allowance 1, threshold 8 points). Longitudinal use across logins requires authorized durable history. **Raspberry Pi integration is pending**; this change adds no hardware driver.

## Verification

| Check | Local result |
| --- | --- |
| Normal app, signed-out login | Inline logo and button rendered at 320, 1440 and 1920 px. Real Google round trip pending. |
| Light / dark and reduced motion | Chromium exercised the dashboard, Results and History at 1440 px light and 320 px dark with reduced motion. No horizontal overflow at those widths. |
| Keyboard | Dashboard CTA, recording, stop and analysis activated with Enter. |
| Upload and recording | Test-only vowel WAV and Chromium virtual microphone reached Results. Physical microphone and Raspberry Pi unverified. |
| Quality gate | Short, quiet, clipped and noise-only fixtures returned no score. |
| Loading / failure / timeout | Exercised the component with a delayed response, an explicit processing failure and an expired 45-second deadline. |
| Score and history | Demo badge, first-test insufficient history, interval and contribution display, history navigation, retry, and printable report verified. A backend test exercises a 28-day comparison. |
| Existing acoustics | Five acoustic regression tests passed. |

Browser tests used a local isolated workspace with synthetic test audio. No patient data or external accounts were used.

```sh
python -m unittest phase9.test_acoustics
python -m unittest discover -s tests -p 'test_motor_demo.py'
```

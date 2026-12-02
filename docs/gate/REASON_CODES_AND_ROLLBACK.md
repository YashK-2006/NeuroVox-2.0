# Reason Codes, User Messages, and Rollback Instructions

## 1. Reason-Code & Message Table (`phase9/gate.py`, `gate_config.yaml`)

| Reason Code | Outcome | User-Facing Message |
| :--- | :--- | :--- |
| `OK` | `PASS` | *(none)* |
| `ATYPICAL_VOWEL_QUALITY` | `PASS_WITH_WARNING` | Steady voice accepted, though vowel resonance differed from a typical “ah” (/a/). UPDRS and acoustic estimates are shown with lower confidence. |
| `SHORT_HOLD_WARNING` | `PASS_WITH_WARNING` | Accepted a brief voiced hold (<1.2 s). Holding “ah” for 2–4 seconds gives steadier measurements. |
| `CLIPPED` | `FAIL` | Recording is clipped (too loud). Move farther from the microphone or lower input gain, then try again. |
| `NO_SOUND` | `FAIL` | No sound detected. Check that your microphone is unmuted and hold a comfortable “ah” for 2–4 seconds. |
| `TOO_QUIET` | `FAIL` | Recording is too quiet. Move closer to the microphone and sustain a comfortable “ah” for 2–4 seconds. |
| `TOO_SHORT` | `FAIL` | Recording is too short for a stable voice measurement. Hold one steady “ah” for 2–4 seconds. |
| `NO_CONTINUOUS_VOICED` | `FAIL` | Not enough steady voiced sound detected. Hold one continuous “ah” without whispering or pausing. |
| `MULTIPLE_PHONATIONS` | `FAIL` | Detected pauses or more than one sound. Please hold a single uninterrupted “ah” for 2–4 seconds. |
| `NON_VOICE_TONE` | `FAIL` | Sound lacks natural vocal harmonics. Record a natural human “ah” into the microphone. |
| `UNSTEADY_OR_SPEECH` | `FAIL` | Detected speech-like changes or unsteady modulation. Hold one steady, unchanging “ah” for 2–4 seconds. |
| `LOW_HNR` | `FAIL` | Too much background noise relative to voice. Move to a quieter room and hold a steady “ah”. |

## 2. Instant Rollback Instructions

To revert immediately to the legacy sustained-`/a/` classifier gate without any code changes, set:

```bash
export GATE_VERSION=legacy
```

(In Streamlit Cloud / deployment secrets, set `GATE_VERSION = "legacy"`.) The default is `v2` (`GATE_VERSION=v2`).

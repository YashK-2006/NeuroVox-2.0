# NeuroVox voice workspace

Launch from the repository root with Python 3.12 and the installed root requirements.

```sh
.venv-phase9/bin/streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8541
```

Community Cloud uses the same entry point and the committed Streamlit static-serving setting. The app opens on Home. The routes for Recording guide, Voice lab and Study results share a mounted component. Audio remains in the current session when navigating between these screens. Individual takes produce acoustic measurements and a selectable research classification after analysis. MedialVox uses the real-only Figshare model and AccuVox uses the final Figshare + BigVSAN model. DueVoci v2 uses connected Italian passage readings from all three Italian cohorts. Selecting it switches the recording guide, length limits, extraction and CSV to the passage workflow. Changing between speech and vowel tasks clears the previous take. English passage performance is unmeasured.

## Images and typography

The desktop photograph is an original AI-generated editorial illustration of an adult sustaining a vowel toward a phone in warm indoor light. The portrait and guide images are alternate crops of that same illustration. The three optimized WebP files are in `static/neurovox`. The seven-second silent hero film is an original photorealistic animation. Two generated expression keyframes were interpolated with bidirectional optical flow, localized blink and jaw timing, and a subtle camera move. The packaged 1600×900 H.264 MP4 runs at 24 fps. The guide strip uses three additional generated editorial photographs (room, device and listener). Its subjects contribute no audio or measurements. The lab reveal uses an actual screenshot of the running app before a recording. Reference images, MyHealthPrac media, and the previous illustrative acoustic plots are excluded from the interface. The supplied archive contains 30 reference visuals. The palette comes from the supplied Figma JSON. The typography reference specifies Neue Montreal. No deployment font license accompanied it. The locally served Inter variable font and its SIL Open Font License come from the [Inter project](https://github.com/rsms/inter).

## Reference motion and adaptation

Chrome inspection included desktop and mobile first load, scrolling down and back, navigation, a desktop CTA hover, mobile menu and an FAQ disclosure. Timings below distinguish browser-reported animations from sampled geometry. No frame-accurate timing was established for the hero text, CTA or mobile menu. [Design reference](https://www.myhealthprac.com/)

| Reference section | Trigger and movement | Timing, direction and replay | Mobile and NeuroVox treatment |
|---|---|---|---|
| Hero | Hero video was playing with looping enabled | Continuous media, no verified entrance curve | Present at both widths. NeuroVox loops the muted film, pauses when offscreen, offers a playback toggle and uses the portrait poster for reduced motion. Headline lines rise over 650 ms with a 70 ms stagger. These are authored timings. |
| Header | Scrolling changed the header and active section link | Active desktop transitions reported 400 ms ease | Compact menu replaces desktop links. NeuroVox uses native hash navigation and a keyboard-operated mobile menu. |
| CTA | Pointer over pill with circular end icon | Exact source travel and easing unresolved | A 2 px diagonal response over 200 ms is shared with keyboard focus. |
| Icon and card sequences | Animated icon shapes, changing descriptions and repeating card track | Browser reported 5 s linear icon animation, 450 ms ease-in-out description and 42 s linear marquee | The editorial strip moves with scroll until manually controlled. A scroll-linked arc advances Record, Select and Measure; buttons allow direct selection. The Voice Lab reveal links to the actual workspace. |
| FAQ | Click disclosure header; answer expands vertically | Sampled desktop item grew from 63 to 97 to 103 px over roughly 0.7 s; exact easing unresolved | Accordion markup present on mobile. Measurements and extraction settings use native disclosures. |
| Mobile menu | Tap Menu to reveal section destinations | Exact overlay easing and reversal unresolved | NeuroVox opens an opaque menu on tap or Enter and closes it on selection or Escape. |
| Guide, study and traces | NeuroVox route change or decoded recording | Authored 250 ms opacity entrance | Reduced motion removes transitions and entrance effects. The home arc uses normal flow with step buttons under reduced motion. |

## Data paths and verification

The app decodes the WAV to mono, applies the production quality checks and selects a sample-aligned window in the longest continuous voiced run. An accepted window reaches the existing Praat extractor on Analyze. Pitch is a trace in Hz. The CSV contains five jitter, six shimmer and two harmonicity measurements, with full precision, sample boundaries, input hash and extraction configuration. The UI rounds values for reading and preserves undefined results. Selected playback is a bounded PCM slice of the full recording.

Study Results reads repository-relative aggregate CSVs from `reports/short_voice`, `reports/italian_long_voice` and `reports/phase_08`. Phase 8 verifies its frozen checksums. Missing inputs yield an unavailable message for the affected study. Private audio, per-speaker outputs and model training folders are outside the runtime dependencies.

Chrome verification used the normal Streamlit entry point at 1440×900, 390×844 and 390×640. Screenshots in this directory show only the landing page and empty lab. The short-phone check also exercised reduced motion, enlarged browser text, keyboard menu activation and Escape. Chrome loaded the packaged Inter font. Browser-denied microphone access produced an explicit denial with the input meter hidden. Successful physical microphone capture and a hosted Community Cloud session were not exercised.

A local end-to-end test used genuine sustained vowels from the Italian release under the project's documented CC BY 4.0 research access. One accepted take passed through upload, analysis, full and segment playback and CSV download. All 13 exported values matched direct extraction; displayed values matched at their display precision. The segment ended at its actual audio boundary. Replacing the take with a rejected recording cleared the old values and displayed the extractor's reason. No participant identifiers, recordings or populated participant screenshots accompany this report. [Source and license](../../reports/italian_long_voice/model_card.md)

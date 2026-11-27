# NeuroVox 2.0 · Local voice-analysis app

The app records microphone input or reads a WAV, plays it back, plots the selected signal and measures a sustained voiced segment using Praat. The historical study view reads the two checksummed Phase 8 aggregate tables for the test and validation cohorts. Live recordings are a separate measurement workflow.

## Launch

Use Python 3.12 from the repository root. A separate environment keeps the research dependencies intact.

~~~sh
python3.12 -m venv .venv-phase9
.venv-phase9/bin/python -m pip install -r requirements-phase9.txt
env -u PHASE8_UNLOCK .venv-phase9/bin/streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8509 --server.headless=true --browser.gatherUsageStats=false
~~~

Open http://127.0.0.1:8509. Allow microphone access in the browser and operating system when using the record control. WAV upload works independently of microphone permission. Microphone capture requires a secure context such as localhost.

## Voice Analysis

1. Record a comfortable sustained “ah” in a quiet room or choose **Upload WAV**. While recording, the meter shows the recent microphone signal level in dBFS and gives guidance if it is very quiet or near full scale. Stop submits the sample for the sustained /a/ check. A passing sample becomes available for playback. **Discard recording** clears it. Recording stops automatically at 30 seconds.
2. Listen back. A marker tracks playback on the waveform. Hover to read amplitude and time. Use the zoom buttons, drag horizontally to pan, or focus the chart and press +/− and the arrow keys. The playback slider seeks within the original clip.
3. Choose **Analyze sample**, then **View measurements** to jump to the results. The shaded interval with dashed edges identifies the samples presented to Praat. **Export CSV** downloads all measurements directly from the results header. Unavailable values are labelled explicitly. Clear or replace the sample to remove that result.
4. Optional session history stores measurements under a pseudonymous profile after explicit consent. Changes are relative to that profile’s first saved measurements. **Forget profile history** removes those entries. Clear sample discards the active audio and analysis. Audio and profile history use volatile session memory. CSV export is a user-initiated download.

## What is measured

Uploaded audio must be WAV, mono or stereo, 8–96 kHz, up to 30 seconds and 12 MiB. The app decodes in memory and averages stereo channels. Quality checks precede acoustic measurement. At least 0.5% of frames at or above 0.99 full scale on either channel flags potential clipping. Mono RMS below −50 dBFS prompts a louder, closer recording. These are technical retake criteria.

Praat autocorrelation pitch frames use a 10 ms step and a 60–600 Hz range. The app chooses the longest continuous voiced run of at least 0.70 seconds, taking up to 3 seconds from its center. It saves the exact start and end sample indices (start inclusive, end exclusive). The waveform displays the mono playback signal quantized to 16-bit PCM. Extraction uses the decoded floating-point mono samples.

Praat periodic cross-correlation pulses yield five jitter and six shimmer measurements. Relative measures are multiplied by 100 for percent, and absolute jitter is converted to microseconds. Harmonicity uses Praat cross-correlation with unvoiced frames excluded. HNR is the arithmetic mean of valid frame dB values. NHR is the arithmetic mean of the **framewise** inverse linear power ratios, 10^(−HNR/10). This defines the displayed NHR. Equivalence to UCI's precomputed NHR has not been established. The expandable settings list exposes the engine versions and thresholds. [Praat jitter](https://praat.org/manual/Voice_2__Jitter.html) · [Praat shimmer](https://praat.org/manual/Voice_3__Shimmer.html) · [Praat harmonicity](https://praat.org/manual/Harmonicity.html)

## Screening and the historical study

Screening is unavailable. The repository contains numerical UCI #189 voice measurements from Parkinson’s patients and frozen regressors for motor severity and future change. No compatible evaluated case/control screening classifier or participant-labelled Parkinson’s/control raw audio was found in this checkout. Screening sensitivity, specificity and probability calibration are therefore unavailable. The app never sends live acoustic measurements to those regressors.

The Study Results view displays eligible days, frozen and comparator MAE, fixed interval width and patient-average coverage. T1 uses the training mean comparator and T2 uses time only. All displayed historical numbers come from the verified aggregate CSVs. [Final study report](../reports/phase_08/report.md)

## Reproduce the checks

The acoustic tests require only the app dependencies. Browser checks use the running local server, installed Chrome and Playwright WebKit. Supply a real vowel WAV to the browser checks. The verified fixture is Hotdesk’s P01_VWL.wav from *AcousticsAustraliaArticle_dataset: audio samples _ vowel phonation* (CC BY 4.0). It is used as a software test input. The app installation does not download or bundle the recording. The published analyzed screenshots show its waveform and derived measurements. [Source recording and licence](https://doi.org/10.5281/zenodo.7098345)

~~~sh
.venv-phase9/bin/python -m unittest phase9.test_acoustics
.venv-phase9/bin/python -m pip install -r requirements-phase9-verify.txt
.venv-phase9/bin/playwright install webkit
curl -fL https://zenodo.org/records/7098345/files/P01_VWL.wav -o /tmp/neurovox-vowel.wav
.venv-phase9/bin/python -m phase9.verify_browser /tmp/neurovox-vowel.wav --engine chrome
.venv-phase9/bin/python -m phase9.verify_browser /tmp/neurovox-vowel.wav --engine webkit
.venv-phase9/bin/python -m phase9.verify_capture denied
.venv-phase9/bin/python -m phase9.verify_capture virtual /tmp/neurovox-vowel.wav
.venv-phase9/bin/python -m phase9.verify_capture physical
~~~

The physical probe briefly records from the default microphone and clears the clip. The virtual probe plays a real WAV through a Chromium test input to exercise recording and extraction together. Add `--screenshots` to the browser checks to save desktop and phone-width evidence. [Verification receipt](../reports/phase_09/verification.json) · [Screenshots](../reports/phase_09/screenshots/)

## Opening story and sustained /a/ input

The home screen opens on **Our Story**. It presents the project motivation, the patient split and the path from Review 0 to the microphone prototype. Visitors can toggle between a waveform and a spectrogram of the same published vowel. Both plots are generated from Hotdesk’s reference WAV; the UCI study supplied numerical voice measurements. The totals come from checksummed aggregate study files. Bookmark http://127.0.0.1:8509/#voice for the recorder or http://127.0.0.1:8509/#study for the saved results. [Reference recording and licence](https://doi.org/10.5281/zenodo.7098345)

Record one uninterrupted open “ah” (/a/, as in “father”) at a comfortable speaking pitch. Microphone recordings and uploads pass the same on-device check before playback and analysis are enabled. When the check cannot verify /a/, the app clears the previous result, requests a retake and withholds measurement and export. The vowel checker can reject a genuine “ah,” particularly when sung. [Vowel-check results, sources and reproduction](../reports/voice_input/report.md)

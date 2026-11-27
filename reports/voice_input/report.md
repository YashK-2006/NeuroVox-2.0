# Sustained “ah” input check

NeuroVox asks the speaker to hold one open /a/, the “ah” in “father,” for 2–4 seconds at a comfortable speaking pitch. Microphone capture and WAV upload run the same check on the local server before enabling Analyze. On a retake the app clears prior measurements and removes export. A user can record again immediately. The decision concerns the sound the user produced. It carries no Parkinson’s screening interpretation.

## Performance on labelled recordings

| Set | Speakers | “ah” accepted | Other vowels accepted |
| --- | ---: | ---: | ---: |
| Spoken development check | 12 | 9 / 12 | 0 / 24 |
| Separate spoken check | 12 | 9 / 12 | 0 / 24 |
| Sung challenge, original files | 6 | 0 / 6 | 0 / 24 |
| Sung challenge, excerpts of the same files | 6 | 0 / 6 | 0 / 24 |

Each normal-pitch spoken set contains one /a/, /i/ and /u/ per speaker. The three spoken groups (fit, development check and separate check) have disjoint speaker IDs in the Saarbrücken metadata. The independent set missed genuine /a/ recordings. The table counts the entire input workflow, including the minimum continuous voicing requirement. On the separate spoken check, 4 clips failed the duration or continuous voicing check. The CSVs give the reason for every retake. [Separate spoken results](independent_spoken.csv) · [Development check](spoken_check.csv)

The sung recordings cover /a/, /e/, /i/, /o/ and /u/. An early version accepted a sung /o/ excerpt. We revisited this challenge during development, so it measures performance on known difficult examples. The final check rejected even the sung /a/ recordings and their centered excerpts. A user should speak the “ah” at a comfortable pitch. Unseen accents, spoken /e/ and /o/, pathological voices, and differences between microphones still need broader evaluation. The check can admit a different vowel or request a retake for a genuine “ah.” [Sung challenge results](vocalset_check.csv)

## Method and attribution

A regularized multiclass logistic regression uses spectral-envelope coefficients and formant measurements from voiced frames. Training used 162 usable labelled clips, including 70 long straight tones from 14 VocalSet singers and 92 normal-pitch recordings from 32 Saarbrücken speakers. The builder weights each vowel class equally and, within each class, each recording equally. It skips files with too few usable voiced frames. The checked-in model lists the SHA-256 of each training file. The app checks frame agreement across the voiced recording as well as the segment offered for acoustic measurement. It also checks harmonics, pauses and whether the formant estimates support an open vowel. The acceptance thresholds are engineering choices. [Fitting script](../../phase9/build_vowel_gate.py) · [Frame processing and thresholds](../../phase9/vowel.py) · [Praat formant reference](https://www.fon.hum.uva.nl/praat/manual/Create_formant_table__Weenink_1985_.html)

VocalSet by Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo supplies the labelled sung vowels under CC BY 4.0. We used long straight-tone audio from a pinned mirror and checked the files against its Git blob IDs. [VocalSet release](https://zenodo.org/records/1442513) · [Pinned audio mirror](https://github.com/mblackman/vocalset-vowel-voicebanks/tree/c48ab544e94e9788fec11be52b365026bb4a017c/source/vocalset)

The Saarbruecken Voice Database by Manfred Pützer and William J. Barry supplies the normal-pitch spoken /a/, /i/ and /u/ under CC BY 4.0. We used the speech pressure channel of the public healthy archive, checked ZIP entry CRCs and converted its original PCM samples to WAV losslessly. Only source identifiers, derived model parameters and test decisions are stored here. [Database release and terms](https://zenodo.org/records/16874898) · [Speaker metadata](https://stimmdb.coli.uni-saarland.de/)

## Reproduce

Use the pinned app and screening requirements. Put VocalSet long straight-tone WAVs in one directory under the filenames in the builder. For Saarbrücken, extract the builder’s listed sessions from healthy.zip into a flat training directory, and the sessions named in each check CSV into its own flat directory. For each session use the three session-a_n.nsp, session-i_n.nsp and session-u_n.nsp pressure files inside its vowels directory. The classifier uses seed 42. The verified environment used numpy 2.5.5, scikit-learn 1.9.1, praat-parselmouth 0.4.7, soundfile 0.14.0.

~~~sh
.venv-phase9/bin/python -m pip install -r requirements-screening.txt
env -u PHASE8_UNLOCK OPENBLAS_NUM_THREADS=1 .venv-phase9/bin/python -m phase9.build_vowel_gate "$VOCALSET" "$SPOKEN_TRAIN" --output /tmp/neurovox-vowel-model.json
cmp /tmp/neurovox-vowel-model.json phase9/vowel_model.json
.venv-phase9/bin/python -m phase9.verify_vowels "$VOCALSET" > /tmp/vocalset_check.csv
.venv-phase9/bin/python -m phase9.verify_vowels --spoken "$SPOKEN_DEV_CHECK" > /tmp/spoken_check.csv
.venv-phase9/bin/python -m phase9.verify_vowels --spoken "$SPOKEN_SEPARATE_CHECK" > /tmp/independent_spoken.csv
cmp /tmp/vocalset_check.csv reports/voice_input/vocalset_check.csv
cmp /tmp/spoken_check.csv reports/voice_input/spoken_check.csv
cmp /tmp/independent_spoken.csv reports/voice_input/independent_spoken.csv
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m unittest phase9.test_acoustics screening.test_workflow
~~~

A second model build produced byte-identical JSON. Each of the three check tables also reproduced byte-for-byte. Model SHA-256 is `1ae87f042fd30ea5425759b5322ae059a84d73d1c4b125e0c22191f6cc1ec146`. A reference WAV produced identical measurement rows in the browser and Python. Chromium and WebKit passed the desktop and phone-width workflows. Chromium virtual microphone capture exercised an accepted vowel and a retake. A person speaking into a physical microphone and a physical iPhone remain unverified for this change. The frozen progression-study artifacts passed their verification with the holdouts locked. [App and browser commands](../../docs/phase9_app.md)

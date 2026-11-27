# NeuroVoz screening protocol v1

## Intended use and source

The question is whether acoustic measurements of a sustained /a/ can distinguish participants with Parkinson’s disease (PD) from healthy controls (HC) on unseen speakers of the same corpus. Positive denotes PD. A one-recording result is the app use case. A participant result summarizes repeat recordings. This is a research discrimination experiment. Clinical deployment would require a prospective study with the intended population and microphones.

Use the approved, unpacked NeuroVoz v3 release from record 13647600. Keep the restricted corpus and all speaker-linked outputs in private storage outside the checkout. The record lists CC BY-NC-ND 4.0. The authors describe a separate Data Usage Agreement (DUA) and require the applicant to submit it with their details. The access form prohibits reidentification and requires written consent for third-party distribution of the materials or commercial use. It also requires attribution and citation. Check the granted terms before sharing a fitted bundle. [Data release](https://zenodo.org/records/13647600) · [Corpus and access procedure](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655668/)

## Cohort and quality

Inventory every WAV in the release’s audios directory. Resolve each four-digit speaker ID against the group-specific metadata CSVs. Select A1, A2 and A3 only. Reject conflicting groups, malformed names, duplicate names or two copies of the same audio payload among candidate recordings. Preserve source file hashes for processed files. Report candidate and usable counts by group and partition, plus specific reasons for excluded recordings. A participant can have no usable recording. Report these abstentions in the denominators and assess accuracy on usable samples.

Assign candidate speakers before opening their audio, using sorted IDs, stratified 75/25 development/test allocation and seed 42. Save the recording manifest and the one-row-per-speaker split, including metadata speakers without the selected task in the corpus audit. The development stage can only extract development WAVs. Test audio is first opened after the fitted procedure and its inputs are frozen.

## Acoustic measurements and fits

Use the Phase 9 decode and analyze functions directly. Schema v1 defines the feature order and units. Retain all 13 measurements for parity checks. Model inputs omit DDP and DDA, algebraic multiples of RAP and APQ3. Pitch and pulses are extraction intermediates. Use complete vectors of the 11 declared inputs; an unavailable input produces an abstention. There is no imputation. No label, ID, demographic, repetition index, quality variable or acquisition metadata enters the model.

Fit a weighted prior dummy and L2 logistic regression. Each development speaker contributes total weight one in both fits and in the feature standardizer. For logistic regression, compare C values 0.01, 0.1, 1, 10 using five-fold stratification of unique usable development speakers (seed 42). Apply speaker folds to their recordings. Fit the standardizer and classifier anew within each fit fold. Select highest pooled out-of-fold participant balanced accuracy, breaking ties in favor of smaller C. Refit once on all usable development speakers. Record every candidate and fold membership. Require five usable development speakers per class for the registered design.

## Frozen evaluation and research-demo gate

Aggregate recordings by the arithmetic mean of their signed decision scores per speaker. Logistic regression uses positive at log-odds ≥0. The prior dummy predicts PD at weighted prior ≥0.5. Freeze the schema, protocol, pipeline source, extractor, manifests, environment and trained estimators before opening test recordings. Fit no probability calibrator. The intended demo would present the thresholded class and signed feature contributions in log-odds units. Do not display a disease probability.

Report TN, FP, FN, TP, sensitivity, specificity, balanced accuracy and ROC AUC at both levels for both models. Each participant counts once in participant metrics, and each recording counts once in recording metrics. Use 2,000 stratified patient-cluster bootstrap draws with seed 42. Draw speakers within their actual classes, carrying all repeats together, and reuse draws for the paired model-minus-dummy balanced accuracy. Percentile 95% intervals condition on the observed class counts. For either absent class, leave unsupported metrics and intervals unestimated. With fewer than two usable test speakers of either class, suppress bootstrap intervals. Count exclusions separately; small samples and intervals remain a limitation.

Predeclare these research-demo criteria before any corpus fit. At both levels require sensitivity and specificity ≥0.70 and a strictly positive lower paired 95% confidence bound for balanced accuracy gain over the dummy. Require at least 10 usable held-out speakers per class and at least 80% of candidate speakers and candidate recordings usable in **each** held-out class. These are project thresholds for deciding whether to investigate a single-recording demo. Clinical accuracy and robustness to a new microphone remain unverified. A passing corpus result still requires an end-to-end app parity/reload check and model-use permissions before activating the UI. Preserve the single held-out result regardless of outcome.

## Reproduce on the Mac

From the repository root install the screening dependencies in the Phase 9 environment. For the browser parity check, also install the Phase 9 verification requirements and use installed Chrome. The reference WAV is Hotdesk’s published vowel from the Phase 9 verification. [Reference recording and licence](https://doi.org/10.5281/zenodo.7098345)

~~~sh
.venv-phase9/bin/python -m pip install -r requirements-screening.txt -r requirements-phase9-verify.txt
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m screening.check_access
env -u PHASE8_UNLOCK MPLBACKEND=Agg .venv-phase9/bin/python -m unittest -v screening.test_workflow phase9.test_acoustics
env -u PHASE8_UNLOCK .venv-phase9/bin/streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8509 --server.headless=true --browser.gatherUsageStats=false
~~~

With the app running, use another terminal in the same directory.

~~~sh
curl -fL https://zenodo.org/records/7098345/files/P01_VWL.wav -o /tmp/neurovox-vowel.wav
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m screening.verify_parity /tmp/neurovox-vowel.wav
~~~

When an approved copy of the v3 corpus is available, verify the downloaded archive against the checksum shown to the authorized Zenodo account, then unpack it. Set the two paths below to the actual local locations. The corpus directory must contain audios/ and metadata/. The index command needs only filenames and metadata. Training produces a private frozen bundle. Evaluation consumes that bundle and refuses to overwrite a completed evaluation.

~~~sh
NEUROVOZ_CORPUS="/path/to/approved/unpacked/NeuroVoz-v3"
NEUROVOZ_RUN="/path/to/private/neurovoz-screening-v1"
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m screening.workflow index --corpus "$NEUROVOZ_CORPUS" --work "$NEUROVOZ_RUN"
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m screening.workflow train --corpus "$NEUROVOZ_CORPUS" --work "$NEUROVOZ_RUN"
env -u PHASE8_UNLOCK .venv-phase9/bin/python -m screening.workflow evaluate --corpus "$NEUROVOZ_CORPUS" --work "$NEUROVOZ_RUN"
~~~

The index directory contains recording_manifest.csv, participant_roster.csv and split_manifest.csv. The freeze directory contains estimators.joblib, freeze.json, CV assignments, candidate scores, extraction outcomes and development counts. The evaluation directory contains the corresponding test counts and exclusions, per-recording and participant scores, metrics.csv, demo_gate.json, checksums and model_card.md. The access-blocked run generated no corpus-derived files in any of these directories.

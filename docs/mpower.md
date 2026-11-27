# mPower voice benchmark on the Mac

This study asks whether a sustained phonation carries information about a participant’s self-reported professional Parkinson’s diagnosis, how well a single clip works relative to averaging repeats, and how stable those readings are across recording days. It is an offline benchmark. Live app screening and the frozen UCI study are independent.

## Source and linkage

The public Synapse schemas identify the following fields. The API permission receipt contains names, types and download flags without participant records. Approval for NeuroVoz is a separate process. Use the mPower researcher access procedure and check instrument-specific requirements for the survey. The original study requested steady phonation for up to 10 seconds, with a separate 5-second countdown recording. [Researcher portal](https://www.synapse.org/Synapse:syn4993293) · [Access instructions](https://www.synapse.org/Synapse:syn4993293/wiki/247860) · [Original study](https://doi.org/10.1038/sdata.2016.11)

| Table | Fields and use |
| --- | --- |
| [Voice Activity](https://www.synapse.org/Synapse:syn5511444) | Join on healthCode. recordId identifies the activity. createdOn is the activity record timestamp and serves as a proxy for recording time. audio_audio.m4a identifies the phonation file handle. audio_countdown.m4a is excluded. medTimepoint supplies self-reported medication timing. |
| [Demographics](https://www.synapse.org/Synapse:syn5511429) | professional-diagnosis is a Boolean self-report of a professional diagnosis. Explicit false defines the comparison group. Consistent known answers survive skipped answers. Conflicting positive and negative answers or entirely unknown labels exclude the person. Keep unmatched voice records in audit totals. Age and gender are used only in the demographic comparator. |
| [MDS-UPDRS Survey](https://www.synapse.org/Synapse:syn65877491) | The named current table replaces the deprecated syn5511432. Audit administered item columns, valid 0–4 responses, date range, repeated dates and overlap with usable voice. These are self-reported survey items. |

Use UTC calendar dates from createdOn, accepting Synapse epoch milliseconds and ISO timestamps. UTC dates can differ from local recording days. Conflicting record IDs and missing event IDs are excluded before counting unique events. Extra copies of the same record go into the audit. Candidate counts include linked events with missing files, dates and repeated handles. Exclude shared handles, keep one copy of each person’s repeated handle and decoded sound. Identical usable audio attributed to multiple people stops the benchmark for provenance review. Median contributions include zeros among candidates.

## Analysis decisions

- Use every eligible candidate without subsampling. Shuffle sorted unique people within label with seed 42. Allocate 60/10/30 by largest remainder, retaining at least one speaker per class in every split where possible. All repeats stay in one partition.
- The pilot opens up to three training files. Compare returned handles with the indexed voice records. Decode only the phonation stream, preserving native channel order, sample rate and decoded amplitudes. PyAV decodes non-WAV audio into normalized native PCM. Double-precision WAV encoding is verified by an exact samplewise readback before invoking the app. Already-compressed AAC has prior encoding loss. The app applies its existing mono mix, duration, clipping, signal, continuous voicing, vowel and segment rules. Copy all eleven registered inputs directly from screening.features. Unavailable features cause an abstention.
- Checkpoint completed batches in private SQLite. Interrupted batches rerun. Input schemas, metadata hashes, extraction code and software versions bind each run. Confirm a successful pilot before bulk work. A sampling cap is unnecessary for the small fixture.
- Fit the prior dummy and standardized L2 logistic regressions using training data. Each person contributes total fit weight one. Acoustic predictors contain no demographics or medication information. For the age/sex comparator use one row per person, median plausible survey age across entries, a training-median age fill plus missing flag, and male/female indicators with unknown as the reference. Use the same usable cohort for all models.
- For the logistic models, select C from 0.01, 0.1, 1 and 10 and a log-odds threshold from 0, −0.5, +0.5, −1 and +1 on validation participant balanced accuracy. Break ties by the first listed C and threshold. Fit on train only. Average signed clip scores for the participant decision. Freeze estimators, input hashes, chosen settings and aggregation before extracting or scoring test.
- At recording level a person’s clip weights sum to one. At participant level each person contributes one averaged decision. Report threshold metrics, confusion in speaker equivalents and raw counts, and weighted rank ROC AUC with half credit for tied scores. Bootstrap people within each true class 2,000 times using seed 42. Carry all repeats together. Suppress intervals with fewer than two usable speakers in either group. Show paired balanced-accuracy gains over both references.
- On test participants, average within each UTC day. Compute the within-person sample SD per feature and acoustic score, and the fraction of adjacent observed days with a changed decision. Summarize these participant summaries with equal weight. Medication timings are descriptive. The feasibility audit requires valid responses to all ten administered Part II items on a visit. Count distinct dates, same-day voice overlap and pairs closest to +28 within 24–32 days inclusive, preferring the earlier tie. No progression model or clinician motor-score total is constructed.

## Commands

Create a separate Python 3.12 environment. Use private locations outside the checkout for downloads, caches, intermediate predictions, split manifest and fitted models. Selective sharing should use aggregate outputs under the approved study terms. The following commands assume the new environment is active and PHASE8_UNLOCK is unset.

~~~sh
python3.12 -m venv ~/.local/share/neurovox/mpower-env
source ~/.local/share/neurovox/mpower-env/bin/activate
pip install -r requirements-mpower.txt
unset PHASE8_UNLOCK
python -m mpower.source
python -m mpower.workflow fetch --source "$MPOWER_SOURCE"
python -m mpower.workflow index --source "$MPOWER_SOURCE" --work "$MPOWER_RUN"
python -m mpower.workflow pilot --source "$MPOWER_SOURCE" --work "$MPOWER_RUN"
python -m mpower.workflow train --source "$MPOWER_SOURCE" --work "$MPOWER_RUN" --batch-size 32
python -m mpower.workflow evaluate --source "$MPOWER_SOURCE" --work "$MPOWER_RUN" --batch-size 32
~~~

Set MPOWER_SOURCE and MPOWER_RUN to distinct private directories. Synapse login uses its local credential chain. Fetch exports only mapped metadata and skips the optional survey when permission is unavailable. Bulk audio download uses ROW_ID with a verification of recordId and file handle per batch. A genuine access or transport exception stops the run. Repeat the same stage to resume. For authorized local exports, skip fetch and provide voice.csv and demographics.csv with the named schema, optional mds.csv, and file_map.csv with audio_audio.m4a and path. Relative file paths resolve against the export directory. No network connection is needed in local-export mode. A completed evaluation is write-once.

For the synthetic run choose fresh private paths and generate the input first. Run the same index, pilot, train and evaluate commands as above.

~~~sh
python -m mpower.fixture "$MPOWER_SOURCE"
python -m unittest -v mpower.test_benchmark
~~~

The private work directory contains index/split_manifest.csv, features.sqlite, freeze/models.joblib, frozen settings and selection log, private predictions and evaluation/aggregate. The aggregate directory contains a report, model card, schema, audit, cohort and eligibility tables, recording-days, quality and score-variation figures, repeatability, survey feasibility, model comparisons and verification. No fitted model is enabled in Streamlit.

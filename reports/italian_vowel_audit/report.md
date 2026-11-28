# Training VA2 vowel-quality audit

The original WAV entry point reproduced all 27 saved decisions, with 7/14 PD and 1/13 older control takes accepted. All 19 other takes reached segment selection and were rejected during sustained-vowel verification. Whether a different segment was usable or the existing segment should have passed requires the human listening review.

The replay verified the frozen split, manifest, training CSV, protocol, amendment, extractor, vowel model, engine settings and original WAV hashes. Each accessed recording was an eligible first-visit VA2 on the training split. Rejection messages matched person by person, and accepted segment boundaries matched to the sample. A second pass recorded the exact start and end supplied to the real vowel predicate. The code computes short-circuited predicates and later acoustic measurements separately. The private rule table records each threshold, unit, execution status and numerical comparison. A first failure identifies execution order; multiple predicates can fail for the same take.

## Review on the Mac

Open the listening page from Terminal:

```sh
open "$HOME/.local/share/neurovox/italian/blinded_va2_v1/review/index.html"
```

Review all 27 recordings in the order shown. Answer the three questions independently, record approximate full-recording times where a usable portion was missed, and add a short reason. Reopen the same file in the same browser profile to resume. **Export review CSV** keeps one row per ID. The blank CSV in the packet is also suitable for a manual review in Numbers. The crosswalk, diagnostic trace and analysis outputs are outside the reviewer folder.

The packet contains 54 losslessly rewrapped mono PCM WAVs with fresh headers. Full and segment samples were compared exactly with the original and its selected slice. A disposable Chrome profile exercised playback for all 54, rendered 27 plots, exported the blank 27-row CSV and verified note persistence. Reviewer-facing file checks covered the allowed asset names, source identifiers and WAV metadata. All ratings await a human reviewer.

## Resume the audit after review

From the project checkout, with the completed export saved as `~/Downloads/vowel-review.csv`:

```sh
env -u PHASE8_UNLOCK "$HOME/.local/share/neurovox/short-voice/env/bin/python" -m italian_validation.vowel_audit compare "$HOME/Downloads/vowel-review.csv"
```

The command checks completeness, IDs and marked intervals, then locks the submitted bytes in `locked_review.csv` and records their SHA-256. It joins to the crosswalk only after locking. The private `review_comparison.json` contains counts, denominators and first-failure reasons overall and by group. Distinguish adequacy for pulse measurement (C) from a usable sustained /a/ in the selected segment (A, B and C together). Review the marked intervals and uncertain cases before proposing a change. Any candidate change needs a frozen comparison with the current gate on fresh independently rated speakers, including adequate and inadequate takes, with false rejection and false acceptance reported separately.

To repeat verification without opening a held-out recording:

```sh
env -u PHASE8_UNLOCK "$HOME/.local/share/neurovox/short-voice/env/bin/python" -m italian_validation.vowel_audit verify
.venv-phase9/bin/python -m italian_validation.verify_vowel_packet
```

The private run root is `~/.local/share/neurovox/italian/blinded_va2_v1/`. It contains `rules.csv`, `vowel_frames.csv.gz`, `crosswalk.csv` and integrity hashes. The review workflow has no patient-facing screening entry point.

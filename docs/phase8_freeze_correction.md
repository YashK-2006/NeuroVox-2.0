# Phase 8 pre-access freeze correction

The first launch at pre-test-freeze (da1e4dc) exited inside the Phase 7 training input verifier. That verifier treats additions anywhere in models/ as changes to earlier artifacts. It saw the new Phase 8 baseline parameter record after that file became tracked. The process exited before the exclusive start directory existed and before setting the holdout unlock or calling either holdout loader.

Keep the first freeze in Git. Move the exact training_state.json bytes from models/phase_08/ to phase8/ and update the runner path and freeze identity. The operative runner and inputs are registered at pre-test-freeze-v2, a direct child of the first freeze. The statistical registration, all fitted parameters, widths, comparators and reporting code retain the first freeze's contents. Verify both the baseline record and statistical registration against their first-freeze Git blobs before the final read.

[Original statistical registration](phase8_protocol.md)

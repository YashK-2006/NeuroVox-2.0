| Model | Real speakers scored/enrolled | Sensitivity | Specificity | Balanced accuracy [95% CI] | Coverage |
|---|---|---|---|---|---|
| A · real only | Unknown | Unmeasured | Unmeasured | Unmeasured | Unknown |
| C · real + BigVSAN | Unknown | Unmeasured | Unmeasured | Unmeasured | Unknown |

**External accuracy unmeasured.** The live Synapse schema and permission check completed. Voice Activity syn5511444 and Demographics Survey syn5511429 expose their schemas but the available session lacks download permission. Local searches located only the synthetic fixture. Enrollment, retrieval failures, abstentions, paired gains and losses, uncertainty and repeatability await real input.

The original A and C pipelines replayed all 24 frozen Figshare test decisions exactly. Both classified 13 correctly and agreed on every decision. Maximum absolute score discrepancy was below 1.2e-16. This check establishes reproducibility. The input participant labels for the future mPower evaluation are self-reports of a professional diagnosis.

Place approved voice.csv and demographics.csv under ~/.local/share/neurovox/mpower-authorized. Supply file_map.csv with audio_audio.m4a (file handle) and path to the authorized phonation payload. Relative paths resolve from the export directory. Alternatively supply ROW_ID in voice.csv and an authenticated Synapse session with file access. From the repository root run:

```sh
~/.local/share/neurovox/mpower-env/bin/python -m mpower.bigvsan_external --source "$HOME/.local/share/neurovox/mpower-authorized"
```

The command rechecks the pinned original pipelines and Figshare scores, freezes one attempt per UTC day before retrieval, and writes participant-level outputs under ~/.local/share/neurovox/mpower-bigvsan-v1. Only aggregate outputs enter reports/mpower_bigvsan. access.json, replay.json and protocol.md document the completed checks and the frozen evaluation.

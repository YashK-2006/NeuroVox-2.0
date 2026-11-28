# Running the frozen Italian external validation

Use the existing Python 3.12 short-voice environment and its pinned dependencies. The runner requires the original private PC-GITA model bundle, freeze and inventory, and the two Figshare source archives used by the earlier experiment. The complete mirror ZIP downloads to private storage if absent. The archived recording names may contain personal information. Only aggregate results go into Git.

~~~sh
PY="$HOME/.local/share/neurovox/short-voice/env/bin/python"
env -u PHASE8_UNLOCK "$PY" -m italian_validation.run prepare
env -u PHASE8_UNLOCK "$PY" -m italian_validation.run evaluate
env -u PHASE8_UNLOCK "$PY" -m italian_validation.run verify
~~~

Preparation validates the frozen bundle before deserialization and checks runtime versions. It writes the cohort, acoustic features and the signed-off protocol/code hashes before scoring. Evaluation persists a single batch of decisions under an exclusive process lock. Calling it again uses the saved decisions. Use `report` to regenerate aggregate products from those same decisions.

| Output | Location |
|---|---|
| Complete downloaded mirror ZIP | `~/.local/share/neurovox/italian/source/italian.zip` |
| Private participant/visit roster, take-level manifest, measurements | `~/.local/share/neurovox/italian/prepared/` |
| Private frozen decisions and one-time scoring receipt | `~/.local/share/neurovox/italian/scored/` |
| Public report, aggregate tables, plot and verification | [reports/italian_validation](../reports/italian_validation/) |

The original [IEEE DataPort release](https://doi.org/10.21227/aw6b-tg17) lists the ZIP “Italian Parkinson's Voice and speech” (565.44 MB). [The mirror revision](https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/tree/26008aa5918bf294bb3bd3fd4095ba69f01d4178/italian_parkinson) supplies an immutable checksum. A publisher-supplied filename or rounded size alone cannot establish byte identity. The workflow retains the provenance distinction in its registration and report.

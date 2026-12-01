# NeuroVox datasets

Save each new dataset under `datsets/<source-name>/` in the project root. Keep its source metadata beside the recordings. Once every ZIP member has been verified against its extracted copy, the ZIP can be removed. Dataset contents here are local and excluded from Git.

| Folder | Contents |
|---|---|
| `NeuroVoz/` | Extracted Castilian Spanish NeuroVoz corpus (2,976 WAVs, metadata, GRBAS, transcriptions, audio_features; Mendes-Laureano et al., *Sci. Data* 2024; Zenodo `10.5281/zenodo.10777657` / `13647600`, CC BY-NC-ND 4.0). Audited in [DATA_AUDIT.md](../docs/neurovoz/DATA_AUDIT.md). |
| `watch-pd/` | WATCH-PD source metadata and reserved location for an authorized longitudinal release. See the [motor-progression feasibility report](../reports/observed_motor/report.md). |
| `italian/` | Complete extracted Italian Parkinson’s Voice and Speech dataset and source metadata |
| `pc-gita/` | Extracted Zenodo 17753641 source tree, including the recordings from its three nested archives |
| `figshare-and-bigvsan/` | Extracted Figshare Parkinson’s WAVs in `PD_AH/`, the control WAV archive, demographics, source metadata and both BigVSAN generated archives |
| `uci-parkinsons-174/` | Oxford detection dataset, original archive, root classification CSV, dictionary and checksum metadata. [Experiment](../docs/uci174_protocol.md) |

| `uci-telemonitoring/` | The `raw/` link opens the frozen UCI 189 dataset, names and provenance under `data/raw/` |
| `ah-phonation-classification/` | VocalSet, Saarbrücken and Hotdesk inputs used to train or verify the sustained “ah” classifier |
| `vocalset/`, `saarbruecken-vowels/`, `hotdesk-vowels/` | Compatibility links into `ah-phonation-classification/` that preserve paths recorded by frozen experiments |
| `mpower-synthetic-fixture/` | Generated test input for the mPower software benchmark. The original private fixture is retained for historical runs that check its absolute source path |

For a fresh run of the frozen PC-GITA inventory, restore the original repository ZIP, set `SHORTVOICE_ZIP` to its path, and extract the three nested ZIPs to their original locations under `pc-gita/`. The frozen Figshare ingestion and Italian preparation also read original ZIPs and may require restoring them. Saved models and reports remain available in their existing locations. [PC-GITA snapshot](https://zenodo.org/records/17753641) · [Figshare release](https://doi.org/10.6084/m9.figshare.23849127) · [Italian release](https://doi.org/10.21227/aw6b-tg17)

The real mPower corpus has not been acquired for this project. NeuroVoz is present locally under `datsets/NeuroVoz/` for private research screening analysis only (not redistributed or committed).

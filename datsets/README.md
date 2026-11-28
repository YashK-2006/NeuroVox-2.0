# NeuroVox datasets

Save each new dataset under `datsets/<source-name>/` in the project root. Put the downloaded archive, its source metadata and any extracted recordings together. Use this location when configuring a new download or extraction. Dataset contents here are local and excluded from Git.

| Folder | Contents |
|---|---|
| `italian/` | Complete Italian Parkinson’s Voice and Speech ZIP (`italian.zip`) and the extracted cohort folders |
| `pc-gita/` | Zenodo 17753641 repository ZIP and its extracted source tree, including the original PC-GITA sustained vowels |
| `figshare-and-bigvsan/` | Figshare 23849127 control and PD WAV archives, demographics and metadata; the two separately released BigVSAN generated archives |
| `uci-telemonitoring/` | Official UCI 189 ZIP. The `raw/` link opens the tracked, frozen dataset, names and provenance under `data/raw/` |
| `vocalset/` | Local VocalSet recordings used to build and check the sustained-vowel gate |
| `saarbruecken-vowels/` | Saarbrücken vowel subsets for training, development and independent checks |
| `hotdesk-vowels/` | Local vowel reference WAVs from Zenodo 7098345 and release metadata |
| `mpower-synthetic-fixture/` | Generated test input for the mPower software benchmark. The original private fixture is retained for historical runs that check its absolute source path |

The previous Italian, PC-GITA and augmentation source paths on this Mac resolve to this collection. Trained models and experiment results retain their recorded locations. The real mPower and NeuroVoz corpora have not been acquired for this project.

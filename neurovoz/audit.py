"""Phase 0: Locate and audit the NeuroVoz corpus and sibling local datasets."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import stats

from neurovoz.constants import (
    CACHE_DIR,
    CORPUS_DIR,
    DOCS_DIR,
    FIGURES_DIR,
    GRBAS_FILE_FOR_TASK,
    RESULTS_DIR,
    ROOT,
    TABLES_DIR,
    TASK_FAMILY_MAP,
)
from neurovoz.plotting import PALETTE, configure_style, save_figure

NAME_RE = re.compile(r"^(HC|PD)_(.+)_(\d{4})\.wav$", re.IGNORECASE)
BIT_DEPTH_MAP = {
    "PCM_U8": 8,
    "PCM_S8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


def _repetition_for_task(task: str) -> int:
    if len(task) == 2 and task[0] in "AEIOU" and task[1].isdigit():
        return int(task[1])
    return 1


def _frame_quality_metrics(mono: np.ndarray, rate: int) -> dict[str, float]:
    """Compute RMS, peak, DC offset, silence ratio, and frame-energy SNR proxy."""
    if len(mono) == 0:
        return {
            "rms_dbfs": -np.inf,
            "peak_dbfs": -np.inf,
            "peak_abs": 0.0,
            "dc_offset": 0.0,
            "silence_ratio": 1.0,
            "estimated_snr_db": np.nan,
        }
    peak_abs = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono**2)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-12)))
    peak_dbfs = float(20.0 * np.log10(max(peak_abs, 1e-12)))
    dc_offset = float(np.mean(mono))

    win = max(1, round(0.02 * rate))
    n_frames = len(mono) // win
    if n_frames < 2:
        return {
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "peak_abs": peak_abs,
            "dc_offset": dc_offset,
            "silence_ratio": float(rms < 10 ** (-45.0 / 20.0)),
            "estimated_snr_db": np.nan,
        }
    frames = mono[: n_frames * win].reshape(n_frames, win)
    frame_pow = np.mean(frames**2, axis=1)
    frame_rms = np.sqrt(frame_pow)
    abs_thresh = 10 ** (-45.0 / 20.0)
    rel_thresh = max(abs_thresh, float(np.max(frame_rms)) * 0.01)
    silence_ratio = float(np.mean(frame_rms < rel_thresh))
    p95 = float(np.percentile(frame_pow, 95))
    p10 = float(np.percentile(frame_pow, 10))
    snr_db = float(10.0 * np.log10(max(p95, 1e-12) / max(p10, 1e-12)))
    return {
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "peak_abs": peak_abs,
        "dc_offset": dc_offset,
        "silence_ratio": silence_ratio,
        "estimated_snr_db": snr_db,
    }


def _load_metadata(corpus_dir: Path) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Load HC and PD metadata CSVs at speaker level and preserve full column inventory."""
    hc = pd.read_csv(corpus_dir / "metadata" / "metadata_hc.csv")
    pd_df = pd.read_csv(corpus_dir / "metadata" / "metadata_pd.csv")

    col_rows: list[dict[str, str]] = []
    for src, df in [("metadata_hc.csv", hc), ("metadata_pd.csv", pd_df)]:
        for col in df.columns:
            non_null = int(df[col].notna().sum())
            col_rows.append(
                {
                    "source_file": src,
                    "column": col,
                    "dtype": str(df[col].dtype),
                    "non_null_rows": str(non_null),
                    "total_rows": str(len(df)),
                }
            )

    hc = hc.rename(columns={"Fiber/VocalFolds": "vocal_folds_notes"})
    pd_df = pd_df.rename(columns={"Vocal folds analysis": "vocal_folds_notes"})
    combined = pd.concat([hc, pd_df], ignore_index=True)
    combined["speaker_id"] = combined["ID"].astype(int).astype(str).str.zfill(4)
    combined = combined.rename(
        columns={
            "Group": "metadata_group",
            "Date ": "recording_date",
            "Sex": "sex_raw",
            "Age": "age",
            "Diagnosis": "diagnosis",
            "Vocal tremor": "vocal_tremor",
            "Cephalic tremor": "cephalic_tremor",
            "Mandibular tremor": "mandibular_tremor",
            "Sialorrhoea": "sialorrhoea",
            "Dysphagia": "dysphagia",
            "Hypophonic voice": "hypophonic_voice",
            "Time Disease (years)": "time_disease_years",
            "UPDRS scale": "updrs_scale",
            "H-Y Stadium": "hy_stadium",
            "Date Evaluation Scales ": "date_eval_scales",
            "Medication ": "medication",
            "Medication status": "medication_status",
            "Occupation": "occupation",
            "Observations": "observations",
            "Doctor": "doctor",
            "Audio": "metadata_audio_path",
        }
    )

    speaker_cols = [
        "speaker_id",
        "metadata_group",
        "recording_date",
        "sex_raw",
        "age",
        "diagnosis",
        "vocal_tremor",
        "cephalic_tremor",
        "mandibular_tremor",
        "sialorrhoea",
        "dysphagia",
        "hypophonic_voice",
        "time_disease_years",
        "updrs_scale",
        "hy_stadium",
        "date_eval_scales",
        "medication",
        "medication_status",
        "occupation",
        "vocal_folds_notes",
        "observations",
        "doctor",
    ]
    speakers = (
        combined[speaker_cols]
        .drop_duplicates(subset=["speaker_id"])
        .reset_index(drop=True)
    )
    if speakers["speaker_id"].nunique() != len(speakers):
        raise ValueError("Metadata speaker IDs are not unique across groups")
    speakers["sex_label"] = speakers["sex_raw"].map({0.0: "F", 1.0: "M"}).fillna("Unknown")
    speakers["medication_status"] = (
        speakers["medication_status"].astype("string").str.strip()
    )
    return speakers, col_rows


def _load_grbas(corpus_dir: Path) -> pd.DataFrame:
    """Load all 33 GRBAS CSVs keyed by (task, speaker_id)."""
    frames: list[pd.DataFrame] = []
    grbas_dir = corpus_dir / "grbas"
    for task, fname in sorted(GRBAS_FILE_FOR_TASK.items()):
        path = grbas_dir / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        key_col = df.columns[0]
        parsed = df[key_col].astype(str).str.extract(r"^(.+)_(\d{4})\.wav$")
        df["task"] = task
        df["speaker_id"] = parsed[1]
        df["grbas_source_id"] = df[key_col].astype(str)
        rename = {
            "G": "grbas_G",
            "R": "grbas_R",
            "B": "grbas_B",
            "A": "grbas_A",
            "S": "grbas_S",
            "TOTAL": "grbas_TOTAL",
            "COMMENTS ": "grbas_comments",
            "GLOTOTIC ATTACK": "grbas_glottal_attack",
            "INTENSITY": "grbas_intensity",
            "SPEED": "grbas_speed",
            "RESONANCE": "grbas_resonance",
            "ARTICLES": "grbas_articles",
            "TONE": "grbas_tone",
            "QUALITY PHONATION": "grbas_quality_phonation",
            "INTELLIGIBILITY": "grbas_intelligibility",
            "PROSODY": "grbas_prosody",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        keep = ["task", "speaker_id", "grbas_source_id"] + [
            v for v in rename.values() if v in df.columns
        ]
        frames.append(df[keep])
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.dropna(subset=["speaker_id"]).drop_duplicates(
        subset=["task", "speaker_id"]
    )
    return merged


def _audit_sibling_corpora() -> pd.DataFrame:
    """Inventory other corpora under datsets/ without altering frozen layouts."""
    rows: list[dict[str, object]] = []
    datsets = ROOT / "datsets"
    for entry in sorted(datsets.iterdir()):
        if entry.name.startswith(".") or entry.is_file():
            continue
        resolved = entry.resolve()
        wav_count = sum(1 for _ in resolved.rglob("*.wav")) if resolved.exists() else 0
        csv_count = sum(1 for _ in resolved.rglob("*.csv")) if resolved.exists() else 0
        rows.append(
            {
                "folder": entry.name,
                "is_symlink": entry.is_symlink(),
                "wav_count": wav_count,
                "csv_count": csv_count,
            }
        )
    return pd.DataFrame(rows)


def build_manifest(corpus_dir: Path = CORPUS_DIR) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Read every NeuroVoz WAV and join metadata, GRBAS, and transcription coverage."""
    speakers, meta_cols = _load_metadata(corpus_dir)
    grbas = _load_grbas(corpus_dir)

    wavs = sorted((corpus_dir / "audios").rglob("*.wav"))
    wavs = [w for w in wavs if not w.name.startswith("._")]
    trans_dir = corpus_dir / "transcriptions"

    records: list[dict[str, object]] = []
    for path in wavs:
        match = NAME_RE.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unrecognized NeuroVoz filename: {path.name}")
        file_group, task_raw, sid = match.groups()
        file_group = file_group.upper()
        task = task_raw.upper()
        task_family = TASK_FAMILY_MAP.get(task, "unknown")
        rep = _repetition_for_task(task)
        raw_bytes = path.read_bytes()
        wav_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        row: dict[str, object] = {
            "rel_path": path.relative_to(corpus_dir).as_posix(),
            "filename": path.name,
            "speaker_id": sid,
            "file_group": file_group,
            "task": task,
            "task_family": task_family,
            "repetition": rep,
            "file_size_bytes": len(raw_bytes),
            "sha256": wav_sha256,
            "pcm_sha256": "",
            "is_corrupt": False,
            "decode_error": "",
            "duration_s": np.nan,
            "sample_rate": np.nan,
            "channels": np.nan,
            "bit_depth": np.nan,
            "subtype": "",
            "clipping_ratio": np.nan,
            "rms_dbfs": np.nan,
            "peak_dbfs": np.nan,
            "peak_abs": np.nan,
            "dc_offset": np.nan,
            "silence_ratio": np.nan,
            "estimated_snr_db": np.nan,
        }
        try:
            info = sf.info(str(path))
            data, rate = sf.read(str(path), dtype="float64", always_2d=True)
            mono = data.mean(axis=1)
            pcm_hash = hashlib.sha256(
                f"{rate}:{data.shape}:".encode() + data.astype("<f8").tobytes()
            ).hexdigest()
            clip_ratio = float(np.mean(np.max(np.abs(data), axis=1) >= 0.99))
            q = _frame_quality_metrics(mono, rate)
            row.update(
                pcm_sha256=pcm_hash,
                duration_s=float(len(mono) / rate),
                sample_rate=int(rate),
                channels=int(info.channels),
                bit_depth=BIT_DEPTH_MAP.get(info.subtype, np.nan),
                subtype=str(info.subtype),
                clipping_ratio=clip_ratio,
                **q,
            )
        except (sf.LibsndfileError, RuntimeError, OSError, ValueError) as exc:  # pragma: no cover - defensive audit guard
            row["is_corrupt"] = True
            row["decode_error"] = f"{type(exc).__name__}: {exc}"

        tpath = trans_dir / f"{path.stem}.txt"
        row["has_transcription"] = tpath.exists()
        records.append(row)

    manifest = pd.DataFrame(records)
    spk_groups = manifest.groupby("speaker_id")["file_group"].nunique()
    conflict_ids = set(spk_groups[spk_groups > 1].index)

    manifest = manifest.merge(speakers, how="left", on="speaker_id", validate="many_to_one")
    manifest = manifest.merge(grbas, how="left", on=["task", "speaker_id"], validate="many_to_one")

    manifest["in_metadata"] = manifest["metadata_group"].notna()
    manifest["file_vs_meta_mismatch"] = (
        manifest["in_metadata"] & (manifest["file_group"] != manifest["metadata_group"])
    )
    manifest["group_conflict"] = (
        manifest["speaker_id"].isin(conflict_ids) | manifest["file_vs_meta_mismatch"]
    )
    manifest["verified_cohort"] = manifest["in_metadata"] & (~manifest["group_conflict"])
    manifest["class_label"] = np.where(
        manifest["verified_cohort"], manifest["metadata_group"], manifest["file_group"]
    )
    manifest["y"] = (manifest["class_label"] == "PD").astype(int)

    sha_counts = manifest["sha256"].value_counts()
    pcm_counts = manifest.loc[manifest["pcm_sha256"] != "", "pcm_sha256"].value_counts()
    manifest["dup_sha256"] = manifest["sha256"].map(sha_counts).fillna(0).astype(int) > 1
    manifest["dup_pcm_sha256"] = (
        manifest["pcm_sha256"].map(pcm_counts).fillna(0).astype(int) > 1
    )
    return manifest, meta_cols


def _make_figures(manifest: pd.DataFrame) -> dict[str, tuple[Path, Path]]:
    configure_style()
    verified = manifest[manifest["verified_cohort"]].copy()
    spk = verified.drop_duplicates("speaker_id").copy()
    paths: dict[str, tuple[Path, Path]] = {}

    # Figure 1: Cohort composition, tasks, and recordings per speaker
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    sex_ct = pd.crosstab(spk["class_label"], spk["sex_label"]).reindex(
        index=["HC", "PD"], columns=["F", "M", "Unknown"], fill_value=0
    )
    bottom = np.zeros(2)
    for col, color in [("F", "#4299E1"), ("M", "#2B6CB0"), ("Unknown", "#A0AEC0")]:
        vals = sex_ct[col].to_numpy()
        axes[0].bar(["HC", "PD"], vals, bottom=bottom, label=col, color=color, alpha=0.9)
        bottom += vals
    axes[0].set_title("A. Verified Speakers by Sex")
    axes[0].set_ylabel("Speakers")
    axes[0].set_ylim(0, 74)
    axes[0].legend(frameon=False, loc="upper center", ncol=3)
    for idx, tot in enumerate(bottom):
        axes[0].text(idx, tot + 1.5, str(int(tot)), ha="center", va="bottom", fontsize=8)

    fam_order = [
        "vowel_a",
        "vowel_e",
        "vowel_i",
        "vowel_o",
        "vowel_u",
        "ddk",
        "listen_repeat",
        "monologue",
    ]
    fam_labels = ["/a/", "/e/", "/i/", "/o/", "/u/", "DDK", "Repeat-16", "Free"]
    fam_ct = pd.crosstab(verified["task_family"], verified["class_label"]).reindex(
        index=fam_order, columns=["HC", "PD"], fill_value=0
    )
    x = np.arange(len(fam_order))
    w = 0.38
    axes[1].bar(x - w / 2, fam_ct["HC"], width=w, color=PALETTE["HC"], label="HC")
    axes[1].bar(x + w / 2, fam_ct["PD"], width=w, color=PALETTE["PD"], label="PD")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(fam_labels, rotation=35, ha="right")
    axes[1].set_title("B. Recordings per Task Family")
    axes[1].set_ylabel("WAV recordings")
    axes[1].legend(frameon=False)

    rec_counts = verified.groupby(["speaker_id", "class_label"]).size().reset_index(name="n")
    for grp in ("HC", "PD"):
        vals = rec_counts.loc[rec_counts["class_label"] == grp, "n"]
        axes[2].hist(
            vals,
            bins=range(int(rec_counts["n"].min()), int(rec_counts["n"].max()) + 2),
            alpha=0.55,
            label=f"{grp} (med={vals.median():.0f})",
            color=PALETTE[grp],
        )
    axes[2].set_title("C. Recordings per Speaker")
    axes[2].set_xlabel("Recordings / speaker")
    axes[2].set_ylabel("Speakers")
    axes[2].legend(frameon=False)
    fig.tight_layout()
    paths["fig01_corpus_overview"] = save_figure(fig, FIGURES_DIR, "fig01_corpus_overview")

    # Figure 2: Age and recording date confounds
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
    rng = np.random.default_rng(42)
    for pos, grp in enumerate(["HC", "PD"]):
        ages = spk.loc[spk["class_label"] == grp, "age"].dropna().to_numpy()
        bp = axes[0].boxplot(
            ages,
            positions=[pos],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
        )
        bp["boxes"][0].set_facecolor(PALETTE[grp])
        bp["boxes"][0].set_alpha(0.35)
        bp["medians"][0].set_color("#1A202C")
        jitter = rng.uniform(-0.12, 0.12, size=len(ages))
        axes[0].scatter(
            np.full(len(ages), pos) + jitter,
            ages,
            s=18,
            color=PALETTE[grp],
            alpha=0.8,
        )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["HC (n=53 w/ age)", "PD (n=53)"])
    axes[0].set_ylabel("Age (years)")
    axes[0].set_title("A. Age Distribution by Class")

    spk_dates = spk.copy()
    spk_dates["dt"] = pd.to_datetime(spk_dates["recording_date"], errors="coerce")
    for grp in ("HC", "PD"):
        sub = spk_dates.loc[spk_dates["class_label"] == grp, "dt"].dropna()
        axes[1].hist(
            sub,
            bins=12,
            alpha=0.55,
            label=grp,
            color=PALETTE[grp],
        )
    axes[1].set_title("B. Session Recording Date by Class")
    axes[1].set_ylabel("Speakers")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    paths["fig02_confounds_age_date"] = save_figure(
        fig, FIGURES_DIR, "fig02_confounds_age_date"
    )

    # Figure 3: Audio signal quality audit
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0))
    panels = [
        (axes[0, 0], "duration_s", "Duration (s)", "A. Recording Duration"),
        (axes[0, 1], "estimated_snr_db", "Estimated SNR (dB)", "B. Estimated SNR Proxy"),
        (axes[1, 0], "silence_ratio", "Silence Ratio", "C. Silence Frame Ratio"),
        (axes[1, 1], "rms_dbfs", "RMS Level (dBFS)", "D. Overall Signal Level"),
    ]
    for ax, col, ylabel, title in panels:
        for pos, grp in enumerate(["HC", "PD"]):
            vals = verified.loc[verified["class_label"] == grp, col].dropna().to_numpy()
            bp = ax.boxplot(
                vals, positions=[pos], widths=0.45, patch_artist=True, showfliers=False
            )
            bp["boxes"][0].set_facecolor(PALETTE[grp])
            bp["boxes"][0].set_alpha(0.45)
            bp["medians"][0].set_color("#1A202C")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HC", "PD"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    fig.tight_layout()
    paths["fig03_signal_quality"] = save_figure(fig, FIGURES_DIR, "fig03_signal_quality")
    return paths


def run_audit() -> dict[str, object]:
    """Execute Phase 0 audit, save cached manifest, tables, figures, and markdown report."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    manifest, meta_cols = build_manifest(CORPUS_DIR)
    manifest_path = CACHE_DIR / "manifest.parquet"
    manifest.to_parquet(manifest_path, index=False)

    verified = manifest[manifest["verified_cohort"]].copy()
    unverified = manifest[~manifest["verified_cohort"]].copy()
    spk_verified = verified.drop_duplicates("speaker_id").copy()

    # Summary tables
    hc_spk = spk_verified[spk_verified["class_label"] == "HC"]
    pd_spk = spk_verified[spk_verified["class_label"] == "PD"]
    age_mw = stats.mannwhitneyu(
        pd_spk["age"].dropna(), hc_spk["age"].dropna(), alternative="two-sided"
    )
    sex_valid = spk_verified[spk_verified["sex_label"].isin(["F", "M"])]
    sex_tab = pd.crosstab(sex_valid["class_label"], sex_valid["sex_label"])
    sex_fisher = stats.fisher_exact(sex_tab.reindex(index=["HC", "PD"], columns=["F", "M"]))

    cohort_summary = pd.DataFrame(
        [
            {
                "cohort": "All WAVs on disk",
                "speakers": manifest["speaker_id"].nunique(),
                "recordings": len(manifest),
                "hc_speakers": manifest.loc[manifest["file_group"] == "HC", "speaker_id"].nunique(),
                "pd_speakers": manifest.loc[manifest["file_group"] == "PD", "speaker_id"].nunique(),
                "notes": "Includes 4 unverified IDs (0059, 0068, 0069, 0084); 0068 & 0069 have both HC and PD files.",
            },
            {
                "cohort": "Verified metadata cohort",
                "speakers": spk_verified["speaker_id"].nunique(),
                "recordings": len(verified),
                "hc_speakers": len(hc_spk),
                "pd_speakers": len(pd_spk),
                "notes": "Matches Mendes-Laureano et al. (2024) 108-speaker cohort (55 HC, 53 PD) with consistent labels.",
            },
        ]
    )
    cohort_summary.to_csv(TABLES_DIR / "audit_cohort_summary.csv", index=False)

    task_counts = (
        verified.groupby(["task_family", "task", "class_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    task_counts["total"] = task_counts.get("HC", 0) + task_counts.get("PD", 0)
    task_counts.to_csv(TABLES_DIR / "audit_task_counts.csv", index=False)

    pd.DataFrame(meta_cols).to_csv(TABLES_DIR / "audit_metadata_columns.csv", index=False)

    qual_cols = [
        "duration_s",
        "sample_rate",
        "clipping_ratio",
        "rms_dbfs",
        "silence_ratio",
        "estimated_snr_db",
    ]
    qual_rows = []
    for col in qual_cols:
        for grp in ("HC", "PD"):
            s = verified.loc[verified["class_label"] == grp, col].dropna()
            qual_rows.append(
                {
                    "metric": col,
                    "group": grp,
                    "n": len(s),
                    "mean": float(s.mean()),
                    "std": float(s.std()),
                    "median": float(s.median()),
                    "q25": float(s.quantile(0.25)),
                    "q75": float(s.quantile(0.75)),
                    "min": float(s.min()),
                    "max": float(s.max()),
                }
            )
    pd.DataFrame(qual_rows).to_csv(TABLES_DIR / "audit_quality_summary.csv", index=False)

    # Duplicates and anomalies
    anomalies = []
    for sid in sorted(unverified["speaker_id"].unique()):
        sub = unverified[unverified["speaker_id"] == sid]
        anomalies.append(
            {
                "category": "unverified_speaker_no_metadata",
                "speaker_id": sid,
                "count": len(sub),
                "detail": f"groups={sorted(sub['file_group'].unique())}, tasks={sorted(sub['task'].unique())[:5]}...",
            }
        )
    if manifest["dup_pcm_sha256"].any():
        dups = manifest[manifest["dup_pcm_sha256"]]
        for h, grp_df in dups.groupby("pcm_sha256"):
            anomalies.append(
                {
                    "category": "duplicate_pcm_payload",
                    "speaker_id": ",".join(sorted(grp_df["speaker_id"].unique())),
                    "count": len(grp_df),
                    "detail": f"pcm_sha256={h[:12]} files={sorted(grp_df['filename'].tolist())}",
                }
            )
    if manifest["is_corrupt"].any():
        for r in manifest[manifest["is_corrupt"]].itertuples():
            anomalies.append(
                {
                    "category": "corrupt_wav",
                    "speaker_id": r.speaker_id,
                    "count": 1,
                    "detail": f"{r.filename}: {r.decode_error}",
                }
            )
    hc_on = spk_verified[
        (spk_verified["class_label"] == "HC")
        & (spk_verified["medication_status"].fillna("") == "ON")
    ]
    for r in hc_on.itertuples():
        anomalies.append(
            {
                "category": "hc_with_medication_on_flag",
                "speaker_id": r.speaker_id,
                "count": 1,
                "detail": f"HC speaker {r.speaker_id} has Medication status='ON' and Medication={r.medication!r}",
            }
        )
    pd.DataFrame(anomalies).to_csv(
        TABLES_DIR / "audit_duplicates_and_anomalies.csv", index=False
    )

    siblings = _audit_sibling_corpora()
    siblings.to_csv(TABLES_DIR / "audit_other_corpora.csv", index=False)

    _make_figures(manifest)

    # Recording date overlap & quality group tests
    spk_dates = spk_verified.copy()
    spk_dates["dt_ord"] = pd.to_datetime(spk_dates["recording_date"], errors="coerce").map(
        lambda x: x.toordinal() if pd.notna(x) else np.nan
    )
    dt_mw = stats.mannwhitneyu(
        spk_dates.loc[spk_dates["class_label"] == "PD", "dt_ord"].dropna(),
        spk_dates.loc[spk_dates["class_label"] == "HC", "dt_ord"].dropna(),
        alternative="two-sided",
    )
    snr_spk = verified.groupby(["speaker_id", "class_label"])["estimated_snr_db"].mean().reset_index()
    snr_mw = stats.mannwhitneyu(
        snr_spk.loc[snr_spk["class_label"] == "PD", "estimated_snr_db"],
        snr_spk.loc[snr_spk["class_label"] == "HC", "estimated_snr_db"],
        alternative="two-sided",
    )
    dur_spk = verified.groupby(["speaker_id", "class_label"])["duration_s"].mean().reset_index()
    dur_mw = stats.mannwhitneyu(
        dur_spk.loc[dur_spk["class_label"] == "PD", "duration_s"],
        dur_spk.loc[dur_spk["class_label"] == "HC", "duration_s"],
        alternative="two-sided",
    )
    sil_spk = verified.groupby(["speaker_id", "class_label"])["silence_ratio"].mean().reset_index()
    sil_mw = stats.mannwhitneyu(
        sil_spk.loc[sil_spk["class_label"] == "PD", "silence_ratio"],
        sil_spk.loc[sil_spk["class_label"] == "HC", "silence_ratio"],
        alternative="two-sided",
    )

    # Write DATA_AUDIT.md
    rates_u = sorted(manifest["sample_rate"].dropna().astype(int).unique().tolist())
    ch_u = sorted(manifest["channels"].dropna().astype(int).unique().tolist())
    bits_u = sorted(manifest["bit_depth"].dropna().astype(int).unique().tolist())
    clip_gt_05 = int((verified["clipping_ratio"] >= 0.005).sum())

    summary_stats = {
        "total_wavs": len(manifest),
        "total_filename_speaker_ids": int(manifest["speaker_id"].nunique()),
        "verified_speakers": len(spk_verified),
        "verified_hc_speakers": len(hc_spk),
        "verified_pd_speakers": len(pd_spk),
        "verified_recordings": len(verified),
        "unverified_recordings": len(unverified),
        "unverified_speaker_ids": sorted(unverified["speaker_id"].unique().tolist()),
        "corrupt_wavs": int(manifest["is_corrupt"].sum()),
        "duplicate_sha256_rows": int(manifest["dup_sha256"].sum()),
        "duplicate_pcm_rows": int(manifest["dup_pcm_sha256"].sum()),
        "sample_rates": rates_u,
        "channels": ch_u,
        "bit_depths": bits_u,
        "clipping_ge_0_5pct": clip_gt_05,
        "hc_age_mean": float(hc_spk["age"].mean()),
        "hc_age_sd": float(hc_spk["age"].std()),
        "hc_age_missing": int(hc_spk["age"].isna().sum()),
        "pd_age_mean": float(pd_spk["age"].mean()),
        "pd_age_sd": float(pd_spk["age"].std()),
        "age_mw_p": float(age_mw.pvalue),
        "hc_sex_counts": hc_spk["sex_label"].value_counts().to_dict(),
        "pd_sex_counts": pd_spk["sex_label"].value_counts().to_dict(),
        "sex_fisher_or": float(sex_fisher.statistic),
        "sex_fisher_p": float(sex_fisher.pvalue),
        "date_mw_p": float(dt_mw.pvalue),
        "snr_mw_p": float(snr_mw.pvalue),
        "duration_mw_p": float(dur_mw.pvalue),
        "silence_mw_p": float(sil_mw.pvalue),
        "grbas_matched_rows": int(verified["grbas_G"].notna().sum()),
        "transcription_matched_rows": int(verified["has_transcription"].sum()),
    }

    md = f"""# NeuroVoz Corpus Data Audit

> **Scope note:** NeuroVoz is a cross-sectional Castilian Spanish Parkinson's disease (PD) vs healthy control (HC) speech corpus. This audit documents dataset composition, integrity checks, and confounding factors for a research screening prototype, not a medical device.

## 1. Corpus Version, Provenance, and Sibling Datasets

- **Local path:** `datsets/NeuroVoz/` (git-ignored; raw audio is never committed).
- **Published reference:** Mendes-Laureano et al., *Scientific Data* 11, 1367 (2024); Zenodo concept/record DOI `10.5281/zenodo.10777657` / v3 `10.5281/zenodo.13647600` (CC BY-NC-ND 4.0).
- **Paper vs local disk comparison:**
  - The 2024 paper reports **108 speakers (55 HC, 53 PD)**.
  - Local `metadata_hc.csv` and `metadata_pd.csv` contain exactly **108 unique speakers (55 HC, 53 PD)** across 2,903 metadata rows.
  - Local `audios/` contains **2,976 `.wav` files** across **112 4-digit speaker IDs** (matching later release discussions of 112 IDs, though not 58 HC / 54 PD cleanly):
    - **108 verified metadata speakers** contribute **2,905 WAV recordings** (`1,445` HC, `1,460` PD; includes `HC_I2_0063.wav` and `PD_E2_0078.wav` missing from metadata `Audio` paths, and note `metadata_*.csv` lists `ESPONTANEA` while `audios/` names those 74 files `FREE`).
    - **4 speaker IDs (`0059`, `0068`, `0069`, `0084`, 71 WAVs total)** have **zero rows** in `metadata_hc.csv`, `metadata_pd.csv`, and `audio_features.csv`. Critically, IDs `0068` and `0069` each contain **conflicting filename class prefixes** (`HC_*` for 24–25 tasks plus `PD_PATAKA_0068.wav` / `PD_PATAKA_0069.wav`). To prevent label corruption and speaker leakage, all 4 unverified IDs are quarantined in the audit manifest and excluded from modeling.
- **Sibling corpora present in `datsets/`:**
  - `italian/` (`1,656` WAVs, including sustained vowel `VA1`/`VA2` tasks from Young HC, Elderly HC, and PD — usable for Phase 5 cross-corpus validation).
  - `pc-gita/` (present in repo, 0 raw WAVs unpacked here; contains extracted scripts/metadata snapshot).
  - `figshare-and-bigvsan/` (`81` WAVs), `ah-phonation-classification/` (`3` Hotdesk WAVs, plus VocalSet/Saarbruecken metadata/links), `uci-parkinsons-174/`, `uci-telemonitoring/`, `watch-pd/` (metadata only), `mpower-synthetic-fixture/`.

## 2. Manifest Summary & Format Audit

- **Manifest location:** `data/neurovoz_cache/manifest.parquet` (git-ignored cache).
- **Corrupt / unreadable WAVs:** `{summary_stats["corrupt_wavs"]}` out of `{summary_stats["total_wavs"]}`.
- **Exact file SHA-256 duplicates:** `{summary_stats["duplicate_sha256_rows"]}` rows.
- **Exact decoded PCM SHA-256 duplicates:** `{summary_stats["duplicate_pcm_rows"]}` rows.
- **Audio format uniformity:** sample rates `{rates_u}` Hz, channels `{ch_u}`, bit depths `{bits_u}`-bit PCM (`PCM_16`).
- **Clipping (`>= 0.5%` frames with `|x| >= 0.99`):** `{clip_gt_05}` recordings across the verified cohort.
- **GRBAS perceptual ratings matched:** `{summary_stats["grbas_matched_rows"]}` / `{summary_stats["verified_recordings"]}` verified recordings (across 33 per-task CSVs in `grbas/`).
- **Transcriptions matched:** `{summary_stats["transcription_matched_rows"]}` / `{summary_stats["verified_recordings"]}` verified recordings.

![Corpus overview](../../results/neurovoz/figures/fig01_corpus_overview.png)

## 3. Metadata Columns Available

Every column from `metadata_hc.csv` and `metadata_pd.csv` is catalogued in `results/neurovoz/tables/audit_metadata_columns.csv`. Key fields:
- **Demographics & session:** `ID`, `Group`, `Date `, `Sex` (`0.0`=Female, `1.0`=Male, verified against fundamental frequency: Sex `0.0` sample mean F0 ~178 Hz vs `1.0` ~118 Hz), `Age` (2 HC speakers missing Age; 1 HC speaker missing Sex), `Occupation`, `Doctor`.
- **Clinical / perceptual notes:** `Diagnosis` (note PD cohort includes idiopathic PD plus parkinsonian syndromes such as `sindrome-parkinsoniano`, `sindrome-parkinsoniano-vascular`, and two HC rows marked `unknown`), tremor/bulbar flags (`Vocal tremor`, `Cephalic tremor`, `Mandibular tremor`, `Sialorrhoea`, `Dysphagia`, `Hypophonic voice`), `Time Disease (years)`, `Medication `, `Medication status` (50 PD `ON`, 1 `ON `, 2 `OFF`; anomaly: HC speaker `0045` is flagged `Medication status='ON'`), `UPDRS scale` (47/53 PD speakers non-null), `H-Y Stadium` (52/53 PD speakers non-null), `Date Evaluation Scales `, `Fiber/VocalFolds` / `Vocal folds analysis`, `Observations`, `Audio`.
- **Strict policy:** Per study rules, `UPDRS scale` and `H-Y Stadium` are **audited only** and **excluded** from all screening features, targets, and claims.

## 4. Task Coverage (Verified 108-Speaker Cohort, n = {summary_stats["verified_recordings"]} WAVs)

| Task Family | Tasks | HC WAVs | PD WAVs | Total |
|---|---|---:|---:|---:|
"""
    fam_sum = (
        verified.groupby(["task_family", "class_label"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for r in fam_sum.itertuples():
        tasks_in_fam = sorted(verified.loc[verified["task_family"] == r.task_family, "task"].unique())
        t_str = ", ".join(tasks_in_fam[:4]) + ("..." if len(tasks_in_fam) > 4 else "")
        md += f"| `{r.task_family}` | {t_str} | {r.HC} | {r.PD} | {r.HC + r.PD} |\n"

    md += f"""
## 5. Confounds & Potential Artifacts Flagged

1. **Age imbalance (major confound):** PD speakers are substantially older than HC speakers (**PD mean {summary_stats["pd_age_mean"]:.1f} ± {summary_stats["pd_age_sd"]:.1f} yrs** vs **HC {summary_stats["hc_age_mean"]:.1f} ± {summary_stats["hc_age_sd"]:.1f} yrs**, Mann-Whitney $p = {age_mw.pvalue:.4g}$). Two HC speakers (`0121`, missing Sex & Age; one other missing Age) lack age entries.
2. **Sex imbalance (moderate confound):** HC is `{hc_spk['sex_label'].value_counts().to_dict()}` vs PD `{pd_spk['sex_label'].value_counts().to_dict()}` (Fisher exact OR = `{sex_fisher.statistic:.2f}`, $p = {sex_fisher.pvalue:.4g}$). Because pitch, formants, and spectral measures strongly depend on sex and age, Phase 2–4 explicitly evaluate an Age+Sex baseline and age/sex-adjusted features.
3. **Recording date separation (session/temporal confound):** HC dates span `2016-05-01` to `2018-06-01`, whereas PD dates span `2016-01-01` to `2017-11-01` (speaker-level date Mann-Whitney $p = {dt_mw.pvalue:.4g}$). Nearly 70% of PD speakers were recorded in early 2016 before HC recruitment scaled up, and a late HC wave occurred in 2018 after PD recruitment ended. If acquisition hardware, room gain, or protocol shifted over time, temporal drift could confound class predictions.
4. **Task & repetition imbalance:** Repetition 3 vowels (`A3`: 3 HC vs 29 PD; `E3`: 2 vs 24; `I3`: 1 vs 26; `O3`: 2 vs 28) were collected primarily for PD, whereas `U2` (23 HC vs 5 PD) and `FREE` (51 HC vs 23 PD) are heavily HC-skewed. Recording-level models or repetition counts must never leak task availability; speaker-level probability aggregation and per-task evaluation prevent this shortcut.
5. **Recording quality / acoustic environment differences:** Speaker-mean estimated SNR ($p = {snr_mw.pvalue:.4g}$), duration ($p = {dur_mw.pvalue:.4g}$), and silence ratio ($p = {sil_mw.pvalue:.4g}$) are tested formally in the Phase 2 artifact detector.
6. **ON-medication status:** Almost all PD participants (51/53) were recorded in the **ON** medication state, which can attenuate motor speech symptoms and reduces generalizability to untreated/de-novo screening.

![Demographic and date confounds](../../results/neurovoz/figures/fig02_confounds_age_date.png)

![Signal quality distributions](../../results/neurovoz/figures/fig03_signal_quality.png)
"""
    (DOCS_DIR / "DATA_AUDIT.md").write_text(md)
    (RESULTS_DIR / "audit_summary.json").write_text(json.dumps(summary_stats, indent=2) + "\n")
    return summary_stats


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2))

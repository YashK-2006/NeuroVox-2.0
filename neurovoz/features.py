"""Single shared acoustic feature extractor built directly on phase9.acoustics."""

from __future__ import annotations

import os
from math import gcd
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import parselmouth as pm
from parselmouth.praat import call
from scipy.signal import find_peaks, resample_poly

if TYPE_CHECKING:
    import pandas as pd

from neurovoz.constants import CACHE_DIR, CORPUS_DIR
from phase9.acoustics import (
    CEILING,
    FLOOR,
    MAX_BYTES,
    MIN_VOICED,
    STEP,
    Retake,
    Sample,
    decode,
    measure,
    prepare,
)

APP_COLUMN_MAP: tuple[tuple[str, str], ...] = (
    ("Jitter", "jitter_local_pct"),
    ("Jitter (absolute)", "jitter_abs_us"),
    ("Jitter (RAP)", "jitter_rap_pct"),
    ("Jitter (PPQ5)", "jitter_ppq5_pct"),
    ("Jitter (DDP)", "jitter_ddp_pct"),
    ("Shimmer", "shimmer_local_pct"),
    ("Shimmer (dB)", "shimmer_db"),
    ("Shimmer (APQ3)", "shimmer_apq3_pct"),
    ("Shimmer (APQ5)", "shimmer_apq5_pct"),
    ("Shimmer (APQ11)", "shimmer_apq11_pct"),
    ("Shimmer (DDA)", "shimmer_dda_pct"),
    ("HNR", "hnr_db"),
    ("NHR", "nhr_ratio"),
)

# Exclude exact algebraic multiples DDP (=3*RAP) and DDA (=3*APQ3) from Branch A inputs
CORE_NONREDUNDANT_FEATURES: tuple[str, ...] = tuple(
    col for orig, col in APP_COLUMN_MAP if orig not in ("Jitter (DDP)", "Shimmer (DDA)")
)

PROSODY_FEATURES: tuple[str, ...] = (
    "f0_mean_hz",
    "f0_sd_hz",
    "f0_range_hz",
    "f0_median_hz",
    "f0_iqr_st",
    "cpps_db",
    "f1_median_hz",
    "f2_median_hz",
    "f3_median_hz",
    "f1_sd_hz",
    "f2_sd_hz",
    "f3_sd_hz",
)

MFCC_FEATURES: tuple[str, ...] = tuple(
    [f"mfcc_{k}_mean" for k in range(1, 14)]
    + [f"mfcc_{k}_std" for k in range(1, 14)]
    + [f"dmfcc_{k}_mean" for k in range(1, 14)]
    + [f"dmfcc_{k}_std" for k in range(1, 14)]
)

SPECTRAL_FEATURES: tuple[str, ...] = (
    "spectral_centroid_mean_hz",
    "spectral_centroid_std_hz",
    "spectral_rolloff85_mean_hz",
    "spectral_rolloff85_std_hz",
    "spectral_flux_mean",
    "spectral_flux_std",
)

RHYTHM_FEATURES: tuple[str, ...] = (
    "syllable_count",
    "syllable_rate_hz",
    "isi_cv",
    "voiced_fraction",
    "pause_count",
    "pause_rate_hz",
    "pause_ratio",
    "pause_duration_mean_s",
    "pause_duration_std_s",
    "intensity_iqr_db",
)

VOWEL_BRANCH_A_FEATURES: tuple[str, ...] = (
    CORE_NONREDUNDANT_FEATURES + PROSODY_FEATURES + MFCC_FEATURES + SPECTRAL_FEATURES
)

SPEECH_BRANCH_A_FEATURES: tuple[str, ...] = VOWEL_BRANCH_A_FEATURES + RHYTHM_FEATURES


def _longest_voiced_bounds(sample: Sample, *, min_voiced: float = MIN_VOICED) -> tuple[int, int]:
    """Select up to middle 3 s of longest continuous Praat-voiced run without /a/ gate."""
    if sample.clipping >= 0.005:
        raise Retake(f"Clipping ratio {sample.clipping:.3%} exceeds 0.5%.")
    rms = float(np.sqrt(np.mean(sample.mono**2)))
    if rms < 10 ** (-50 / 20):
        raise Retake("RMS below -50 dBFS.")
    if sample.duration < min_voiced:
        raise Retake(f"Duration {sample.duration:.2f} s below {min_voiced:.2f} s.")
    sound = pm.Sound(sample.mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    voiced = pitch.selected_array["frequency"] > 0
    edges = np.diff(np.r_[False, voiced, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if not len(starts) or (ends - starts).max() * STEP < min_voiced - 1e-9:
        raise Retake("Too little continuous voiced sound.")
    best = int(np.argmax(ends - starts))
    start = max(0.0, float(pitch.xs()[starts[best]]) - STEP / 2)
    end = min(sample.duration, float(pitch.xs()[ends[best] - 1]) + STEP / 2)
    center, half = (start + end) / 2, min(3.0, end - start) / 2
    return round((center - half) * sample.rate), round((center + half) * sample.rate)


def _active_speech_bounds(sample: Sample, *, min_duration: float = 0.7) -> tuple[int, int]:
    """Select active speech span (first-to-last voiced/energetic frame) for DDK/speech."""
    if sample.clipping >= 0.01:
        raise Retake(f"Clipping ratio {sample.clipping:.3%} exceeds 1%.")
    if sample.duration < min_duration:
        raise Retake(f"Duration {sample.duration:.2f} s below {min_duration:.2f} s.")
    win = max(1, round(0.02 * sample.rate))
    hop = max(1, round(0.01 * sample.rate))
    if len(sample.mono) < win:
        raise Retake("Signal shorter than analysis window.")
    n_frames = 1 + (len(sample.mono) - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = sample.mono[idx]
    db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    sound = pm.Sound(sample.mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    f0 = pitch.selected_array["frequency"]
    p_idx = np.clip(
        np.rint((np.arange(n_frames) * 0.01 + 0.01 - pitch.x1) / pitch.dx).astype(int),
        0,
        len(f0) - 1,
    )
    active = (db > max(float(np.percentile(db, 10)) + 8.0, float(np.percentile(db, 90)) - 35.0)) | (
        f0[p_idx] > 0
    )
    pos = np.flatnonzero(active)
    if len(pos) < 20 or (pos[-1] - pos[0] + 1) * 0.01 < min_duration:
        raise Retake("Insufficient active speech span.")
    i = max(0, int(pos[0]) * hop)
    j = min(len(sample.mono), int(pos[-1]) * hop + win)
    return i, j


def _spectral_and_mfcc(seg: np.ndarray, rate: int) -> dict[str, float]:
    """Compute MFCC 1-13 with deltas and 0-8 kHz spectral centroid, rolloff85, and flux."""
    win_len = max(64, round(0.025 * rate))
    hop = max(16, round(0.010 * rate))
    if len(seg) < win_len:
        return {k: np.nan for k in MFCC_FEATURES + SPECTRAL_FEATURES}

    n_frames = 1 + (len(seg) - win_len) // hop
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = seg[idx] * np.hamming(win_len)[None, :]
    nfft = 1 << (win_len - 1).bit_length()
    mag = np.abs(np.fft.rfft(frames, n=nfft, axis=1))
    power = mag**2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / rate)

    # Restrict spectral descriptors to 0-8 kHz so 16 kHz and 44.1 kHz share bandwidth
    band = freqs <= min(8000.0, rate / 2.0)
    b_freqs = freqs[band]
    b_mag = mag[:, band]
    mag_sum = np.maximum(b_mag.sum(axis=1), 1e-12)
    centroid = (b_mag @ b_freqs) / mag_sum

    b_pow = power[:, band]
    pow_cum = np.cumsum(b_pow, axis=1)
    pow_tot = np.maximum(pow_cum[:, -1:], 1e-12)
    rolloff_idx = np.argmax(pow_cum >= 0.85 * pow_tot, axis=1)
    rolloff = b_freqs[rolloff_idx]

    if n_frames >= 2:
        norm_mag = b_mag / np.maximum(np.linalg.norm(b_mag, axis=1, keepdims=True), 1e-12)
        flux = np.sqrt(np.sum(np.diff(norm_mag, axis=0) ** 2, axis=1))
    else:
        flux = np.array([0.0])

    # 40-band mel filterbank up to min(8000, rate/2 - 50)
    f_low = 50.0
    f_high = min(8000.0, rate / 2.0 - 50.0)
    mel_low = 2595.0 * np.log10(1.0 + f_low / 700.0)
    mel_high = 2595.0 * np.log10(1.0 + f_high / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(mel_low, mel_high, 42) / 2595.0) - 1.0)
    filters = np.zeros((40, len(freqs)), dtype=np.float64)
    for m in range(1, 41):
        left, center, right = edges[m - 1], edges[m], edges[m + 1]
        up = (freqs - left) / max(center - left, 1e-9)
        down = (right - freqs) / max(right - center, 1e-9)
        filters[m - 1] = np.maximum(0.0, np.minimum(up, down))
    mel_energy = np.maximum(power @ filters.T, 1e-12)
    log_mel = np.log(mel_energy)
    dct_basis = np.cos(
        np.pi / 40.0 * (np.arange(40) + 0.5)[:, None] * np.arange(1, 14)[None, :]
    ) * np.sqrt(2.0 / 40.0)
    mfcc = log_mel @ dct_basis

    # HTK-style delta with N=2
    if n_frames >= 5:
        padded = np.pad(mfcc, ((2, 2), (0, 0)), mode="edge")
        dmfcc = (
            1.0 * (padded[3:-1] - padded[1:-3]) + 2.0 * (padded[4:] - padded[:-4])
        ) / 10.0
    else:
        dmfcc = np.zeros_like(mfcc)

    out: dict[str, float] = {}
    for k in range(13):
        out[f"mfcc_{k + 1}_mean"] = float(np.mean(mfcc[:, k]))
        out[f"mfcc_{k + 1}_std"] = float(np.std(mfcc[:, k]))
        out[f"dmfcc_{k + 1}_mean"] = float(np.mean(dmfcc[:, k]))
        out[f"dmfcc_{k + 1}_std"] = float(np.std(dmfcc[:, k]))
    out.update(
        spectral_centroid_mean_hz=float(np.mean(centroid)),
        spectral_centroid_std_hz=float(np.std(centroid)),
        spectral_rolloff85_mean_hz=float(np.mean(rolloff)),
        spectral_rolloff85_std_hz=float(np.std(rolloff)),
        spectral_flux_mean=float(np.mean(flux)),
        spectral_flux_std=float(np.std(flux)),
    )
    return out


def _prosody_and_formants(seg: np.ndarray, rate: int) -> dict[str, float]:
    """Compute F0 stats, Praat CPPS, and voiced-frame F1-F3 formants on segment."""
    sound = pm.Sound(seg, sampling_frequency=rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    f0 = pitch.selected_array["frequency"]
    times = pitch.xs()
    voiced_mask = f0 > 0
    f_voiced = f0[voiced_mask]

    out: dict[str, float] = {k: np.nan for k in PROSODY_FEATURES}
    if len(f_voiced) >= 3:
        st = 12.0 * np.log2(f_voiced)
        out["f0_mean_hz"] = float(np.mean(f_voiced))
        out["f0_sd_hz"] = float(np.std(f_voiced))
        out["f0_range_hz"] = float(np.max(f_voiced) - np.min(f_voiced))
        out["f0_median_hz"] = float(np.median(f_voiced))
        out["f0_iqr_st"] = float(np.percentile(st, 75) - np.percentile(st, 25))

    try:
        pc = call(sound, "To PowerCepstrogram", FLOOR, 0.002, 5000.0, 50.0)
        cpps = float(
            call(
                pc,
                "Get CPPS",
                False,
                0.02,
                0.0005,
                FLOOR,
                330.0,
                0.05,
                "Parabolic",
                0.001,
                0.0,
                "Straight",
                "Robust",
            )
        )
        out["cpps_db"] = cpps if np.isfinite(cpps) else np.nan
    except pm.PraatError:
        out["cpps_db"] = np.nan

    try:
        formants = sound.to_formant_burg(
            time_step=0.01,
            max_number_of_formants=5,
            maximum_formant=5500.0,
            window_length=0.025,
            pre_emphasis_from=50.0,
        )
        sample_times = times[voiced_mask] if len(f_voiced) else times
        vals = np.array(
            [[formants.get_value_at_time(fi, float(t)) for fi in (1, 2, 3)] for t in sample_times]
        ).reshape(-1, 3)
        for idx, name in enumerate(("f1", "f2", "f3")):
            col = vals[:, idx]
            col = col[np.isfinite(col) & (col > 0)]
            if len(col) >= 3:
                out[f"{name}_median_hz"] = float(np.median(col))
                out[f"{name}_sd_hz"] = float(np.std(col))
    except pm.PraatError:
        pass
    return out


def _rhythm_features(seg: np.ndarray, rate: int) -> dict[str, float]:
    """Compute syllable rate, ISI CV, voiced fraction, pause stats, and intensity IQR."""
    out: dict[str, float] = {k: np.nan for k in RHYTHM_FEATURES}
    win = max(1, round(0.02 * rate))
    hop = max(1, round(0.01 * rate))
    if len(seg) < win + 5 * hop:
        return out
    n_frames = 1 + (len(seg) - win) // hop
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = seg[idx]
    db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    sound = pm.Sound(seg, sampling_frequency=rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    f0 = pitch.selected_array["frequency"]
    p_idx = np.clip(
        np.rint((np.arange(n_frames) * 0.01 + 0.01 - pitch.x1) / pitch.dx).astype(int),
        0,
        len(f0) - 1,
    )
    voiced = f0[p_idx] > 0
    active = (db > max(float(np.percentile(db, 10)) + 8.0, float(np.percentile(db, 90)) - 35.0)) | voiced

    span_s = n_frames * 0.01
    edges = np.diff(np.r_[False, ~active, False].astype(int))
    lengths_s = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) * 0.01
    pauses = lengths_s[lengths_s >= 0.20]

    # Syllable nuclei from smoothed 100 Hz dB envelope
    kernel = np.hanning(7)
    kernel /= kernel.sum()
    smooth_db = np.convolve(db, kernel, mode="same")
    peak_thresh = max(float(np.percentile(smooth_db, 15)) + 6.0, float(np.max(smooth_db)) - 25.0)
    peaks, _ = find_peaks(smooth_db, height=peak_thresh, distance=8, prominence=2.5)
    isi = np.diff(peaks) * 0.01
    isi_clean = isi[isi <= 1.5]

    out["syllable_count"] = float(len(peaks))
    out["syllable_rate_hz"] = float(len(peaks) / max(span_s, 1e-6))
    out["isi_cv"] = float(np.std(isi_clean) / np.mean(isi_clean)) if len(isi_clean) >= 2 and np.mean(isi_clean) > 0 else np.nan
    out["voiced_fraction"] = float(np.mean(voiced))
    out["pause_count"] = float(len(pauses))
    out["pause_rate_hz"] = float(len(pauses) / max(span_s, 1e-6))
    out["pause_ratio"] = float(np.sum(pauses) / max(span_s, 1e-6))
    out["pause_duration_mean_s"] = float(np.mean(pauses)) if len(pauses) else 0.0
    out["pause_duration_std_s"] = float(np.std(pauses)) if len(pauses) else 0.0
    act_db = db[active]
    out["intensity_iqr_db"] = (
        float(np.percentile(act_db, 75) - np.percentile(act_db, 25))
        if len(act_db) >= 4
        else np.nan
    )
    return out


def extract_from_sample(
    sample: Sample,
    *,
    task_family: str,
    enforce_ah_gate: bool = True,
) -> dict[str, Any]:
    """Extract unified Branch A features from a decoded Sample using phase9.acoustics."""
    app_gate_passed = False
    app_gate_reason = ""
    bounds: tuple[int, int] | None = None

    if task_family == "vowel_a" and enforce_ah_gate:
        try:
            bounds = prepare(sample)
            app_gate_passed = True
        except (Retake, pm.PraatError) as exc:
            app_gate_reason = str(exc)

    if bounds is None:
        if task_family.startswith("vowel_"):
            bounds = _longest_voiced_bounds(sample, min_voiced=MIN_VOICED)
        else:
            bounds = _active_speech_bounds(sample, min_duration=0.7)
            # Also verify if there is a voiced span for perturbation measurement
    else:
        app_gate_passed = True

    i, j = bounds
    seg = sample.mono[i:j]

    out: dict[str, Any] = {
        "start_sample": int(i),
        "end_sample": int(j),
        "segment_s": float((j - i) / sample.rate),
        "sample_rate": int(sample.rate),
        "app_gate_passed": bool(app_gate_passed),
        "app_gate_reason": app_gate_reason,
    }

    # Core 13 app measurements via phase9.acoustics.measure
    if task_family.startswith("vowel_"):
        app_res = measure(sample, bounds)
        name_to_val = {r["name"]: r["value"] for r in app_res["rows"]}
        for orig_name, col_name in APP_COLUMN_MAP:
            val = name_to_val.get(orig_name)
            out[col_name] = float(val) if val is not None and np.isfinite(val) else np.nan
    else:
        # For DDK/connected speech, apply app measure() on longest continuous voiced run if >= 0.30 s
        for _, col_name in APP_COLUMN_MAP:
            out[col_name] = np.nan
        try:
            v_bounds = _longest_voiced_bounds(sample, min_voiced=0.30)
            app_res = measure(sample, v_bounds)
            name_to_val = {r["name"]: r["value"] for r in app_res["rows"]}
            for orig_name, col_name in APP_COLUMN_MAP:
                val = name_to_val.get(orig_name)
                out[col_name] = float(val) if val is not None and np.isfinite(val) else np.nan
        except (Retake, pm.PraatError):
            pass

    out.update(_prosody_and_formants(seg, sample.rate))
    out.update(_spectral_and_mfcc(seg, sample.rate))
    if not task_family.startswith("vowel_"):
        out.update(_rhythm_features(seg, sample.rate))
    return out


def extract_from_wav_bytes(
    wav_bytes: bytes,
    *,
    task_family: str = "vowel_a",
    enforce_ah_gate: bool = True,
    target_rate: int | None = None,
) -> dict[str, Any]:
    """Decode WAV bytes with phase9.acoustics.decode and extract Branch A features."""
    max_sec = 30 if task_family.startswith("vowel_") else 120
    sample = decode(wav_bytes, max_seconds=max_sec, max_bytes=max(MAX_BYTES, len(wav_bytes) + 1))
    if target_rate is not None and target_rate != sample.rate:
        g = gcd(sample.rate, target_rate)
        resampled = resample_poly(sample.mono, target_rate // g, sample.rate // g)
        sample = Sample(
            mono=resampled,
            rate=target_rate,
            clipping=float(np.mean(np.abs(resampled) >= 0.99)),
            wav_sha256=sample.wav_sha256,
        )
    return extract_from_sample(sample, task_family=task_family, enforce_ah_gate=enforce_ah_gate)


def _extract_row(job: tuple[dict[str, Any], str]) -> dict[str, Any]:
    rec_dict, corpus_dir_str = job
    wav_bytes = (Path(corpus_dir_str) / rec_dict["rel_path"]).read_bytes()
    base: dict[str, Any] = {
        "rel_path": rec_dict["rel_path"],
        "filename": rec_dict["filename"],
        "speaker_id": rec_dict["speaker_id"],
        "class_label": rec_dict["class_label"],
        "y": int(rec_dict["y"]),
        "task": rec_dict["task"],
        "task_family": rec_dict["task_family"],
        "repetition": int(rec_dict["repetition"]),
        "partition": rec_dict["partition"],
        "extract_ok": False,
        "extract_error": "",
    }
    try:
        feats = extract_from_wav_bytes(
            wav_bytes, task_family=str(rec_dict["task_family"]), enforce_ah_gate=True
        )
        base.update(feats)
        base["extract_ok"] = True
    except (Retake, pm.PraatError, ValueError) as exc:
        base["extract_error"] = str(exc)
    return base


def extract_partition_features(
    manifest: pd.DataFrame,
    split_manifest: dict[str, Any],
    *,
    partition: str,
    corpus_dir: Path = CORPUS_DIR,
    out_path: Path | None = None,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Extract and cache Branch A features for ONE partition only (enforcing test isolation)."""
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    if partition not in ("development", "test"):
        raise ValueError("partition must be 'development' or 'test'")
    spk_part = {s["speaker_id"]: s["partition"] for s in split_manifest["speakers"]}
    sub = manifest[
        manifest["verified_cohort"] & (manifest["speaker_id"].map(spk_part) == partition)
    ].copy()
    sub["partition"] = partition
    jobs = [
        (
            {
                "rel_path": r.rel_path,
                "filename": r.filename,
                "speaker_id": r.speaker_id,
                "class_label": r.class_label,
                "y": r.y,
                "task": r.task,
                "task_family": r.task_family,
                "repetition": r.repetition,
                "partition": partition,
            },
            str(corpus_dir),
        )
        for r in sub.itertuples()
    ]
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    if workers <= 1:
        rows = [_extract_row(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_extract_row, jobs, chunksize=16))

    df = pd.DataFrame(rows)
    dest = out_path or (CACHE_DIR / f"{partition}_features.parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    return df


if __name__ == "__main__":
    import pandas as pd

    from neurovoz.splits import load_split_manifest

    man = pd.read_parquet(CACHE_DIR / "manifest.parquet")
    splits = load_split_manifest()
    dev_df = extract_partition_features(man, splits, partition="development")
    print(
        "Extracted dev features:",
        len(dev_df),
        "ok:",
        int(dev_df["extract_ok"].sum()),
        "vowel_a app_gate_passed:",
        int(dev_df.loc[dev_df["task_family"] == "vowel_a", "app_gate_passed"].sum()),
        "/",
        int((dev_df["task_family"] == "vowel_a").sum()),
    )

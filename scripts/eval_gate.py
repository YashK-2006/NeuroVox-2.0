"""Reproducible, speaker-grouped quality-gate evaluation benchmark."""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import re
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth as pm
import soundfile as sf

from neurovoz.motor_updrs import predict_updrs_and_symptoms
from phase9.acoustics import FLOOR, Retake, Sample, decode
from phase9.gate import evaluate_legacy_gate
from phase9.test_acoustics import synthetic_vowel, wav

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "docs/gate"


def _speaker_id(path: Path, dataset: str) -> str:
    if dataset == "NeuroVoz":
        m = re.search(r"_(\d{4})\.wav$", path.name)
        return f"NV_{m.group(1)}" if m else f"NV_{path.stem}"
    m = re.search(r"([A-Z0-9]{6,})", path.stem)
    return f"IT_{m.group(1)}" if m else f"IT_{path.stem}"


def _resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y
    n_out = int(round(len(y) * sr_out / sr_in))
    return np.interp(
        np.linspace(0, 1, n_out, endpoint=False),
        np.linspace(0, 1, len(y), endpoint=False),
        y,
    )


def build_manifest(seed: int = 42) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    items: list[dict[str, Any]] = []

    # 1. Valid NeuroVoz /a/
    for fp in sorted(glob.glob(str(REPO / "datsets/NeuroVoz/audios/*_A[123]_*.wav"))):
        p = Path(fp)
        label = "PD" if p.name.startswith("PD_") else "HC"
        items.append({
            "id": p.name, "kind": "file", "path": str(p), "dataset": "NeuroVoz",
            "speaker": _speaker_id(p, "NeuroVoz"), "group": label, "valid": True, "cause": "valid_a",
        })

    # 2. Valid Italian /a/ (<=30s)
    for fp in sorted(glob.glob(str(REPO / "datsets/italian/**/*VA*.wav"), recursive=True)):
        p = Path(fp)
        try:
            info = sf.info(str(p))
            if info.frames > info.samplerate * 30:
                continue
        except Exception:
            continue
        label = "PD" if "People with Parkinson" in fp else "HC"
        items.append({
            "id": p.name, "kind": "file", "path": str(p), "dataset": "Italian",
            "speaker": _speaker_id(p, "Italian"), "group": label, "valid": True, "cause": "valid_a",
        })

    # 3. Invalid real other vowels (NeuroVoz E/I/O/U, sampled deterministically)
    other_v = sorted(glob.glob(str(REPO / "datsets/NeuroVoz/audios/*_[EIOU][123]_*.wav")))
    for idx in rng.choice(len(other_v), size=min(100, len(other_v)), replace=False):
        p = Path(other_v[int(idx)])
        items.append({
            "id": p.name, "kind": "file", "path": str(p), "dataset": "NeuroVoz",
            "speaker": _speaker_id(p, "NeuroVoz"), "group": "invalid", "valid": False, "cause": "other_vowel",
        })

    # 4. Invalid real running speech (NeuroVoz phrases)
    speech_files = [
        fp for fp in sorted(glob.glob(str(REPO / "datsets/NeuroVoz/audios/*.wav")))
        if not re.search(r"_[AEIOU][123]_", Path(fp).name)
    ]
    for idx in rng.choice(len(speech_files), size=min(80, len(speech_files)), replace=False):
        p = Path(speech_files[int(idx)])
        items.append({
            "id": p.name, "kind": "file", "path": str(p), "dataset": "NeuroVoz",
            "speaker": _speaker_id(p, "NeuroVoz"), "group": "invalid", "valid": False, "cause": "running_speech",
        })

    # 5. Deterministic synthetic invalid clips across synthetic speakers
    a2 = synthetic_vowel(145, seconds=2.0)
    for k in range(10):
        spk = f"SYN_{k:02d}"
        f0 = 110 + k * 12
        va = synthetic_vowel(f0, seconds=2.2)
        items.extend([
            {"id": f"syn_silence_{k}", "kind": "bytes", "bytes": wav(np.zeros(32000)), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "silence"},
            {"id": f"syn_noise_{k}", "kind": "bytes", "bytes": wav(rng.normal(0, 0.08, 32000)), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "noise_only"},
            {"id": f"syn_short_{k}", "kind": "bytes", "bytes": wav(synthetic_vowel(f0, seconds=0.45)), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "too_short"},
            {"id": f"syn_quiet_{k}", "kind": "bytes", "bytes": wav(va * 0.004), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "too_quiet"},
            {"id": f"syn_clip_{k}", "kind": "bytes", "bytes": wav(np.clip(va * 12.0, -1.0, 1.0)), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "clipped"},
            {"id": f"syn_multi_{k}", "kind": "bytes", "bytes": wav(np.r_[synthetic_vowel(f0, seconds=0.55), np.zeros(9600), synthetic_vowel(f0, seconds=0.55)]), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "several_ahs"},
            {"id": f"syn_tone_{k}", "kind": "bytes", "bytes": wav(0.2 * np.sin(2 * np.pi * f0 * np.arange(32000) / 16000)), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "pure_tone"},
            {"id": f"syn_low_snr_{k}", "kind": "bytes", "bytes": wav(a2 * 0.1 + rng.normal(0, 0.15, len(a2))), "dataset": "Synthetic", "speaker": spk, "group": "invalid", "valid": False, "cause": "low_snr_noise"},
        ])

    # Speaker-level deterministic 60/40 split into dev / locked_eval
    speakers = sorted({it["speaker"] for it in items})
    perm = rng.permutation(len(speakers))
    n_dev = int(round(0.60 * len(speakers)))
    dev_spks = {speakers[i] for i in perm[:n_dev]}
    for it in items:
        it["split"] = "dev" if it["speaker"] in dev_spks else "locked_eval"
    return items


def eval_option_a(sample: Sample) -> tuple[bool, str]:
    """Option A: no gate (only basic decode)."""
    return True, "OK"


def eval_option_b(sample: Sample) -> tuple[bool, str]:
    """Option B prototype: single steady voiced phonation, NO vowel identity."""
    # Remove DC offset before level/clipping checks
    mono = sample.mono - float(np.mean(sample.mono))
    clip_frac = float(np.mean(np.abs(mono) >= 0.99))
    if clip_frac >= 0.01:
        return False, "CLIPPED"
    rms = float(np.sqrt(np.mean(mono**2)))
    if rms < 10 ** (-50 / 20):
        return False, "TOO_QUIET"
    if sample.duration < 1.2:
        return False, "TOO_SHORT"

    sound = pm.Sound(mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=60.0, pitch_ceiling=600.0)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0
    # Bridge micro-breaks <= 40 ms (4 frames) for dysphonic/tremulous voices
    voiced_bridged = voiced.copy()
    edges0 = np.diff(np.r_[True, voiced, True].astype(int))
    gap_s, gap_e = np.where(edges0 == -1)[0], np.where(edges0 == 1)[0]
    for s, e in zip(gap_s, gap_e):
        if e - s <= 4:
            voiced_bridged[s:e] = True

    edges = np.diff(np.r_[False, voiced_bridged, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if not len(starts):
        return False, "NO_CONTINUOUS_VOICED"
    runs = (ends - starts) * 0.01
    best = int(np.argmax(runs))
    longest_s = float(runs[best])
    if longest_s < 1.0:
        return False, "TOO_SHORT"

    # Reject multiple separate phonations: any second voiced run >= 0.30s separated by >= 0.15s gap
    other_runs = [float(runs[idx]) for idx in range(len(runs)) if idx != best and runs[idx] >= 0.30]
    if other_runs:
        return False, "MULTIPLE_PHONATIONS"

    # Reject pure electronic tone (requires harmonics)
    seg_start = max(0.0, pitch.xs()[starts[best]] - 0.005)
    seg_end = min(sample.duration, pitch.xs()[ends[best] - 1] + 0.005)
    center, half = (seg_start + seg_end) / 2, min(3.0, seg_end - seg_start) / 2
    i, j = round((center - half) * sample.rate), round((center + half) * sample.rate)
    seg = mono[i:j]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sample.rate)
    med_f0 = float(np.median(f0[starts[best]:ends[best]][f0[starts[best]:ends[best]] > 0]))
    fund_mask = np.abs(freqs - med_f0) <= 25.0
    harm_frac = float(spec[~fund_mask].sum() / max(spec.sum(), 1e-30))
    if harm_frac < 0.05:
        return False, "NON_VOICE_TONE"

    # Reject speech-like rapid F0/energy modulation: steady phonation has bounded F0 IQR and RMS CV
    seg_f0 = f0[starts[best]:ends[best]]
    seg_f0_v = seg_f0[seg_f0 > 0]
    if len(seg_f0_v) < 15 or len(seg_f0_v) / max(1, len(seg_f0)) < 0.70:
        return False, "UNSTEADY_VOICING"
    f0_iqr_ratio = float((np.percentile(seg_f0_v, 75) - np.percentile(seg_f0_v, 25)) / max(med_f0, 1.0))
    if f0_iqr_ratio > 0.25:
        return False, "RUNNING_SPEECH_OR_UNSTEADY"

    # HNR >= 3.0 dB
    hnr_vals = pm.Sound(seg, sampling_frequency=sample.rate).to_harmonicity_cc(minimum_pitch=60.0).values.ravel()
    valid_hnr = hnr_vals[np.isfinite(hnr_vals) & (hnr_vals > -200)]
    if not valid_hnr.size or float(valid_hnr.mean()) < 3.0:
        return False, "LOW_HNR"

    return True, "OK"


def bootstrap_ci(records: list[dict[str, Any]], metric_fn, n_boot: int = 400, seed: int = 42) -> tuple[float, float, float]:
    val = metric_fn(records)
    if not records:
        return 0.0, 0.0, 0.0
    by_spk = defaultdict(list)
    for r in records:
        by_spk[r["speaker"]].append(r)
    spks = sorted(by_spk.keys())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        samp = []
        for s in rng.choice(spks, size=len(spks), replace=True):
            samp.extend(by_spk[s])
        boots.append(metric_fn(samp))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(val), float(lo), float(hi)


def run_eval(split_name: str, mode: str) -> dict[str, Any]:
    manifest = [it for it in build_manifest() if it["split"] == split_name]
    results = []
    t0 = time.perf_counter()
    tracemalloc.start()
    for it in manifest:
        try:
            blob = Path(it["path"]).read_bytes() if it["kind"] == "file" else it["bytes"]
            sample = decode(blob)
            if mode == "legacy":
                res = evaluate_legacy_gate(sample, check_hnr=True)
                passed, reason = res.passed, res.reason_code
            elif mode == "option_a":
                passed, reason = eval_option_a(sample)
            elif mode == "option_b":
                passed, reason = eval_option_b(sample)
            else:
                from phase9.gate import evaluate_v2_gate
                res = evaluate_v2_gate(sample)
                passed, reason = res.passed, res.reason_code
        except Retake:
            passed, reason = False, "DECODE_FAIL"
        results.append({**it, "passed": passed, "reason": reason})
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0

    valid_all = [r for r in results if r["valid"]]
    valid_hc = [r for r in valid_all if r["group"] == "HC"]
    valid_pd = [r for r in valid_all if r["group"] == "PD"]
    inv_gross = [r for r in results if not r["valid"] and r["cause"] != "other_vowel"]
    inv_other = [r for r in results if not r["valid"] and r["cause"] == "other_vowel"]

    frr = lambda rs: sum(1 for r in rs if not r["passed"]) / max(1, len(rs))
    far = lambda rs: sum(1 for r in rs if r["passed"]) / max(1, len(rs))

    summary = {
        "split": split_name,
        "mode": mode,
        "n_total": len(results),
        "n_valid": len(valid_all),
        "n_invalid_gross": len(inv_gross),
        "n_other_vowel": len(inv_other),
        "frr_valid": bootstrap_ci(valid_all, frr),
        "frr_hc": bootstrap_ci(valid_hc, frr),
        "frr_pd": bootstrap_ci(valid_pd, frr),
        "far_gross": bootstrap_ci(inv_gross, far),
        "far_other_vowel": bootstrap_ci(inv_other, far),
        "ms_per_clip": round(1000 * elapsed / max(1, len(results)), 2),
        "peak_mb": round(peak_mem / (1024 * 1024), 2),
        "far_by_cause": {
            c: round(far([r for r in results if r["cause"] == c]), 4)
            for c in sorted({r["cause"] for r in results if not r["valid"]})
        },
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev", choices=["dev", "locked_eval"])
    parser.add_argument("--modes", nargs="+", default=["legacy", "option_a", "option_b"])
    args = parser.parse_args()
    for m in args.modes:
        s = run_eval(args.split, m)
        print(json.dumps(s, indent=2))

"""Instrumented quality-gate evaluation with rollback switch (legacy | v2)."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import parselmouth as pm

from phase9.vowel import (
    FRAME_SECONDS,
    FRAME_STEP,
    TIP,
    _model,
    voiced_frames,
)

LOGGER = logging.getLogger("neurovoz.gate")
CONFIG_PATH = Path(__file__).resolve().parent.parent / "gate_config.yaml"

STEP = 0.01
FLOOR, CEILING = 60.0, 600.0
MIN_VOICED = 0.7

REASON_MESSAGES: dict[str, str] = {
    "OK": "",
    "ATYPICAL_VOWEL_QUALITY": (
        "Steady voice accepted, though vowel resonance differed from a typical “ah” (/a/). "
        "UPDRS and acoustic estimates are shown with lower confidence."
    ),
    "SHORT_HOLD_WARNING": (
        "Accepted a brief voiced hold (<1.2 s). Holding “ah” for 2–4 seconds gives steadier measurements."
    ),
    "CLIPPED": (
        "Recording is clipped (too loud). Move farther from the microphone or lower input gain, then try again."
    ),
    "NO_SOUND": (
        "No sound detected. Check that your microphone is unmuted and hold a comfortable “ah” for 2–4 seconds."
    ),
    "TOO_QUIET": (
        "Recording is too quiet. Move closer to the microphone and sustain a comfortable “ah” for 2–4 seconds."
    ),
    "TOO_SHORT": (
        "Recording is too short for a stable voice measurement. Hold one steady “ah” for 2–4 seconds."
    ),
    "NO_CONTINUOUS_VOICED": (
        "Not enough steady voiced sound detected. Hold one continuous “ah” without whispering or pausing."
    ),
    "MULTIPLE_PHONATIONS": (
        "Detected pauses or more than one sound. Please hold a single uninterrupted “ah” for 2–4 seconds."
    ),
    "NON_VOICE_TONE": (
        "Sound lacks natural vocal harmonics. Record a natural human “ah” into the microphone."
    ),
    "UNSTEADY_OR_SPEECH": (
        "Detected speech-like changes or unsteady modulation. Hold one steady, unchanging “ah” for 2–4 seconds."
    ),
    "LOW_HNR": (
        "Too much background noise relative to voice. Move to a quieter room and hold a steady “ah”."
    ),
}


@lru_cache(maxsize=1)
def load_gate_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "signal_level": {
            "remove_dc_offset": True,
            "clipping_threshold_abs": 0.99,
            "max_clipping_fraction": 0.005,
            "min_rms_dbfs": -50.0,
            "no_sound_rms_dbfs": -75.0,
        },
        "duration_and_voicing": {
            "pitch_step_s": 0.01,
            "pitch_floor_hz": 60.0,
            "pitch_ceiling_hz": 600.0,
            "min_clip_duration_s": 0.70,
            "min_voiced_run_s": 0.70,
            "max_analysis_window_s": 3.0,
            "bridge_micro_break_frames": 8,
            "min_dominance_if_under_2s": 0.70,
        },
        "steadiness_and_noise": {
            "min_harmonic_fraction": 0.03,
            "flux_win_s": 0.025,
            "flux_hop_s": 0.010,
            "max_spectral_flux": 0.45,
            "min_hnr_db": 3.0,
        },
        "soft_warnings": {
            "enable_vowel_warning": True,
            "enable_short_hold_warning": True,
            "short_hold_threshold_s": 1.20,
        },
    }
    if not CONFIG_PATH.exists():
        return defaults
    try:
        import yaml

        loaded = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for k, v in loaded.items():
                if isinstance(v, dict) and k in defaults:
                    defaults[k].update(v)
    except (ImportError, OSError, ValueError) as exc:
        LOGGER.warning("Failed to load %s, using defaults: %s", CONFIG_PATH, exc)
    return defaults


def gate_version() -> str:
    val = os.environ.get("GATE_VERSION", "v2").strip().lower()
    return val if val in ("legacy", "v2") else "v2"


@dataclass(frozen=True)
class GateCheck:
    name: str
    measured: float | int | str | None
    threshold: str
    unit: str
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateResult:
    passed: bool
    outcome: str  # "PASS" | "PASS_WITH_WARNING" | "FAIL"
    reason_code: str
    message: str
    bounds: tuple[int, int] | None
    gate_version: str
    checks: list[GateCheck]
    warning: str = ""

    def to_details(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self.checks]


def _inspect_vowel_checks(
    sound: pm.Sound, pitch: pm.Pitch, start_s: float, end_s: float
) -> tuple[bool, list[GateCheck]]:
    checks: list[GateCheck] = []
    times, x, harmonics, resolved = voiced_frames(sound, pitch)
    n_frames = len(times)
    max_gap = float(np.max(np.diff(times), initial=0.0))
    ok_frames = n_frames >= 12 and max_gap <= 0.25
    checks.append(
        GateCheck("vowel_voiced_frames", n_frames, ">= 12", "frames", n_frames >= 12)
    )
    checks.append(
        GateCheck(
            "vowel_max_gap", round(max_gap, 4), "<= 0.25", "s", max_gap <= 0.25
        )
    )
    if not ok_frames:
        return False, checks

    model = _model()
    logits = ((x - model["mean"]) / model["scale"]) @ model["weights"].T + model["bias"]
    likelihood = np.exp(logits - logits.max(axis=1, keepdims=True))
    support = likelihood[:, list(model["classes"]).index("a")] / likelihood.sum(axis=1)

    f1, f2, _ = np.exp(x[:, 13:16]).T
    r1, r2 = x[:, -2:].T
    open_vowel = (
        (r1 >= 0.25)
        & (r1 <= 0.435)
        & (r2 >= 0.39)
        & (r2 <= 0.63)
        & (f1 >= 510)
        & (f2 / f1 < 2.5)
    )
    plausible_open = (f1 >= 480) & (r1 >= 0.21) & (r2 <= 0.65) & (f2 / f1 <= 2.7)
    matches = (
        plausible_open
        & ((support >= 0.50) | (open_vowel & (support >= 0.10)))
        & (harmonics >= 0.05)
    )
    selected = (times >= start_s) & (times <= end_s)
    interior = (times >= times[0] + 0.10) & (times <= times[-1] - 0.10)
    selected &= interior

    if not selected.any() or not interior.any():
        checks.append(GateCheck("vowel_selected_frames", int(selected.sum()), "> 0", "frames", False))
        return False, checks

    res_mean = float(resolved[selected].mean())
    med_sup = float(np.median(support[selected]))
    match_int = float(matches[interior].mean())
    match_sel = float(matches[selected].mean())
    edges = np.diff(np.r_[False, ~matches[interior], False].astype(int))
    max_fail_run = int((np.where(edges == -1)[0] - np.where(edges == 1)[0]).max(initial=0))

    checks.extend([
        GateCheck("vowel_formant_resolved", round(res_mean, 4), ">= 0.75", "ratio", res_mean >= 0.75),
        GateCheck("vowel_median_p_a", round(med_sup, 4), ">= 0.58", "prob", med_sup >= 0.58),
        GateCheck("vowel_match_interior", round(match_int, 4), ">= 0.80", "ratio", match_int >= 0.80),
        GateCheck("vowel_match_selected", round(match_sel, 4), ">= 0.80", "ratio", match_sel >= 0.80),
        GateCheck("vowel_max_fail_run", max_fail_run, "< 5", "frames", max_fail_run < 5),
        GateCheck("vowel_median_f1", round(float(np.median(f1[selected])), 1), ">= 480", "Hz", float(np.median(f1[selected])) >= 480),
        GateCheck("vowel_median_f2", round(float(np.median(f2[selected])), 1), "info", "Hz", True),
        GateCheck("vowel_frame_step_win", f"{FRAME_STEP}/{FRAME_SECONDS}", "info", "s", True),
    ])

    passed = (
        res_mean >= 0.75
        and med_sup >= 0.58
        and match_int >= 0.80
        and match_sel >= 0.80
        and max_fail_run < 5
    )
    return passed, checks


def evaluate_legacy_gate(
    sample: Any, *, check_hnr: bool = False, bounds: tuple[int, int] | None = None
) -> GateResult:
    """Run the legacy quality gate with full per-check instrumentation."""
    checks: list[GateCheck] = []
    ver = "legacy"

    clip_ok = sample.clipping < 0.005
    checks.append(GateCheck("clipping_fraction", round(float(sample.clipping), 5), "< 0.005", "ratio", clip_ok))
    if not clip_ok:
        msg = f"{sample.clipping:.1%} of frames reach near full scale. Move farther from the microphone or lower the input gain."
        res = GateResult(False, "FAIL", "CLIPPED", msg, None, ver, checks)
        LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
        return res

    rms = float(np.sqrt(np.mean(sample.mono**2)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
    rms_ok = rms >= 10 ** (-50 / 20)
    checks.append(GateCheck("rms_dbfs", round(rms_db, 2), ">= -50.0", "dBFS", rms_ok))
    if not rms_ok:
        msg = "Signal level is too low. Check the microphone input, move closer and sustain a comfortable “ah”."
        res = GateResult(False, "FAIL", "TOO_QUIET", msg, None, ver, checks)
        LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
        return res

    dur_ok = sample.duration >= MIN_VOICED
    checks.append(GateCheck("duration_s", round(float(sample.duration), 3), ">= 0.70", "s", dur_ok))
    if not dur_ok:
        msg = "The clip is too short for a stable voiced segment. Hold one steady “ah” for 2–4 seconds."
        res = GateResult(False, "FAIL", "TOO_SHORT", msg, None, ver, checks)
        LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
        return res

    sound = pm.Sound(sample.mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    voiced = pitch.selected_array["frequency"] > 0
    edges = np.diff(np.r_[False, voiced, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    longest_s = float((ends - starts).max() * STEP) if len(starts) else 0.0
    voiced_ok = bool(len(starts) and longest_s >= MIN_VOICED - 1e-9)
    checks.append(GateCheck("longest_voiced_run_s", round(longest_s, 3), ">= 0.70", "s", voiced_ok))
    if not voiced_ok:
        msg = "Too little continuous voiced sound. Hold one steady “ah” for 2–4 seconds without pauses or whispering."
        res = GateResult(False, "FAIL", "NO_CONTINUOUS_VOICED", msg, None, ver, checks)
        LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
        return res

    if bounds is None:
        best = int(np.argmax(ends - starts))
        start = max(0.0, pitch.xs()[starts[best]] - STEP / 2)
        end = min(sample.duration, pitch.xs()[ends[best] - 1] + STEP / 2)
        center, half = (start + end) / 2, min(3.0, end - start) / 2
        i, j = round((center - half) * sample.rate), round((center + half) * sample.rate)
    else:
        i, j = bounds

    vowel_ok, vowel_checks = _inspect_vowel_checks(sound, pitch, i / sample.rate, j / sample.rate)
    checks.extend(vowel_checks)
    if not vowel_ok:
        msg = "We couldn’t verify a single sustained /a/. " + TIP
        res = GateResult(False, "FAIL", "VOWEL_IDENTITY", msg, (i, j), ver, checks)
        LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
        return res

    if check_hnr:
        seg = pm.Sound(sample.mono[i:j], sampling_frequency=sample.rate)
        values = seg.to_harmonicity_cc(minimum_pitch=FLOOR).values.ravel()
        valid = values[np.isfinite(values) & (values > -200)]
        hnr_mean = float(valid.mean()) if valid.size else -200.0
        hnr_ok = bool(valid.size and hnr_mean >= 3.0)
        checks.append(GateCheck("hnr_cc_mean_db", round(hnr_mean, 2), ">= 3.0", "dB", hnr_ok))
        if not hnr_ok:
            msg = "Too little periodic voice above noise. Try a quieter room and hold a steady “ah”."
            res = GateResult(False, "FAIL", "LOW_HNR", msg, (i, j), ver, checks)
            LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
            return res

    res = GateResult(True, "PASS", "OK", "", (i, j), ver, checks)
    LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
    return res


def evaluate_v2_gate(
    sample: Any, *, check_hnr: bool = False, bounds: tuple[int, int] | None = None
) -> GateResult:
    """Run Option B v2 gate: single steady voiced phonation + soft vowel-quality warning."""
    cfg = load_gate_config()
    lvl = cfg["signal_level"]
    dv = cfg["duration_and_voicing"]
    sn = cfg["steadiness_and_noise"]
    sw = cfg["soft_warnings"]
    checks: list[GateCheck] = []
    ver = "v2"

    mono = sample.mono - float(np.mean(sample.mono)) if lvl["remove_dc_offset"] else sample.mono
    clip_frac = float(np.mean(np.abs(mono) >= float(lvl["clipping_threshold_abs"])))
    const_full_scale = sample.clipping >= float(lvl["max_clipping_fraction"]) and float(np.std(mono)) < 1e-4
    clip_ok = (clip_frac < float(lvl["max_clipping_fraction"])) and not const_full_scale
    checks.append(GateCheck("clipping_fraction", round(max(clip_frac, sample.clipping if const_full_scale else 0.0), 5), f"< {lvl['max_clipping_fraction']}", "ratio", clip_ok))
    if not clip_ok:
        return GateResult(False, "FAIL", "CLIPPED", REASON_MESSAGES["CLIPPED"], None, ver, checks)

    rms = float(np.sqrt(np.mean(mono**2)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-12)))
    no_sound_db = float(lvl["no_sound_rms_dbfs"])
    min_rms_db = float(lvl["min_rms_dbfs"])
    checks.append(GateCheck("rms_dbfs", round(rms_db, 2), f">= {min_rms_db}", "dBFS", rms_db >= min_rms_db))
    if rms_db < no_sound_db:
        return GateResult(False, "FAIL", "NO_SOUND", REASON_MESSAGES["NO_SOUND"], None, ver, checks)
    if rms_db < min_rms_db:
        return GateResult(False, "FAIL", "TOO_QUIET", REASON_MESSAGES["TOO_QUIET"], None, ver, checks)

    min_dur = float(dv["min_clip_duration_s"])
    dur_ok = sample.duration >= min_dur
    checks.append(GateCheck("duration_s", round(float(sample.duration), 3), f">= {min_dur}", "s", dur_ok))
    if not dur_ok:
        return GateResult(False, "FAIL", "TOO_SHORT", REASON_MESSAGES["TOO_SHORT"], None, ver, checks)

    step = float(dv["pitch_step_s"])
    floor = float(dv["pitch_floor_hz"])
    ceiling = float(dv["pitch_ceiling_hz"])
    sound = pm.Sound(mono, sampling_frequency=sample.rate)
    pitch = sound.to_pitch_ac(time_step=step, pitch_floor=floor, pitch_ceiling=ceiling)
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0

    vb = voiced.copy()
    bridge = int(dv["bridge_micro_break_frames"])
    e0 = np.diff(np.r_[True, voiced, True].astype(int))
    for s, e in zip(np.where(e0 == -1)[0], np.where(e0 == 1)[0]):
        if e - s <= bridge:
            vb[s:e] = True

    edges = np.diff(np.r_[False, vb, False].astype(int))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    if not len(starts):
        checks.append(GateCheck("longest_voiced_run_s", 0.0, f">= {dv['min_voiced_run_s']}", "s", False))
        return GateResult(False, "FAIL", "NO_CONTINUOUS_VOICED", REASON_MESSAGES["NO_CONTINUOUS_VOICED"], None, ver, checks)

    runs = (ends - starts) * step
    best = int(np.argmax(runs))
    longest_s = float(runs[best])
    min_voiced = float(dv["min_voiced_run_s"])
    voiced_ok = longest_s >= min_voiced - 1e-9
    checks.append(GateCheck("longest_voiced_run_s", round(longest_s, 3), f">= {min_voiced}", "s", voiced_ok))
    if not voiced_ok:
        return GateResult(False, "FAIL", "NO_CONTINUOUS_VOICED", REASON_MESSAGES["NO_CONTINUOUS_VOICED"], None, ver, checks)

    dominance = longest_s / max(float(runs.sum()), 1e-9)
    min_dom = float(dv["min_dominance_if_under_2s"])
    dom_ok = not (longest_s < 2.0 and dominance < min_dom)
    checks.append(GateCheck("voiced_dominance", round(dominance, 3), f">= {min_dom} if <2s", "ratio", dom_ok))
    if not dom_ok:
        return GateResult(False, "FAIL", "MULTIPLE_PHONATIONS", REASON_MESSAGES["MULTIPLE_PHONATIONS"], None, ver, checks)

    if bounds is None:
        seg_s = max(0.0, pitch.xs()[starts[best]] - step / 2)
        seg_e = min(sample.duration, pitch.xs()[ends[best] - 1] + step / 2)
        center, half = (seg_s + seg_e) / 2, min(float(dv["max_analysis_window_s"]), seg_e - seg_s) / 2
        i, j = round((center - half) * sample.rate), round((center + half) * sample.rate)
    else:
        i, j = bounds

    seg = mono[i:j]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sample.rate)
    seg_f0 = f0[starts[best]:ends[best]]
    med_f0 = float(np.median(seg_f0[seg_f0 > 0]))
    harm_frac = float(spec[np.abs(freqs - med_f0) > 25.0].sum() / max(spec.sum(), 1e-30))
    harm_ok = harm_frac >= float(sn["min_harmonic_fraction"])
    checks.append(GateCheck("harmonic_fraction", round(harm_frac, 4), f">= {sn['min_harmonic_fraction']}", "ratio", harm_ok))
    if not harm_ok:
        return GateResult(False, "FAIL", "NON_VOICE_TONE", REASON_MESSAGES["NON_VOICE_TONE"], (i, j), ver, checks)

    n_win = max(64, int(float(sn["flux_win_s"]) * sample.rate))
    hop = max(32, int(float(sn["flux_hop_s"]) * sample.rate))
    if len(seg) >= n_win + hop:
        idx = np.arange(0, len(seg) - n_win, hop)[:, None] + np.arange(n_win)
        mag = np.abs(np.fft.rfft(seg[idx] * np.hanning(n_win), axis=1))
        mag /= np.maximum(np.linalg.norm(mag, axis=1, keepdims=True), 1e-12)
        flux = float(np.mean(np.linalg.norm(np.diff(mag, axis=0), axis=1)))
        flux_ok = flux <= float(sn["max_spectral_flux"])
        checks.append(GateCheck("spectral_flux", round(flux, 4), f"<= {sn['max_spectral_flux']}", "norm", flux_ok))
        if not flux_ok:
            return GateResult(False, "FAIL", "UNSTEADY_OR_SPEECH", REASON_MESSAGES["UNSTEADY_OR_SPEECH"], (i, j), ver, checks)

    if check_hnr:
        hnr_vals = pm.Sound(seg, sampling_frequency=sample.rate).to_harmonicity_cc(minimum_pitch=floor).values.ravel()
        valid_hnr = hnr_vals[np.isfinite(hnr_vals) & (hnr_vals > -200)]
        hnr_mean = float(valid_hnr.mean()) if valid_hnr.size else -200.0
        hnr_ok = bool(valid_hnr.size and hnr_mean >= float(sn["min_hnr_db"]))
        checks.append(GateCheck("hnr_cc_mean_db", round(hnr_mean, 2), f">= {sn['min_hnr_db']}", "dB", hnr_ok))
        if not hnr_ok:
            return GateResult(False, "FAIL", "LOW_HNR", REASON_MESSAGES["LOW_HNR"], (i, j), ver, checks)

    # Soft warnings (never hard-block)
    warnings: list[str] = []
    reason_code = "OK"
    if sw["enable_vowel_warning"]:
        vowel_ok, vowel_checks = _inspect_vowel_checks(sound, pitch, i / sample.rate, j / sample.rate)
        checks.extend(vowel_checks)
        if not vowel_ok:
            reason_code = "ATYPICAL_VOWEL_QUALITY"
            warnings.append(REASON_MESSAGES["ATYPICAL_VOWEL_QUALITY"])
    if sw["enable_short_hold_warning"] and longest_s < float(sw["short_hold_threshold_s"]):
        if reason_code == "OK":
            reason_code = "SHORT_HOLD_WARNING"
        warnings.append(REASON_MESSAGES["SHORT_HOLD_WARNING"])

    outcome = "PASS_WITH_WARNING" if warnings else "PASS"
    res = GateResult(True, outcome, reason_code, "", (i, j), ver, checks, warning=" ".join(warnings))
    LOGGER.info("gate=%s outcome=%s reason=%s", ver, res.outcome, res.reason_code)
    return res


def evaluate_gate(
    sample: Any, *, check_hnr: bool = False, bounds: tuple[int, int] | None = None
) -> GateResult:
    """Dispatch to legacy or v2 gate according to GATE_VERSION."""
    if gate_version() == "v2":
        return evaluate_v2_gate(sample, check_hnr=check_hnr, bounds=bounds)
    return evaluate_legacy_gate(sample, check_hnr=check_hnr, bounds=bounds)

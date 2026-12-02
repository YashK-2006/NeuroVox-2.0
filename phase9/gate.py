"""Instrumented quality-gate evaluation with rollback switch (legacy | v2)."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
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

STEP = 0.01
FLOOR, CEILING = 60.0, 600.0
MIN_VOICED = 0.7


def gate_version() -> str:
    val = os.environ.get("GATE_VERSION", "legacy").strip().lower()
    return val if val in ("legacy", "v2") else "legacy"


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

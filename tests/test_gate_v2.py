"""Synthetic regression tests for Phase 4/5 v2 quality gate."""

import io
import os
import unittest

import numpy as np
import soundfile as sf

from phase9.acoustics import decode
from phase9.gate import evaluate_legacy_gate, evaluate_v2_gate
from phase9.motor_demo import predict
from phase9.test_acoustics import synthetic_vowel, wav


def _resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y
    n_out = round(len(y) * sr_out / sr_in)
    return np.interp(
        np.linspace(0, 1, n_out, endpoint=False),
        np.linspace(0, 1, len(y), endpoint=False),
        y,
    )


class GateV2RegressionTests(unittest.TestCase):
    def test_valid_durations_and_sample_rates_pass(self) -> None:
        for sec in (2.0, 2.5, 3.0, 4.0):
            base = synthetic_vowel(145, seconds=sec)
            for sr in (16000, 44100, 48000, 96000):
                y = _resample(base, 16000, sr)
                res = evaluate_v2_gate(decode(wav(y, rate=sr)), check_hnr=True)
                self.assertTrue(res.passed, msg=f"sec={sec} sr={sr} failed: {res.reason_code}")
                self.assertEqual(res.outcome, "PASS")

    def test_stereo_24bit_and_dc_offset_handled(self) -> None:
        base = _resample(synthetic_vowel(150, seconds=2.5), 16000, 48000)
        buf = io.BytesIO()
        sf.write(buf, np.column_stack([base, base]), 48000, format="WAV", subtype="PCM_24")
        res = evaluate_v2_gate(decode(buf.getvalue()), check_hnr=True)
        self.assertTrue(res.passed)

        dc = synthetic_vowel(150, seconds=2.5) * 0.2 + 0.85
        res_dc = evaluate_v2_gate(decode(wav(dc)), check_hnr=True)
        self.assertTrue(res_dc.passed)

    def test_other_vowels_warn_never_hard_block(self) -> None:
        for fmt in ((350, 2200, 2900), (300, 800, 2300), (450, 2100, 2800)):
            res = evaluate_v2_gate(decode(wav(synthetic_vowel(150, formants=fmt, seconds=2.2))), check_hnr=True)
            self.assertTrue(res.passed)
            self.assertEqual(res.outcome, "PASS_WITH_WARNING")
            self.assertEqual(res.reason_code, "ATYPICAL_VOWEL_QUALITY")

    def test_gross_failures_blocked_with_specific_codes(self) -> None:
        rng = np.random.default_rng(42)
        a = synthetic_vowel(150, seconds=2.0)
        cases = [
            (np.zeros(32000), "NO_SOUND"),
            (a * 0.004, "TOO_QUIET"),
            (np.clip(a * 12.0, -1.0, 1.0), "CLIPPED"),
            (synthetic_vowel(150, seconds=0.45), "TOO_SHORT"),
            (rng.normal(0, 0.08, 32000), "NO_CONTINUOUS_VOICED"),
            (0.2 * np.sin(2 * np.pi * 150 * np.arange(32000) / 16000), "NON_VOICE_TONE"),
            (np.r_[synthetic_vowel(150, seconds=0.80), np.zeros(9600), synthetic_vowel(150, seconds=0.80)], "MULTIPLE_PHONATIONS"),
        ]
        for y, expected_code in cases:
            res = evaluate_v2_gate(decode(wav(y)), check_hnr=True)
            self.assertFalse(res.passed, msg=f"Expected fail for {expected_code}")
            self.assertEqual(res.reason_code, expected_code)

    def test_determinism_and_scoring_invariance(self) -> None:
        audio = wav(synthetic_vowel(155, seconds=2.5))
        s = decode(audio)
        r1 = evaluate_v2_gate(s, check_hnr=True)
        r2 = evaluate_v2_gate(s, check_hnr=True)
        self.assertEqual(r1.outcome, r2.outcome)
        self.assertEqual(r1.bounds, r2.bounds)
        self.assertEqual(evaluate_legacy_gate(s, check_hnr=True).bounds, r1.bounds)

        prev = os.environ.get("GATE_VERSION")
        try:
            os.environ["GATE_VERSION"] = "legacy"
            p_leg = predict(audio, "test-user")
            os.environ["GATE_VERSION"] = "v2"
            p_v2 = predict(audio, "test-user")
            self.assertEqual(p_leg["motor_updrs"], p_v2["motor_updrs"])
        finally:
            if prev is None:
                os.environ.pop("GATE_VERSION", None)
            else:
                os.environ["GATE_VERSION"] = prev


if __name__ == "__main__":
    unittest.main()

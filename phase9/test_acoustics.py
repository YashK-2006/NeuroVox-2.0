import unittest
from io import BytesIO

import numpy as np
import soundfile as sf

from phase9.acoustics import Retake, analyze, decode
from phase9.study import study_rows


def wav(y, rate=16000):
    b = BytesIO()
    sf.write(b, y, rate, format="WAV", subtype="PCM_16")
    return b.getvalue()


def synthetic_vowel(f0=150, formants=(730, 1170, 2450), seconds=2):
    rate = 16000
    t = np.arange(round(seconds * rate)) / rate
    harmonics = np.arange(1, int(7500 / f0) + 1)
    hz = harmonics * f0
    gain = 0.05 / harmonics
    for center, width, weight in zip(
        (*formants, 3500), (65, 85, 115, 150), (0.25, 0.16, 0.045, 0.008), strict=True
    ):
        gain = gain + weight * np.exp(-0.5 * ((hz - center) / width) ** 2)
    y = np.sin(2 * np.pi * t[:, None] * hz) @ gain
    return 0.3 * y / np.max(abs(y))


class AcousticTests(unittest.TestCase):
    def test_limited_wav_input(self):
        for raw in (
            b"",
            b"non-audio",
            b"RIFFbroken",
            wav(np.zeros(31 * 16000)),
            wav(np.zeros((16000, 3))),
            wav(np.zeros(16000), 4000),
        ):
            with self.subTest(size=len(raw)), self.assertRaises(Retake):
                decode(raw)

    def test_retake_reasons(self):
        rng = np.random.default_rng(42)
        for y, reason in [
            (np.zeros(16000), "No sound|too low"),
            (np.ones(16000), "clipped|full scale"),
            (rng.normal(0, 0.1, 1600), "too short"),
            (rng.normal(0, 0.08, 32000), "steady voiced|continuous voiced"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(Retake, reason):
                analyze(decode(wav(y)))

    def test_segment_and_scale(self):
        sound = synthetic_vowel(160) + np.random.default_rng(42).normal(0, 0.001, 32000)
        sample = decode(wav(np.r_[np.zeros(16000), sound, np.zeros(8000)]))
        a = analyze(sample)
        self.assertGreater(a["start"], 0.94)
        self.assertLess(a["end"], 3.06)
        self.assertEqual(a["start"], a["start_sample"] / sample.rate)
        self.assertEqual(a["end"], a["end_sample"] / sample.rate)
        measured = {r["name"]: r["value"] for r in a["rows"]}
        self.assertLess(measured["Jitter"], 1)
        self.assertGreater(measured["HNR"], 20)
        # Arithmetic mean of the framewise inverse ratios >= geometric mean.
        self.assertGreaterEqual(measured["NHR"], 10 ** (-measured["HNR"] / 10) - 1e-12)
        self.assertEqual(len(measured), 13)

    def test_only_a_reaches_measurement(self):
        import os

        a = synthetic_vowel()
        i = synthetic_vowel(formants=(350, 2200, 2900))
        u = synthetic_vowel(formants=(300, 800, 2300))
        tone = 0.2 * np.sin(2 * np.pi * 150 * np.arange(len(a)) / 16000)
        # Under legacy mode, other vowels are hard-blocked; under v2, tone and multi-phonation are blocked.
        prev = os.environ.get("GATE_VERSION")
        try:
            os.environ["GATE_VERSION"] = "legacy"
            for sound in (
                synthetic_vowel(formants=(450, 2100, 2800)),  # /e/
                synthetic_vowel(formants=(470, 880, 2600)),  # /o/
                i,
                u,
                tone,
                np.r_[a, i],
                np.r_[u, a],
                np.r_[a, np.zeros(16000), a],
            ):
                with (
                    self.subTest(length=len(sound)),
                    self.assertRaisesRegex(Retake, "single sustained /a/"),
                ):
                    analyze(decode(wav(sound)))
        finally:
            if prev is None:
                os.environ.pop("GATE_VERSION", None)
            else:
                os.environ["GATE_VERSION"] = prev
        for hz in (131, 161):
            self.assertEqual(len(analyze(decode(wav(synthetic_vowel(hz))))["rows"]), 13)

    def test_historical_cohorts(self):
        rows = study_rows()
        self.assertEqual(
            [(x["partition"], x["task"]) for x in rows],
            [
                ("test", "T1"),
                ("test", "T2"),
                ("validation", "T1"),
                ("validation", "T2"),
            ],
        )
        self.assertEqual([x["patients"] for x in rows], ["13", "13", "4", "4"])


if __name__ == "__main__":
    unittest.main()

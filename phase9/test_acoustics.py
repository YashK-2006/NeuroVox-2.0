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
            (np.zeros(16000), "too low"),
            (np.ones(16000), "full scale"),
            (rng.normal(0, 0.1, 1600), "too short"),
            (rng.normal(0, 0.08, 32000), "continuous voiced"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(Retake, reason):
                analyze(decode(wav(y)))

    def test_segment_and_scale(self):
        t = np.arange(32000) / 16000
        sound = 0.18 * np.sin(2 * np.pi * 160 * t) + 0.002 * np.random.default_rng(
            42
        ).normal(size=len(t))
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

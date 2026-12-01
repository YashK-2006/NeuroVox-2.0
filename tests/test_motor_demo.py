"""UI-contract tests only. Synthetic audio never represents a clinical participant."""

import unittest
from datetime import UTC, datetime, timedelta

import numpy as np

from phase9.motor_demo import predict
from phase9.test_acoustics import synthetic_vowel, wav


class MotorDemoTests(unittest.TestCase):
    def test_gate_failure_has_no_score(self):
        for audio in (
            b"invalid",
            wav(np.zeros(32000)),
            wav(np.ones(32000)),
            wav(synthetic_vowel(seconds=0.3)),
            wav(np.random.default_rng(2).normal(0, 0.2, 32000)),
        ):
            with self.subTest(size=len(audio)):
                response = predict(audio, "test-context")
                self.assertFalse(response["quality"]["passed"])
                self.assertTrue(response["quality"]["issues"])
                self.assertIsNone(response["motor_updrs"])
                self.assertIsNone(response["interval"])
                self.assertFalse(response["history"])

    def test_only_past_points_can_supply_change(self):
        now = datetime(2026, 1, 1, tzinfo=UTC)
        audio = wav(synthetic_vowel())
        first = predict(audio, "test-context", now=now)
        self.assertTrue(first["model_version"].startswith("stub"))
        self.assertFalse(first["change_28d"]["available"])
        second = predict(
            audio, "test-context", first["history"], now=now + timedelta(days=28)
        )
        self.assertEqual(second["change_28d"], {"available": True, "value": 0})
        self.assertEqual(len(second["history"]), 2)
        self.assertEqual(len(first["history"]), 1)
        self.assertLess(second["interval"]["lower"], second["motor_updrs"])
        self.assertGreater(second["interval"]["upper"], second["motor_updrs"])
        self.assertEqual(len(second["top_features"]), 3)
        earlier = predict(
            audio, "test-context", second["history"], now=now - timedelta(days=28)
        )
        self.assertFalse(earlier["change_28d"]["available"])
        self.assertEqual(len(earlier["history"]), 1)

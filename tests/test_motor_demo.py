"""Contract tests for acoustic UPDRS severity and explainable symptom prediction."""

import unittest
from datetime import UTC, datetime, timedelta

import numpy as np

from phase9.motor_demo import VERSION, predict
from phase9.test_acoustics import synthetic_vowel, wav


class MotorDemoTests(unittest.TestCase):
    def test_gate_failure_has_no_score(self) -> None:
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
                self.assertEqual(response["symptoms"], [])
                self.assertFalse(response["history"])

    def test_only_past_points_can_supply_change(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=UTC)
        rng = np.random.default_rng(42)
        audio = wav(synthetic_vowel(155) + rng.normal(0, 0.002, 32000))
        first = predict(audio, "test-context", now=now)
        self.assertEqual(first["model_version"], VERSION)
        self.assertTrue(first["quality"]["passed"])
        self.assertFalse(first["change_28d"]["available"])
        self.assertGreaterEqual(first["motor_updrs"], 0.0)
        self.assertLessEqual(first["motor_updrs"], first["scale_max"])
        self.assertEqual(len(first["symptoms"]), 6)
        for item in first["symptoms"]:
            self.assertGreaterEqual(item["probability"], 0.0)
            self.assertLessEqual(item["probability"], 1.0)
            self.assertTrue(item["explanation"])
            self.assertEqual(len(item["drivers"]), 3)

        second = predict(
            audio, "test-context", first["history"], now=now + timedelta(days=28)
        )
        self.assertEqual(second["change_28d"], {"available": True, "value": 0.0})
        self.assertEqual(len(second["history"]), 2)
        self.assertEqual(len(first["history"]), 1)
        self.assertLessEqual(second["interval"]["lower"], second["motor_updrs"])
        self.assertGreater(second["interval"]["upper"], second["motor_updrs"])
        self.assertEqual(len(second["top_features"]), 8)
        earlier = predict(
            audio, "test-context", second["history"], now=now - timedelta(days=28)
        )
        self.assertFalse(earlier["change_28d"]["available"])
        self.assertEqual(len(earlier["history"]), 1)

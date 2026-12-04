"""Check the native PiPER dispatch and its canonical fallback after building the kernel."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.piper_motion_tail import optimized, second
from experiments.piper_screening import frozen
from experiments.piper_transfer import planner


class NativePlannerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (second._location() / "build.json").exists():
            raise unittest.SkipTest("Build the optional native PiPER checker to exercise its dispatch")
        cls.meta = second.require_native()
        cls.inputs = frozen.inputs_from(frozen.read_lines(frozen.DATA / "replans.jsonl.gz")[25])

    def assert_choice(self, actual, expected):
        self.assertEqual(actual.horizon, expected.horizon)
        self.assertEqual(np.float64(actual.objective).tobytes(), np.float64(expected.objective).tobytes())
        self.assertEqual(actual.commands.shape, expected.commands.shape)
        self.assertEqual(actual.commands.tobytes(), expected.commands.tobytes())

    def test_native_path_certifies_a_motion_stop(self):
        actual, detail = second.solve_native(self.inputs)
        expected, legacy = optimized.solve(self.inputs)
        self.assert_choice(actual, expected)
        self.assertTrue(detail["native_dispatch"])
        self.assertTrue(detail["gate_open"])
        self.assertEqual(detail["stop_before"], legacy["stop_before"])
        self.assertGreater(detail["lower_at_stop"], detail["upper_at_stop"])

    def test_changed_weights_are_handled_by_canonical_scan(self):
        with patch.object(planner, "TIME_PRICE", 0.0175):
            actual, detail = second.solve_native(self.inputs)
            expected = planner.scan(**self.inputs)
        self.assertFalse(detail["native_dispatch"])
        self.assertEqual(len(actual.candidates), len(planner.HORIZONS))
        self.assert_choice(actual, expected)

    def test_non_native_array_like_preserves_the_complete_solution(self):
        inputs = self.inputs | dict(mass=self.inputs["mass"].tolist())
        actual, detail = second.solve_native(inputs)
        self.assertFalse(detail["native_dispatch"])
        self.assert_choice(actual, planner.scan(**inputs))

    def test_unsupported_lifted_coefficients_disable_stopping(self):
        inputs = self.inputs | dict(torque_limits=10 * self.inputs["torque_limits"])
        actual, detail = second.solve_native(inputs)
        self.assertTrue(detail["native_dispatch"])
        self.assertTrue(detail["gate_open"])
        self.assertIsNone(detail["stop_before"])
        self.assertEqual(len(actual.candidates), len(planner.HORIZONS))
        self.assert_choice(actual, planner.scan(**inputs))


if __name__ == "__main__":
    unittest.main()

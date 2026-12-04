"""Exercise equivalence of the combined PiPER validator and its canonical fallback."""
import ctypes
import platform
import unittest
from unittest.mock import patch

import numpy as np

from experiments.piper_direct_fallback import frontend, planner as policy
from experiments.piper_motion_tail import second
from experiments.piper_no_gain import planner as previous
from experiments.piper_transfer import planner


def observation():
    return dict(q=np.zeros(6), dq=np.zeros(6), mass=np.eye(6), bias=np.zeros(6),
                damping=np.ones(6), q_ref=np.zeros((13, 6)), dq_ref=np.zeros((13, 6)),
                joint_limits=np.tile([-2., 2.], (6, 1)), torque_limits=np.tile([-8., 8.], (6, 1)),
                dt=0.02, horizons=planner.HORIZONS)


class DirectFallbackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (second._location() / "build.json").exists():
            raise unittest.SkipTest("Build the published native certificate checker first")
        frontend.require_native()
        second.require_native()

    def assert_decision(self, actual, reference):
        self.assertEqual(actual.horizon, reference.horizon)
        self.assertEqual(np.float64(actual.objective).tobytes(), np.float64(reference.objective).tobytes())
        self.assertEqual(actual.commands.shape, reference.commands.shape)
        self.assertEqual(actual.commands.tobytes(), reference.commands.tobytes())

    def test_direct_scan_consumes_validated_input_once(self):
        x = observation()
        x["q_ref"][-1, 2] = 0.1
        expected = planner.scan(**x)
        with patch.object(planner, "_array", side_effect=AssertionError("repeated array validation")), \
                patch.object(planner, "_solve_horizon", wraps=planner._solve_horizon) as candidate:
            for solve in (policy.solve_full, policy.solve):
                candidate.reset_mock()
                plan, info = solve(x)
                self.assertTrue(info["native_dispatch"])
                self.assertFalse(info["gate_open"])
                self.assertEqual(candidate.call_count, 9)
                self.assertEqual(plan.candidates, expected.candidates)
                self.assert_decision(plan, expected)

    def test_hold_uses_unchanged_strict_certificate(self):
        x = observation()
        old, old_info = previous.solve(x)
        current, info = policy.solve(x)
        self.assert_decision(current, old)
        for name in ("gate_open", "solved", "stop_before", "upper_at_stop", "lower_at_stop"):
            self.assertEqual(info[name], old_info[name])
        self.assertGreater(info["lower_at_stop"], info["upper_at_stop"])

    def test_full_fallback_preserves_alternative_grids_and_array_conversions(self):
        for key, value in (("q", [0.] * 6), ("q", np.zeros(6).astype("datetime64[s]")),
                           ("dq_ref", np.zeros((13, 6), dtype=">f8")), ("horizons", (4, 12))):
            with self.subTest(key=key):
                x = observation() | {key: value}
                old = planner.scan(**x)
                plan, info = policy.solve(x)
                self.assertFalse(info["gate_open"])
                self.assertFalse(info["native_dispatch"])
                self.assertEqual(plan.candidates, old.candidates)
                self.assert_decision(plan, old)

    def test_invalid_observations_take_canonical_error_path(self):
        def entry(name, index, value):
            x = observation()
            x[name][index] = value
            return x

        for x in (entry("mass", (0, 1), np.nextafter(1e-12, np.inf)),
                  entry("damping", 1, -1.), entry("joint_limits", (2, 1), -2.),
                  entry("torque_limits", (4, 1), -9.), entry("q_ref", (5, 0), np.nan),
                  entry("dq", 3, np.inf), observation() | {"dt": 0.},
                  observation() | {"horizons": tuple(map(float, planner.HORIZONS))}):
            with self.assertRaises(ValueError) as old:
                planner.scan(**x)
            with self.assertRaises(ValueError) as new:
                policy.solve(x)
            self.assertEqual(str(old.exception), str(new.exception))

    def test_directed_rounding_uses_canonical_validator(self):
        lib = ctypes.CDLL(None)
        mode = {"x86_64": 0x800, "aarch64": 0x400000, "arm64": 0x400000}.get(platform.machine())
        if not hasattr(lib, "fesetround") or mode is None:
            self.skipTest("No known FE_UPWARD setting for this runtime")
        x = observation()
        x["mass"][0, 1], x["mass"][1, 0] = 1e-12, -1e-29
        original = lib.fegetround()
        try:
            if lib.fesetround(mode) != 0:
                self.skipTest("FE_UPWARD unavailable")
            with self.assertRaises(ValueError) as canonical_error:
                planner.scan(**x)
            for solve in (policy.solve_full, policy.solve):
                with self.assertRaises(ValueError) as actual:
                    solve(x)
                self.assertEqual(str(canonical_error.exception), str(actual.exception))
        finally:
            lib.fesetround(original)

    def test_first_row_bypass_uses_strict_inequality_and_preserves_gate(self):
        x = observation()
        x["q_ref"][-1, 0] = 0.1
        args = [x[k] for k in ("q", "dq", "mass", "bias", "damping", "q_ref", "dq_ref",
                                "joint_limits", "torque_limits")]
        k = frontend.load()[0]
        exact = k.validate(True, x["dt"], *args)
        self.assertGreater(exact, policy.THRESHOLD)
        self.assertEqual(k.validate(True, x["dt"], *args, exact), exact)
        self.assertEqual(k.validate(True, x["dt"], *args, np.nextafter(exact, 0.0)), np.inf)
        # Moving later axes may push the full ratio over threshold even when row zero is zero.
        x["q_ref"][-1, 0], x["q_ref"][-1, 3] = 0.0, 0.1
        self.assertEqual(k.validate(True, x["dt"], *args, policy.THRESHOLD),
                         k.validate(True, x["dt"], *args))
        # Huge finite observations and subnormal dt can produce NaN or infinity in
        # the original hint; verify the resulting admission decision in each case.
        x["q_ref"][-1, 0] = np.finfo(float).max
        for dt in (np.nextafter(0., 1.), 0.02, 1.01):
            old = second._load()[0].effort(x["mass"], x["q_ref"], x["dq_ref"], dt)
            short = k.validate(True, dt, *args, policy.THRESHOLD)
            self.assertEqual(0. <= old <= policy.THRESHOLD, 0. <= short <= policy.THRESHOLD)

    def test_feature_bits_equal_for_different_strides_and_symmetry_boundary(self):
        x = observation()
        x["mass"][0, 1] = 1e-12
        x["mass"] = np.asfortranarray(x["mass"])
        rng = np.random.default_rng(2241)
        x["q_ref"] = rng.normal(size=(26, 6))[::2, ::-1]
        x["dq_ref"] = rng.normal(size=(13, 6))[::-1]
        kernel = frontend.load()[0]
        for dt in (0.02, np.float64(0.1), 1.01):
            x["dt"] = dt
            fields = [x[k] for k in ("q", "dq", "mass", "bias", "damping", "q_ref", "dq_ref",
                                     "joint_limits", "torque_limits")]
            feature = kernel.validate(True, dt, *fields)
            old = second._load()[0].effort(x["mass"], x["q_ref"], x["dq_ref"], dt)
            self.assertEqual(np.float64(feature).tobytes(), np.float64(old).tobytes())
            self.assertIs(kernel.validate(False, dt, *fields), True)
        # The next representable off-diagonal asymmetry must drop out of the fast path.
        x["mass"][0, 1] = np.nextafter(1e-12, np.inf)
        self.assertIsNone(kernel.validate(True, x["dt"], *fields))

"""Regression checks for causal stage reuse and feedback in the Scout tracking solver."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Scout runtime unavailable")
class ScoutCourseNativeTest(unittest.TestCase):
    def test_new_observation_and_incremental_stage_access(self):
        from experiments.scout_return_course import fast_solver
        from experiments.scout_return_course import run as course

        states, raw, _ = course.build_reference()
        with TemporaryDirectory() as build:
            if not fast_solver.prepare_native(Path(build)):
                self.skipTest("Scout C99 kernel unavailable")
            solver = fast_solver.CourseSolver(states, raw)
            self.assertEqual(solver.jacobians_formed, 0)
            seen = set()
            k = 252
            small_error = np.array([.05, -.02, .012, .08, .05])
            larger_error = np.array([.6, -.12, .2, -.2, .08])
            horizons = []
            for offset, release, mode in ((small_error, k, "prefix"),
                                          (larger_error, k, "prefix"),
                                          (larger_error, k, "full"),
                                          (small_error, k+1, "full")):
                observation = states[release] + offset
                expected, target = course.solve(observation, states, raw, release, mode)
                actual, command = solver.solve(observation, release, mode)
                self.assertEqual((actual.horizon, actual.scanned), (expected.horizon, expected.scanned))
                np.testing.assert_allclose(
                    (actual.cost, actual.prefix_cost, actual.future_lower_bound),
                    (expected.cost, expected.prefix_cost, expected.future_lower_bound),
                    atol=1e-11, rtol=1e-12)
                np.testing.assert_allclose(command, target, atol=1e-11, rtol=0)
                seen.update(range(release, release+actual.scanned))
                self.assertEqual(solver.jacobians_formed, len(seen))
                horizons.append(actual.horizon)
            self.assertNotEqual(horizons[0], horizons[1])
            self.assertEqual(solver.fallback_calls, 0)

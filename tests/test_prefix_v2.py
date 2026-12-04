"""Decision and fixed-point checks that are independent of recorded timings."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from reproduction.prefix_v2 import _Objective, solve_prefix_v2
from reproduction.quadrotor_benchmark import solve_prefix_fast


HOP = Path(os.environ.get("HOP", "upstream_hop")).resolve()


@unittest.skipUnless((HOP / "ddp.py").is_file(), "set HOP to the pinned tutorial")
class NonlinearV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(HOP))
        cls.addClassCleanup(sys.path.remove, str(HOP))

    def test_strict_line_search_agrees_near_ties_and_wrapped_angles(self):
        rng = np.random.default_rng(17)
        inputs = rng.normal(size=(13, 1))
        states = rng.normal(size=(14, 2))
        states[:, 1] += 3.5
        for Q in (np.diag([0.4, 1.6]), np.array([[1., .35], [.35, 2.]])):
            objective = _Objective(np.zeros(2), np.zeros(1), Q, np.eye(1), 3.5, .01, [1])
            current = objective.cost(states, inputs, 13)
            for step in (1.0, np.nextafter(1., 0.), 0.9999, 1.01):
                trial = states * step
                expected = objective.scalar(trial, inputs, 13) < objective.scalar(states, inputs, 13)
                self.assertEqual(objective.improves(states, inputs, trial, inputs, 13, current), expected)

    def test_identical_nominal_makes_later_outer_passes_redundant(self):
        x = np.zeros(1)
        Q = R = np.eye(1)
        def transition(x, u):
            return x + u
        args = (transition, x, x, x, Q, R, Q, .1, 20, 3, 20)
        ref = solve_prefix_fast(*args, max_iter=6, wrap_idx=[])
        fast = solve_prefix_v2(*args, max_iter=6, wrap_idx=[])
        self.assertEqual(ref["T_hist"], fast["T_hist"])
        self.assertEqual(fast["T_hist"], [])
        self.assertEqual(ref["attempted_horizons"], fast["attempted_horizons"] * 7)
        self.assertEqual(fast["passes_skipped"], 6)
        self.assertEqual(fast["jacobian_evaluations"], 1)
        self.assertEqual(sum(fast["scanned"]), fast["jacobian_cache_hits"] + 1)
        self.assertEqual(ref["T_star"], fast["T_star"])
        np.testing.assert_array_equal(ref["U"], fast["U"])
        np.testing.assert_array_equal(ref["X"], fast["X"])

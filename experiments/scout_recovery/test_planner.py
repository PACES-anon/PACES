"""Regression tests for first-step reachability, strict candidate repair and mode equivalence."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

import numpy as np

from experiments.adaptive_reach import gate
from experiments.adaptive_reach.planner import Prepared as Legacy
from experiments.multistep_reach import scout
from .planner import (RecoveryPrepared, UnrecoverableWheel, UnresolvedBoundary, _interval,
                      _repair, _violation)


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = replace(scout.cases()[1], cap=9)  # 1 m/s²
        cls.solver = RecoveryPrepared(cls.case)

    def observation(self, left, right):
        return replace(self.case, x0=np.array([.23, .14, left, right, left, right]))

    def test_interior_request_reproduces_legacy_candidate_costs(self):
        case = self.observation(.11, -.13)
        old = Legacy(case, scout).plan(case, "full")
        new = self.solver.plan(case, "full")
        self.assertEqual(new["candidates"], old["candidates"])
        np.testing.assert_array_equal(new["queue"], old["queue"])
        self.assertEqual(new["repaired_candidates"], 0)

    def test_repaired_rollout_starts_at_measurement_and_preserves_boxes(self):
        for left, right in ((.751, -.749), (-.849, .849)):
            case = self.observation(left, right)
            proposed = np.zeros((case.cap, 2))
            proposed[2] = (1.00000001, -1.00000001)
            controls, states = _repair(case, proposed)
            np.testing.assert_array_equal(states[0], case.x0)
            for i, u in enumerate(controls):
                np.testing.assert_array_equal(states[i+1], case.A @ states[i] + case.B @ u)
            self.assertEqual(_violation(case, controls, states), 0.)
            result = self.solver.plan(case, "full")
            for method in ("paces", "always", "adaptive"):
                early = self.solver.plan(case, method, gate.enable)
                self.assertEqual(early["T"], result["T"])
                self.assertEqual(early["J"], result["J"])
                np.testing.assert_array_equal(early["queue"], result["queue"])
                for t, lower in early["bounds"].items():
                    truth = min(j for h, j in result["candidates"].items() if h > t)
                    self.assertLessEqual(lower, truth+1e-8*max(1., abs(truth)))

    def test_infeasible_first_step_and_nonrepresentable_endpoint_are_distinct(self):
        for pair in ((.851, 0.), (-.851, .21), (.42, -.86)):
            with self.assertRaises(UnrecoverableWheel):
                self.solver.plan(self.observation(*pair), "full")
        # Requiring 3a = 1 gives a mathematical singleton containing no binary64 float.
        with self.assertRaises(UnresolvedBoundary):
            _interval(0., -1., 1., -1., 1., 1., 1., 1., 3.)
        self.assertEqual(_interval(0., -1., 1., -1., 1., 1., 1., 1., 2.), (.5, .5))

    def test_diagnostics_are_per_request(self):
        cases = [self.observation(.849, -.849), self.observation(.02, -.08)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda c: self.solver.plan(c, "full"), cases))
        self.assertGreater(results[0]["repaired_candidates"], 0)
        self.assertEqual(results[1]["repaired_candidates"], 0)


if __name__ == "__main__":
    unittest.main()

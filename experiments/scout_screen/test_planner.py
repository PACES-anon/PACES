"""Independent checks on candidate pruning, ties, fixed operators and recovery."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.multistep_reach import scout
from experiments.scout_recovery.planner import RecoveryPrepared, UnrecoverableWheel
from .planner import ScreenPrepared


class ScreenTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = replace(scout.cases()[1], cap=25)
        cls.screen = ScreenPrepared(cls.case)
        cls.full = RecoveryPrepared(cls.case)

    def verify(self, state):
        case = replace(self.case, x0=np.asarray(state))
        oracle = self.full.plan(case, "full")
        for mode in ("screen_static", "screen"):
            plan = self.screen.plan(case, mode)
            self.assertEqual(plan["T"], oracle["T"])
            self.assertEqual(plan["J"], oracle["J"])
            np.testing.assert_array_equal(plan["queue"], oracle["queue"])
            seen = plan["candidates"]
            self.assertEqual(plan["qps"], len(seen))
            self.assertEqual(plan["screened"]+plan["qps"], case.cap-case.first+1)
            for t, cost in oracle["candidates"].items():
                self.assertLessEqual(plan["horizon_lowers"][t], cost+1e-8*max(1., abs(cost)))
                if t not in seen:
                    self.assertGreater(plan["horizon_lowers"][t], plan["J"]+plan["guard"])
                else:
                    self.assertEqual(seen[t], cost)
        return plan

    def test_stationary_shortcut_checks_the_real_candidate(self):
        plan = self.verify(np.zeros(6))
        self.assertEqual(plan["qps"], 1)
        self.assertFalse(plan["reach_enabled"])

    def test_hard_acceleration_and_overspeed(self):
        self.verify([-.9, .01, .01, -.02, .01, -.02])
        self.verify([.23, -.4, .752, -.753, .752, -.753])
        self.verify([.1, 1.8, 0., 0., 0., 0.])

    def test_equal_objectives_keep_earliest_horizon_even_out_of_order(self):
        case = replace(self.case, price=0., cap=8, x0=np.zeros(6))
        solver = ScreenPrepared(case)
        lo, hi = solver.platform.envelope(case)
        # Valid but deliberately weak lower bounds force the reverse solve order.
        descending = -np.arange(case.first,case.cap+1, dtype=float)
        def zero_candidate(current, t, raw):
            return 0., np.zeros((t,2)), np.zeros((t+1,6)), 0.
        with patch.object(solver, "_bounds", return_value=(descending, lo, hi)), \
             patch.object(solver.templates, "recover", side_effect=zero_candidate):
            result = solver.plan(case, "screen_static")
        self.assertEqual(next(iter(result["candidates"])), case.cap)
        self.assertEqual(result["T"], case.first)
        self.assertEqual(result["qps"], case.cap-case.first+1)

    def test_model_change_and_unrecoverable_start(self):
        with self.assertRaises(ValueError):
            self.screen.plan(replace(self.case, price=.4), "screen")
        with self.assertRaises(UnrecoverableWheel):
            self.screen.plan(replace(self.case, x0=np.full(6,.86)), "screen")

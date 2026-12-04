"""Regression coverage for decisions scheduled by the zero-torque prefix estimate."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.piper_motion_tail import optimized
from experiments.piper_screening import frozen, gated
from experiments.piper_transfer import planner, screening


class MotionSchedulerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.releases = frozen.read_lines(frozen.DATA / "replans.jsonl.gz")

    def input(self, index):
        return frozen.inputs_from(self.releases[index])

    def assert_same_decision(self, trial, full):
        self.assertEqual(trial.horizon, full.horizon)
        self.assertEqual(np.float64(trial.objective).tobytes(), np.float64(full.objective).tobytes())
        self.assertEqual(trial.commands.shape, full.commands.shape)
        self.assertEqual(trial.commands.tobytes(), full.commands.tobytes())

    def test_defer_the_unused_relaxation_without_changing_the_certificate(self):
        inputs = self.input(25)
        with patch.object(screening, "_prefix_floor", wraps=screening._prefix_floor) as bound:
            original, before = gated.solve(inputs)
            old_prefixes = [c.args[0] for c in bound.call_args_list]
        with patch.object(screening, "_prefix_floor", wraps=screening._prefix_floor) as bound:
            updated, after = optimized.solve(inputs)
            new_prefixes = [c.args[0] for c in bound.call_args_list]
        self.assertEqual(old_prefixes, [4, 8])
        self.assertEqual(new_prefixes, [8])
        self.assert_same_decision(updated, original)
        for key in ("stop_before", "lower_at_stop", "upper_at_stop", "solved"):
            self.assertEqual(after[key], before[key])

    def test_no_estimate_can_authorize_a_stop(self):
        for index in (10, 25, 74, 298, 350):
            inputs = self.input(index)
            full = planner.scan(**inputs)
            grid = inputs["horizons"]
            for estimate in (np.inf, -np.inf, np.nan):
                with self.subTest(index=index, estimate=estimate):
                    with patch.object(optimized, "_prefix_estimate", return_value=estimate):
                        plan, diag = optimized.solve(inputs)
                    self.assert_same_decision(plan, full)
                    if diag["stop_before"] is not None:
                        start = grid.index(diag["stop_before"])
                        self.assertGreater(diag["lower_at_stop"], diag["upper_at_stop"])
                        self.assertGreaterEqual(min(c.objective for c in full.candidates[start:]),
                                                diag["lower_at_stop"])

    def test_unsupported_domain_and_unverified_upper_enumerate(self):
        inputs = self.input(350)
        full = planner.scan(**inputs)
        for field, value in (("_supported", False), ("_upper", np.inf)):
            with self.subTest(field=field), patch.object(screening, field, return_value=value):
                plan, diag = optimized.solve(inputs)
                self.assertIsNone(diag["stop_before"])
                self.assertEqual(plan.candidates, full.candidates)
                self.assert_same_decision(plan, full)

    def test_time_floor_cache_separates_time_price_and_period(self):
        for dt in (0.02, 0.019, 0.1):
            for price in (planner.TIME_PRICE, 1.5 * planner.TIME_PRICE):
                with patch.object(planner, "TIME_PRICE", price):
                    times = optimized._time_floors(planner.HORIZONS, dt, price)
                    self.assertEqual(times, tuple(screening._lower_time(n, dt) for n in planner.HORIZONS))

    def test_off_nominal_inputs_use_the_same_solver_precision(self):
        for idx, dt in ((25, 0.025), (150, 0.0175), (310, 0.015)):
            inputs = self.input(idx)
            inputs.update(q=inputs["q"] + [0.02, 0., 0., 0., 0., -0.01], dt=dt)
            with self.subTest(index=idx):
                self.assert_same_decision(optimized.solve(inputs)[0], planner.scan(**inputs))

    def test_uncertifiable_or_failed_witness_continues_to_solve(self):
        inputs = self.input(25)
        full = planner.scan(**inputs)
        with patch.object(screening, "_prefix_floor", side_effect=np.linalg.LinAlgError) as failed:
            plan, _ = optimized.solve(inputs)
        self.assertTrue(failed.called)
        self.assert_same_decision(plan, full)
        with patch.object(planner, "_solve_horizon", side_effect=RuntimeError("unresolved candidate")):
            with self.assertRaisesRegex(RuntimeError, "unresolved candidate"):
                optimized.solve(inputs)


if __name__ == "__main__":
    unittest.main()

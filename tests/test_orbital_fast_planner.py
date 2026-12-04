"""Integrated prefix screening: later winners, C2, fallback and total work."""

import unittest
from unittest.mock import patch

import numpy as np

from experiments.atcs_orbital import design
from experiments.atcs_orbital.planner import OrbitalPlanner
from experiments.orbital_fast.bounds import PrefixBound
from experiments.orbital_fast.planner import Planner


class IntegratedOrbitalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = design.model().copy()
        model["cap"] = 48
        cls.old = OrbitalPlanner(model, "exhaustive")
        cls.screen = Planner(model, "screen")
        cls.plain = Planner(model, "atcs")
        cls.refs, cls.rows, cls.rhs = design.preview(0, 49)

    def assert_same(self, left, right):
        self.assertEqual(left.horizon, right.horizon)
        self.assertEqual(left.branch, right.branch)
        self.assertEqual(left.objective, right.objective)
        np.testing.assert_array_equal(left.inputs, right.inputs)
        np.testing.assert_array_equal(left.states, right.states)
        np.testing.assert_array_equal(left.generators, right.generators)

    def test_full_first_input_keeps_canonical_solution_and_all_work(self):
        answers = []
        for planner in (self.old, self.plain, self.screen):
            planner.reset()
            answers.append(planner.plan(design.X0, self.refs, self.rows, self.rhs))
        for answer in answers[1:]:
            self.assert_same(answers[0], answer)
            self.assertEqual(
                answer.solved_lps,
                sum(
                    answer.diagnostics[k]
                    for k in ("candidate_lps", "auxiliary_lps", "canonical_lps")
                ),
            )
            self.assertEqual(answer.diagnostics["canonical_lps"], 1)
        screened = answers[-1]
        self.assertGreater(screened.diagnostics["auxiliary_lps"], 0)
        self.assertLess(screened.solved_lps, answers[1].solved_lps)

    def test_c2_retains_exact_terminal_set_and_full_queue(self):
        refs, rows, rhs = design.preview(7, 49)
        x = np.linalg.solve(self.old.A, refs[1] + 0.4 * self.old.generators[1][:, 0])
        history = {"horizon": 2, "objective": 2.0, "generators": np.empty((6, 0))}
        answers = []
        for planner in (self.old, self.plain, self.screen):
            planner.restore(history)
            answers.append(planner.plan(x, refs, rows, rhs))
        self.assertEqual(answers[0].branch, "C2")
        for answer in answers[1:]:
            self.assert_same(answers[0], answer)
            self.assertEqual(answer.horizon, 1)
            np.testing.assert_array_equal(answer.generators, self.old.generators[1])

    def test_unusable_prefix_falls_back_and_zero_solve_attempts_are_bounded(self):
        p = self.screen
        p.reset()

        def unavailable(h, *_args):
            return PrefixBound(
                h,
                0.0,
                float(h),
                0.0,
                0.0,
                None,
                solved_lps=0,
                usable=False,
                reason="test: no dual available",
            )

        with patch.object(p._prefix, "evaluate", side_effect=unavailable):
            answer = p.plan(design.X0, self.refs, self.rows, self.rhs)
        self.old.reset()
        expected = self.old.plan(design.X0, self.refs, self.rows, self.rhs)
        self.assert_same(expected, answer)
        self.assertLessEqual(len(answer.diagnostics["prefixes"]), 3)
        self.assertEqual(answer.diagnostics["auxiliary_lps"], 0)
        self.assertEqual(
            answer.solved_lps,
            answer.diagnostics["candidate_lps"] + answer.diagnostics["canonical_lps"],
        )

    def test_prefix_input_cost_is_not_added_twice_when_later_horizon_wins(self):
        # A real one-dimensional LP where the first feasible N=1 costs3.0,
        # but N=2 costs2.92. Its free-prefix lower bound already includes input
        # effort0.8. Adding the separate effort bound again would discard N=2.
        model = {
            "A": np.ones((1, 1)),
            "B": np.ones((1, 1)),
            "K": np.array([[-0.5]]),
            "W": np.zeros(1),
            "q": np.array([0.1]),
            "r": np.ones(1),
            "input_bounds": np.array([[-3.0, 3.0]]),
            "cap": 6,
            "dt": 1.0,
            "decrement": 0.9,
        }
        refs = np.array([[0.0], [2.0], [0.8], [0.8], [0.8], [0.8], [0.8]])
        rows = np.zeros((7, 4, 1))
        rhs = np.ones((7, 4))
        rows[:, 0, 0], rhs[:, 0] = -1.0, -0.8
        exact = OrbitalPlanner(model, "exhaustive").plan(np.zeros(1), refs, rows, rhs)
        screened = Planner(model, "screen").plan(np.zeros(1), refs, rows, rhs)
        self.assertEqual(exact.horizon, 2)
        self.assertAlmostEqual(exact.objective, 2.92)
        self.assert_same(exact, screened)
        self.assertTrue(
            any(
                p["horizon"] == 2 and p["usable"]
                for p in screened.diagnostics["prefixes"]
            )
        )


if __name__ == "__main__":
    unittest.main()

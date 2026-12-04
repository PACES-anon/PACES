"""Exercise explicit basis reuse, terminal-layout isolation and fixed queries."""

import unittest

import numpy as np
from scipy.optimize._highspy import _core

from experiments.atcs_orbital import design
from experiments.orbital_fast import audit
from experiments.orbital_fast.run import packed
from experiments.orbital_warm.backend import checked_basis
from experiments.orbital_warm.planner import METHODS, Planner
from experiments.orbital_warm.run import counts, schedule


class OrbitalWarmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = design.model().copy()
        model["cap"] = 48
        cls.controllers = {method: Planner(model, method) for method in METHODS}
        cls.preview = design.preview(0, 49)

    def setUp(self):
        for planner in self.controllers.values():
            planner.reset()
            planner.clear_bases()

    def assert_same(self, a, b):
        check = audit.compare(
            {"status": "accepted", **packed(a)},
            {"status": "accepted", **packed(b)},
        )
        self.assertTrue(check["match"], check)

    def test_explicit_basis_load_has_zero_iterations_on_repeated_lp(self):
        planner = self.controllers["warm_prefix"]
        first = planner.plan(design.X0, *self.preview)
        second = planner.plan(design.X0, *self.preview)
        self.assert_same(first, second)
        a, b = first.diagnostics["warm_start"], second.diagnostics["warm_start"]
        self.assertGreater(a["simplex_iterations"], 0)
        self.assertEqual(a["basis_loaded"], 0)
        self.assertEqual(b["basis_loaded"], b["native_lp_calls"])
        self.assertEqual(b["simplex_iterations"], 0)
        self.assertEqual(b["cold_fallbacks"], 0)
        counts({"solved_lps": second.solved_lps, "diagnostics": second.diagnostics})

    def test_changed_observation_and_c2_history_keep_full_canonical_queue(self):
        for observation in (design.X0, design.X0 + np.array([1e-5, -1e-6, 0, 0, 0, 0])):
            answers = [
                p.plan(observation, *self.preview) for p in self.controllers.values()
            ]
            for answer in answers[1:]:
                self.assert_same(answers[0], answer)
        self.assertEqual(answers[0].diagnostics["warm_start"]["basis_loaded"], 0)
        self.assertGreater(answers[1].diagnostics["warm_start"]["basis_loaded"], 0)
        refs, rows, rhs = design.preview(7, 49)
        template = self.controllers["cold_atcs"]
        x = np.linalg.solve(template.A, refs[1] + 0.4 * template.generators[1][:, 0])
        prior = {"horizon": 2, "objective": 2.0, "generators": np.empty((6, 0))}
        for repetition in range(2):
            answers = []
            for planner in self.controllers.values():
                planner.restore(prior)
                answers.append(planner.plan(x, refs, rows, rhs))
            self.assertEqual(answers[0].branch, "C2")
            self.assertEqual(answers[0].horizon, 1)
            for answer in answers[1:]:
                self.assert_same(answers[0], answer)
            if repetition:
                self.assertGreater(
                    answers[1].diagnostics["warm_start"]["basis_loaded"], 0
                )

    def test_prefix_full_and_generator_dimensions_have_separate_entries(self):
        planner = self.controllers["warm_prefix"]
        matrix, rhs = planner._cone(self.preview[1], self.preview[2])
        lp = planner.problems[7]
        args = (np.asarray(design.X0), self.preview[0], matrix, rhs, 4)
        empty = np.empty((6, 0))
        original = lp.solve(*args, empty)
        lp.solve_prefix(*args)
        restored = lp.solve(*args, empty)
        self.assertEqual(
            [e["basis_loaded"] for e in planner.bank.events], [False, False, True]
        )
        self.assertEqual({key[1] for key in planner.bank.entries}, {"full", "prefix"})
        self.assertEqual(len(planner.bank.entries), 2)
        for a, b in zip(original, restored):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
        lp.solve(*args, planner.generators[1])
        self.assertFalse(planner.bank.events[-1]["basis_loaded"])
        self.assertEqual(len(planner.bank.entries), 3)

    def test_invalid_basis_is_rejected_before_native_setter(self):
        basic, lower = _core.HighsBasisStatus.kBasic, _core.HighsBasisStatus.kLower
        with self.assertRaisesRegex(ValueError, "dimensions"):
            checked_basis(((basic,), (lower,)), 2, 1)
        with self.assertRaisesRegex(ValueError, "basic-variable"):
            checked_basis(((lower,), (lower,)), 1, 1)
        basis = checked_basis(((basic,), (lower,)), 1, 1)
        self.assertTrue(basis.valid)

    def test_schedule_reverse_preserves_same_query_order_in_each_arm(self):
        jobs = schedule(["one", "two", "three"])
        primary = [(k, m) for o, k, m in jobs if o == "primary"]
        reverse = [(k, m) for o, k, m in jobs if o == "reverse"]
        self.assertEqual(primary[::-1], reverse)
        for method in METHODS:
            self.assertEqual(
                [k for k, m in primary if m == method], ["one", "two", "three"]
            )
            self.assertEqual(
                [k for k, m in reverse if m == method], ["three", "two", "one"]
            )


if __name__ == "__main__":
    unittest.main()

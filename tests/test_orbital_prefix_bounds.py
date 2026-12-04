"""Dual bounds checked against independent fixed-horizon LPs, including C2."""

import unittest

import numpy as np

from experiments.atcs_orbital import design
from experiments.atcs_orbital.planner import OrbitalPlanner
from experiments.orbital_fast.backend import replace_backend
from experiments.orbital_fast.bounds import PrefixCertificates, evaluate_prefix_dual


class PrefixBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = design.model().copy()
        spec["cap"] = 20
        cls.planner = OrbitalPlanner(spec, "screen")
        cls.native = replace_backend(OrbitalPlanner(spec, "screen"))
        cls.x = np.asarray(design.X0)
        cls.ref, cls.rows, cls.rhs = design.preview(0, 21)
        cls.matrix, cls.tight = cls.planner._cone(cls.rows, cls.rhs)

    def fixed_cost(self, h, generators=None):
        p = self.planner
        generators = np.empty((6, 0)) if generators is None else generators
        answer = p.problems[h - 1].solve(
            self.x, self.ref, self.matrix, self.tight, 4, generators
        )
        if answer is None:
            return np.inf
        states, controls = answer
        return float(
            h
            + np.sum(abs(states - self.ref[: h + 1]) @ p.q)
            + np.sum(abs(controls) @ p.r)
        )

    def certificate(self, planner=None):
        planner = self.planner if planner is None else planner
        return PrefixCertificates(planner).evaluate(
            12, self.x, self.ref, self.matrix, self.tight, 4
        )

    def test_free_prefix_dual_bounds_every_longer_candidate(self):
        bound = self.certificate()
        self.assertTrue(bound.usable)
        self.assertLess(bound.max_dual_ratio, 1.0)
        self.assertLess(bound.objective_lower, bound.primal_objective)
        self.assertLess(bound.primal_objective - bound.objective_lower, 1e-6)
        # These are independent endpoint-constrained solves, not re-evaluation of
        # the same prefix expression. All integer candidates 12..20 are covered.
        for horizon in range(12, 21):
            self.assertLessEqual(
                bound.lower_for(horizon), self.fixed_cost(horizon) + 1e-8
            )
        self.assertGreater(bound.objective_lower, self.fixed_cost(8))
        with self.assertRaises(ValueError):
            bound.lower_for(8)

    def test_same_engine_native_prefix_preserves_certificate(self):
        a, b = self.certificate(), self.certificate(self.native)
        self.assertEqual(a, b)

    def test_terminal_zonotope_does_not_change_prefix_bound(self):
        bound = self.certificate()
        # A nontrivial adaptive terminal set is retained in each oracle solve.
        generators = np.column_stack(
            (self.planner.generators[3], self.planner.generators[7])
        )
        for horizon in (12, 14, 18):
            self.assertLessEqual(
                bound.lower_for(horizon), self.fixed_cost(horizon, generators) + 1e-8
            )

    def test_arbitrary_repaired_multipliers_still_give_lower_bound(self):
        self.certificate(self.native)
        lp = self.native.problems[11]
        rng = np.random.default_rng(78031)
        dynamics = lp.last_result.eqlin.marginals + rng.normal(
            0, 50, len(lp.last_result.eqlin.marginals)
        )
        cone = lp.last_result.ineqlin.marginals[lp.au.shape[0] :] + rng.normal(
            0, 100, 44
        )
        bound = evaluate_prefix_dual(
            self.native,
            12,
            self.x,
            self.ref,
            self.matrix,
            self.tight,
            4,
            dynamics,
            cone,
        )
        self.assertLess(bound.max_dual_ratio, 1.0)
        self.assertLessEqual(bound.objective_lower, self.fixed_cost(12) + 1e-8)

    def test_infeasible_auxiliary_does_not_fabricate_a_dual_ray(self):
        rows = np.zeros_like(self.rows)
        rhs = -np.ones_like(self.rhs)
        matrix, tight = self.planner._cone(rows, rhs)
        bound = PrefixCertificates(self.planner).evaluate(
            2, self.x, self.ref, matrix, tight, 4
        )
        self.assertFalse(bound.usable)
        self.assertEqual(bound.solved_lps, 1)
        self.assertEqual(bound.prefix_cost_lower, 0)


if __name__ == "__main__":
    unittest.main()

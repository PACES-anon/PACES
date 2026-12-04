"""Equation-level regression checks for the ATCS altitude port and its shared LP."""

import unittest

import numpy as np
from scipy.optimize import linprog

from .atcs import AltitudeATCS, InfeasiblePlan


class AltitudeATCSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controllers = [
            AltitudeATCS(search=s, horizon_cap=24)
            for s in ("exhaustive", "atcs", "paces")
        ]

    def setUp(self):
        for ctl in self.controllers:
            ctl.reset()

    def test_free_prefix_matches_full_decisions_at_a_moving_reference(self):
        x = np.array([0.55, -0.1])
        reference = np.column_stack(
            (2.0 + 0.04 * 0.15 * np.arange(25), np.full(25, 0.04))
        )
        plans = [ctl.plan(x, reference) for ctl in self.controllers]
        self.assertEqual(plans[0].solved_lps, 24)
        self.assertGreater(plans[2].prefix_skips, 0)
        self.assertLess(plans[2].solved_lps, plans[1].solved_lps)
        for ctl, p in zip(self.controllers, plans):
            self.assertEqual(p.horizon, plans[0].horizon)
            self.assertAlmostEqual(p.objective, plans[0].objective, places=8)
            np.testing.assert_allclose(p.thrusts, plans[0].thrusts, atol=1e-8, rtol=0.0)
            np.testing.assert_allclose(
                p.states[1:],
                p.states[:-1] @ ctl.A.T + p.nominal_offsets[:, None] * ctl.B,
                atol=1e-8,
            )
            n = p.horizon
            recomputed = (
                n
                + ctl.gamma_z * (abs(p.states - reference[: n + 1]) @ ctl.weights).sum()
            )
            recomputed += ctl.gamma_v * abs(p.nominal_offsets).sum()
            self.assertAlmostEqual(p.objective, recomputed, places=9)
            np.testing.assert_allclose(p.states[-1], reference[n], atol=1e-8)

    def test_tube_and_adaptive_terminal_set_use_the_same_closed_loop_matrix(self):
        initial = np.array([1.50, 0.0])
        target = np.array([1.53, 0.0])
        w = np.array([0.002, -0.015])
        sols = []
        for ctl in self.controllers:
            p = ctl.plan(initial, target)
            self.assertEqual((p.branch, p.horizon), ("C1", 2))
            ctl.commit(p)
            with self.assertRaises(ValueError):
                ctl.commit(p)
            q = ctl.plan(p.states[1] + w, target)
            self.assertEqual((q.branch, q.horizon), ("C2", 1))
            self.assertGreater(q.solved_lps, 1)  # both C1 and C2 work is counted
            self.assertLessEqual(q.objective, p.objective - ctl.decrement + 1e-8)
            ak = ctl.A + np.outer(ctl.B, ctl.gain)
            expected = ak @ np.diag(abs(w))
            np.testing.assert_allclose(q.terminal_generators, expected)
            member = linprog(
                np.zeros(2),
                A_eq=expected,
                b_eq=q.states[-1] - target,
                bounds=[(-1, 1)] * 2,
                method="highs",
            )
            self.assertTrue(member.success)
            # Explicit tube feedback applied to the previous nominal continuation.
            offset = p.nominal_offsets[1] + ctl.gain @ w
            self.assertLessEqual(abs(offset), 3 + 1e-8)
            self.assertTrue(
                np.all(ctl.state_boxes[1, :, 0] >= ctl.state_boxes[0, :, 0])
            )
            self.assertFalse(np.any(ctl.input_boxes[1] == ctl.input_boxes[0]))
            ctl.commit(q)
            with self.assertRaises(InfeasiblePlan):
                ctl.plan(q.states[1], target)
            ctl.reset()
            self.assertEqual(ctl.plan(initial, target).branch, "C1")
            sols.append(q)
        for q in sols[1:]:
            np.testing.assert_allclose(q.thrusts, sols[0].thrusts, atol=1e-9)

    def test_proposing_does_not_advance_policy_and_cap_infeasibility_is_explicit(self):
        ctl = self.controllers[2]
        p = ctl.plan([1.5, 0.0], [1.53, 0.0])
        q = ctl.plan([1.5, 0.0], [1.53, 0.0])
        self.assertEqual(p.generation, q.generation)
        with self.assertRaises(InfeasiblePlan) as failure:
            ctl.plan([1.5, 0.0], [12.0, 0.0])
        self.assertGreater(failure.exception.solved_lps, 0)
        with self.assertRaisesRegex(InfeasiblePlan, "physical state") as invalid:
            ctl.plan([10.0, 0.0], [1.53, 0.0])
        self.assertEqual(invalid.exception.solved_lps, 0)
        ctl.reset()
        with self.assertRaises(ValueError):
            ctl.commit(p)

    def test_invalid_stabilizer_and_unjustified_decrease_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Schur"):
            AltitudeATCS(gain=(0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "Eq. 14"):
            AltitudeATCS(decrement=1.0)


if __name__ == "__main__":
    unittest.main()

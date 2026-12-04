"""Cross-dimensional, coupled-limit and terminal-policy regression checks."""

import unittest

import numpy as np
from scipy.linalg import block_diag

from .planner import Planner, InfeasiblePlan


def two_axis_model():
    a = np.array([[1.0, 0.15], [0.0, 1.0]])
    b = np.array([[0.01125], [0.15]])
    k = np.array([[-2.4, -2.8]])
    return dict(
        A=block_diag(a, a),
        B=block_diag(b, b),
        K=block_diag(k, k),
        W=np.array([0.001, 0.004] * 2),
        q=np.array([0.5, 0.2] * 2),
        r=np.array([0.2, 0.2]),
        state_bounds=np.array([[-4.0, 4.0], [-1.8, 1.8]] * 2),
        input_bounds=np.array([[-3.0, 3.0]] * 2),
        dt=0.15,
        cap=16,
        C_u=np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]),
        d_u=np.array([4.0] * 4),
    )


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = two_axis_model()
        cls.arms = {
            mode: Planner(cls.model, mode)
            for mode in (
                "atcs",
                "screen",
                "recovery",
                "exhaustive",
                "exhaustive_recovery",
            )
        }

    def setUp(self):
        for arm in self.arms.values():
            arm.reset()

    def test_multichannel_search_preserves_entire_queue_and_coupled_limits(self):
        x = np.array([0.5, 0.0, -0.4, 0.1])
        # Known, non-constant target uses a position and its velocity in each block.
        t = 0.15 * np.arange(17)
        r = np.column_stack(
            (0.02 * t, np.full(17, 0.02), -0.035 * t, np.full(17, -0.035))
        )
        answers = {m: c.plan(x, r) for m, c in self.arms.items()}
        full = answers["exhaustive"]
        self.assertEqual(full.solved_lps, 16)
        self.assertLess(answers["screen"].solved_lps, answers["atcs"].solved_lps)
        for mode, p in answers.items():
            c = self.arms[mode]
            self.assertEqual((p.horizon, p.branch), (full.horizon, full.branch))
            self.assertAlmostEqual(p.objective, full.objective, places=9)
            np.testing.assert_allclose(p.inputs, full.inputs, atol=1e-9, rtol=0)
            np.testing.assert_allclose(
                p.states[1:], p.states[:-1] @ c.A.T + p.inputs @ c.B.T, atol=1e-8
            )
            np.testing.assert_allclose(p.states[-1], r[p.horizon], atol=1e-9)
            self.assertLessEqual(
                np.max(p.inputs @ c.C_u.T - c.row_bounds[: p.horizon]), 1e-8
            )
        self.assertGreater(np.max(abs(full.inputs)), 2.0)
        self.assertTrue(
            np.any(
                np.isclose(
                    full.inputs @ self.arms["atcs"].C_u.T,
                    self.arms["atcs"].row_bounds[: full.horizon],
                    atol=1e-8,
                )
            )
        )

    def test_row_support_uses_correlated_ancillary_input(self):
        c = self.arms["atcs"]
        ak = c.A + c.B @ c.K
        g = np.diag(c.W)
        for j in range(1, 5):
            independent_support = np.sum(abs(c.C_u @ c.K @ g), axis=1)
            np.testing.assert_allclose(
                c.row_bounds[j - 1] - c.row_bounds[j], independent_support, atol=1e-12
            )
            g = ak @ g

    def test_c2_then_explicit_recovery_only_when_inherited_problem_fails(self):
        # Force a cost-decrement retry with one remaining slot. At the target the
        # enlarged terminal constraint is feasible, away from it one slot cannot
        # erase a position error at zero initial and final velocity.
        history = dict(horizon=2, objective=1.0, generators=np.empty((4, 0)))
        zero = np.zeros(4)
        x = np.array([0.5, 0.0, -0.4, 0.1])
        for mode, c in self.arms.items():
            c.restore(history)
            self.assertEqual(c.plan(zero, zero).branch, "C2")
            if mode in ("recovery", "exhaustive_recovery"):
                restarted = c.plan(x, zero)
                self.assertEqual(restarted.branch, "restart")
                self.assertEqual(restarted.generators.shape, (4, 0))
                c.reset()
                fresh = c.plan(x, zero)
                np.testing.assert_allclose(
                    restarted.inputs, fresh.inputs, atol=1e-9, rtol=0
                )
                self.assertEqual(fresh.horizon, restarted.horizon)
            else:
                with self.assertRaises(InfeasiblePlan):
                    c.plan(x, zero)

    def test_decisions_are_pure_and_stale_outputs_cannot_update_terminal_history(self):
        ctl = self.arms["screen"]
        p = ctl.plan([0.5, 0.0, 0.0, 0.0], np.zeros(4))
        self.assertIsNone(ctl.previous)
        ctl.commit(p)
        self.assertIs(ctl.previous, p)
        with self.assertRaises(ValueError):
            ctl.commit(p)


if __name__ == "__main__":
    unittest.main()

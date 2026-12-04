"""Correctness tests for endpoint rejection and the new-maneuver boundary."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from ..atcs_quad.atcs import AltitudeATCS, InfeasiblePlan
from ..atcs_quad.run import MODEL
from .planner import RecoveryATCS


class RecoveryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        # The smaller cap reduces test runtime. Full-cap replay is a separate audit.
        model = dict(MODEL, horizon_cap=15)
        cls.checked = RecoveryATCS(search="optimized", **model)
        cls.strict = RecoveryATCS(search="screen_only", **model)
        cls.reference = RecoveryATCS(search="exhaustive", **model)
        cls.original = AltitudeATCS(search="paces", **model)
        cls.controllers = (cls.checked, cls.strict, cls.reference, cls.original)

    def setUp(self):
        for ctl in self.controllers:
            ctl.reset()

    def assert_same_plan(self, a, b):
        self.assertEqual((a.horizon, a.branch), (b.horizon, b.branch))
        self.assertAlmostEqual(a.objective, b.objective, places=9)
        np.testing.assert_allclose(a.thrusts, b.thrusts, atol=1e-9, rtol=0.0)
        np.testing.assert_array_equal(a.terminal_generators, b.terminal_generators)

    def test_moving_reference_and_active_actuator_limits(self):
        t = np.arange(self.checked.horizon_cap + 1) * MODEL["dt"]
        ref = np.column_stack((1.5 + 0.08 * t, np.full_like(t, 0.08)))
        x = np.array([0.96, -0.12])
        full = self.reference.plan(x, ref)
        fast = self.checked.plan(x, ref)
        self.assert_same_plan(fast, full)
        self.assertLess(fast.solved_lps, full.solved_lps)
        self.assertGreater(fast.unreachable, 0)
        self.assertTrue(np.any(np.isclose(fast.thrusts, MODEL["thrust_bounds"][1])))

    def test_infeasible_one_step_fallback_recovers_valid_equality(self):
        # A single unconstrained acceleration cannot effect a half-metre
        # displacement while ending at rest. The tiny inherited set cannot bridge it.
        x, r = [1.0, 0.0], [1.5, 0.0]
        memory = SimpleNamespace(
            horizon=2, objective=1.0, terminal_generators=np.empty((2, 0))
        )
        for ctl in self.controllers:
            ctl._previous = memory
        for strict in (self.original, self.strict):
            with self.assertRaises(InfeasiblePlan):
                strict.plan(x, r)
        fast = self.checked.plan(x, r)
        self.assertEqual(fast.branch, "restart")
        self.assertEqual(fast.terminal_generators.shape, (2, 0))
        self.assertIs(self.checked._previous, memory)
        self.assert_same_plan(fast, self.reference.plan(x, r))
        self.checked.commit(fast)
        self.assertIs(self.checked._previous, fast)

    def test_valid_inherited_plan_is_not_restarted(self):
        # The nearby reference is inside the one-step terminal tube even though
        # the exact one-step endpoint is inconsistent with the measured state.
        r = np.array([1.5, 0.0])
        for ctl in self.controllers:
            ctl._previous = SimpleNamespace(
                horizon=2, objective=1.0, terminal_generators=np.empty((2, 0))
            )
        fast = self.checked.plan([1.499, 0.0], r)
        self.assertEqual((fast.horizon, fast.branch), (1, "C2"))
        self.assert_same_plan(fast, self.original.plan([1.499, 0.0], r))
        self.assert_same_plan(fast, self.reference.plan([1.499, 0.0], r))

    def test_new_maneuver_cannot_repair_an_outside_observation(self):
        for ctl in self.controllers:
            with self.assertRaisesRegex(InfeasiblePlan, "outside"):
                ctl.plan([4.0, 0.0], [1.5, 0.0])


class QueueAuditTests(TestCase):
    def test_campaign_audit_compares_every_motor_slot(self):
        from .correctness import campaign_case
        from .diagnose import reference_window
        from ..atcs_quad.plant import cases

        case = cases()[0]
        controller = RecoveryATCS(**MODEL)
        state = [case.z0, case.v0]
        plan = controller.plan(state, reference_window(case, 0))
        item = dict(
            slot=0,
            status="accepted",
            observation=state,
            history=None,
            horizon=plan.horizon,
            branch=plan.branch,
            objective=plan.objective,
            thrusts=plan.thrusts.tolist(),
        )
        # All objective and horizon fields agree; changing a later motor slot must fail verification.
        item["thrusts"][-1] += 0.04
        episode = dict(
            case_id=case.case_id,
            method="reanchored",
            order="primary",
            budget_ms=50,
            logs=[item],
        )
        (checked,) = campaign_case((case, [episode]))
        self.assertFalse(checked["logged_match"])
        self.assertAlmostEqual(checked["logged_motor_error_N"], 0.01)
        self.assertTrue(checked["oracle_match"])

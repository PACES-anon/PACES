"""Correctness checks for fixed N against the original recovered Scout QPs."""

from dataclasses import replace
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments.adaptive_reach.planner import model_key
from experiments.scout_recovery.planner import UnrecoverableWheel
from .backend import Controller, audit_input, make_template


class BackendTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = make_template()
        cls.controllers = {m: Controller(cls.case, m, 24 if m == "fixed" else None)
                           for m in ("full", "paces", "fixed")}

    def test_fixed_n_matches_full_candidate_with_moving_wheels(self):
        case = replace(self.case, x0=np.array([-.45, .26, .35, .20, .35, .20]))
        result = audit_input(case, 24, self.controllers)
        self.assertTrue(result["passed"], result["checks"])
        self.assertEqual(result["full"]["qps"], case.cap-case.first+1)
        self.assertEqual(result["fixed"]["qps"], 1)
        self.assertEqual(len(result["fixed"]["queue"]), 24)
        self.assertGreaterEqual(result["fixed_minus_full_objective"], 0.)
        json.dumps(result, allow_nan=False)

    def test_fixed_policy_solves_one_original_template_only(self):
        ctl = self.controllers["fixed"]
        case = replace(self.case, x0=np.array([-.9, -.2, .45, .38, .45, .38]))
        before = model_key(case)
        with patch.object(ctl.prepared.templates, "raw_solution",
                          wraps=ctl.prepared.templates.raw_solution) as solve:
            result = ctl.plan(case, "screen")
        self.assertEqual(solve.call_count, 1)
        self.assertEqual(solve.call_args.args[1], 24)
        self.assertEqual(result["T"], 24)
        self.assertEqual(before, model_key(case))
        self.assertEqual((case.first, case.cap), (self.case.first, self.case.cap))
        np.testing.assert_array_equal(solve.call_args.args[2], case.A @ case.x0)

    def test_original_solver_precision_and_recovery_shared(self):
        for ctl in self.controllers.values():
            settings = ctl.prepared.templates.options
            self.assertEqual(settings.tol_gap_abs, 1e-10)
            self.assertEqual(settings.tol_gap_rel, 1e-10)
            self.assertEqual(settings.tol_feas, 1e-10)
            self.assertEqual(settings.max_threads, 1)
            self.assertEqual(type(ctl.prepared.templates),
                             type(self.controllers["full"].prepared.templates))
        fixed = self.controllers["fixed"].plan(self.case)
        np.testing.assert_array_equal(fixed["states"][0], self.case.x0)
        np.testing.assert_array_equal(fixed["queue"], fixed["states"][1:, 4:6])

    def test_near_boundary_initial_wheels_preserve_candidate(self):
        case = replace(self.case, x0=np.array([-.014, .04, .749, -.749, .749, -.749]))
        result = audit_input(case, 24, self.controllers)
        self.assertTrue(result["passed"], result["checks"])

    def test_outside_recoverable_wheel_domain_is_not_clipped(self):
        case = replace(self.case, x0=np.array([-.4, 0., .851, 0., .851, 0.]))
        with self.assertRaises(UnrecoverableWheel):
            self.controllers["fixed"].plan(case)

    def test_identical_unresolved_calls_report_status_only(self):
        case = replace(self.case, x0=np.array([-.4, 0., .851, 0., .851, 0.]))
        result = audit_input(case, 24, self.controllers)
        self.assertTrue(result["passed"], result["checks"])
        self.assertEqual(result["status"], "matching_unresolved")
        self.assertNotIn("full_paces_complete_queue", result["checks"])
        for name in ("full", "paces", "fixed", "fixed_reference"):
            self.assertNotIn("queue", result[name])
            self.assertNotIn("T", result[name])
            self.assertTrue(result[name]["error_type"].endswith(".UnrecoverableWheel"))
            self.assertEqual(result[name], result["full"])
        json.dumps(result, allow_nan=False)

    def test_asymmetric_solver_failure_retains_successful_returns(self):
        case = replace(self.case, x0=np.array([-.45, .26, .35, .20, .35, .20]))
        with patch.object(self.controllers["paces"], "plan",
                          side_effect=RuntimeError("synthetic native failure")):
            result = audit_input(case, 24, self.controllers)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "status_mismatch")
        self.assertIn("error", result["paces"])
        self.assertNotIn("queue", result["paces"])
        for name in ("full", "fixed", "fixed_reference"):
            self.assertIn("queue", result[name])
            self.assertNotIn("error", result[name])
        json.dumps(result, allow_nan=False)

    def test_different_failure_diagnostics_are_not_equivalence(self):
        case = replace(self.case, x0=np.array([-.4, 0., .851, 0., .851, 0.]))
        with patch.object(self.controllers["paces"], "plan",
                          side_effect=RuntimeError("different unresolved cause")):
            result = audit_input(case, 24, self.controllers)
        self.assertTrue(result["checks"]["all_calls_unresolved"])
        self.assertFalse(result["checks"]["failure_status_identity"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "status_mismatch")

    def test_invalid_horizons_and_methods_rejected(self):
        for value in (None, True, 2, 61, 24.0, "24"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Controller(self.case, "fixed", value)
        with self.assertRaises(ValueError):
            Controller(self.case, "paces", 24)
        with self.assertRaises(ValueError):
            Controller(self.case, "unknown")

    def test_changed_prediction_or_limits_rejected(self):
        for changed in (replace(self.case, price=self.case.price*2),
                        replace(self.case, cap=self.case.cap-1),
                        replace(self.case, umax=self.case.umax/2)):
            with self.subTest(key=model_key(changed)), self.assertRaises(ValueError):
                self.controllers["fixed"].plan(changed)

    def test_audit_cannot_reuse_another_fixed_horizon(self):
        with self.assertRaises(ValueError):
            audit_input(self.case, 30, self.controllers)

    def test_exclusion_audit_rejects_bad_bounds_even_when_winning_queue_matches(self):
        case = replace(self.case, x0=np.array([-.014, .04, .65, .23, .65, .23]))
        full = self.controllers["full"].plan(case)
        paces = self.controllers["paces"].plan(case)
        skipped = sorted(set(full["candidates"])-set(paces["candidates"]))
        self.assertTrue(skipped)
        horizon = skipped[0]
        cost = full["candidates"][horizon]
        for replacement, failed_check in (
            (cost+max(1.,abs(cost)), "paces_lower_scores_within_allowance"),
            (min(full["J"], cost)-1., "paces_skipped_candidates_excluded"),
        ):
            tampered = deepcopy(paces)
            tampered["horizon_lowers"][horizon] = replacement
            with self.subTest(check=failed_check), patch.object(
                self.controllers["paces"], "plan", return_value=tampered
            ):
                audited = audit_input(case, 24, self.controllers)
            self.assertFalse(audited["passed"])
            self.assertFalse(audited["checks"]["paces_numerical_screen_audit"])
            self.assertFalse(audited["checks"][failed_check])
            self.assertTrue(audited["checks"]["full_paces_complete_queue"])
            self.assertTrue(audited["checks"]["full_paces_horizon"])
            self.assertEqual(audited["screen_audit"]["skipped_candidates"], len(skipped))
            self.assertEqual(audited["screen_audit"]["lower_scores_checked"], case.cap-case.first+1)

    def test_development_shares_only_structural_templates(self):
        original = self.controllers["fixed"]
        second = Controller(self.case, "fixed", 30, prepared=original.prepared)
        self.assertIs(original.prepared, second.prepared)
        first = original.plan(self.case)
        second.plan(replace(self.case, x0=np.array([-.3, -.2, .3, .2, .3, .2])))
        repeated = original.plan(self.case)
        self.assertEqual(first["J"], repeated["J"])
        np.testing.assert_array_equal(first["queue"], repeated["queue"])
        with self.assertRaises(ValueError):
            Controller(self.case, "paces", prepared=original.prepared)

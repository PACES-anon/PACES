"""No native solve: protect the additive replay semantics and error retention."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.certificate_closed_loop import supplemental_queue as subject


def fixture(mode="paces"):
    n = 30
    states = np.zeros((n + 1, 12))
    states[:, 2] = 1.
    queue = np.full((n, 4), subject.backend.MID)
    record = {"T": n, "status": 0, "converged": True, "iteration_limit": False, "residuals": [0.] * 4,
              "queue": queue.tolist(), "raw_queue": queue.tolist(), "raw_controls": np.zeros((n, 4)).tolist(),
              "states": states.tolist(), "nominal_states": states.tolist(), "common_rollout_J": 7.,
              "correction": 0., "raw_box_violation": 0., "raw_violating_motor_samples": 0,
              "material_raw_violating_motor_samples": 0, "trajectory_defect": 0.,
              "nominal_domain_error": False, "predicted_ground": False,
              "wall_ns": 10, "thread_cpu_ns": 8, "wall_minus_thread_cpu_ns": 2}
    if mode == "fixed_refined":
        record["J"] = 6.5  # It is deliberately distinct from the rollout cost.
    else:
        record.update(planner_time_price=1., J=7. + (1. - subject.physical.design.PRICE) * n)
    native = SimpleNamespace(validate_queue=lambda state, plan: deepcopy(record))
    return states[0], record, native


class SupplementalQueueTests(unittest.TestCase):
    def patched(self):
        return (patch.object(subject.timer, "timing_valid", return_value=True),
                patch.object(subject, "acceptance", return_value={"contract_passed": True}),
                patch.object(subject.backend, "discrete_step", side_effect=lambda x, u: np.array(x)),
                patch.object(subject.backend, "relative", side_effect=lambda x: np.asarray(x) - subject.backend.GOAL))

    def test_legacy_failure_is_retained_and_not_relabelled(self):
        state, plan, native = fixture()
        a, b, c, d = self.patched()
        with a, b, c, d, patch.object(subject.original, "check_queue", side_effect=AssertionError("accumulated error")):
            result = subject.check_queue(native, state, plan, "paces")
        self.assertTrue(result["verified"])
        self.assertFalse(result["legacy"]["passed"])
        self.assertEqual(result["legacy"]["error"], "accumulated error")
        self.assertEqual(result["transitions_checked"], 30)

    def test_one_ulp_native_state_change_fails_exact_check(self):
        state, plan, native = fixture()
        changed = deepcopy(plan)
        changed["states"][15][2] = float(np.nextafter(1., np.inf))
        native.validate_queue = lambda state, value: changed
        a, b, c, d = self.patched()
        with a, b, c, d:
            result = subject.check_queue(native, state, plan, "paces", legacy=False)
        self.assertFalse(result["verified"])
        self.assertFalse(result["native_fields"]["states"])

    def test_independent_local_model_mismatch_cannot_pass_native_equality(self):
        state, plan, native = fixture()
        a, b, _, d = self.patched()
        with a, b, d, patch.object(subject.backend, "discrete_step", side_effect=lambda x, u: np.asarray(x) + 1e-7):
            result = subject.check_queue(native, state, plan, "paces", legacy=False)
        self.assertFalse(result["verified"])
        self.assertTrue(result["checks"]["complete_native_queue_replay"])
        self.assertFalse(result["checks"]["independent_python_transitions"])
        self.assertGreater(result["max_local_tolerance_ratio"], 1.)

    def test_fixed_solver_objective_is_not_repriced_as_rollout(self):
        state, plan, native = fixture("fixed_refined")
        a, b, c, d = self.patched()
        with a, b, c, d:
            result = subject.check_queue(native, state, plan, "fixed_refined", legacy=False)
        self.assertTrue(result["verified"])
        self.assertNotIn("repriced_objective_bitwise", result["checks"])
        self.assertEqual(plan["J"], 6.5)

    def test_failed_request_stays_failed_without_demanding_missing_queue(self):
        state, plan, native = fixture()
        plan = {k: plan[k] for k in ("wall_ns", "thread_cpu_ns", "wall_minus_thread_cpu_ns")}
        plan["error"] = "unresolved strict upper"
        with patch.object(subject.timer, "timing_valid", return_value=True):
            result = subject.check_queue(native, state, plan, "paces", legacy=False)
        self.assertTrue(result["verified"])
        self.assertTrue(result["failed_planner_return"])
        self.assertEqual(result["transitions_checked"], 0)
        self.assertNotIn("complete_native_queue_replay", result["checks"])

    def test_incorrect_timing_or_variable_objective_is_rejected(self):
        state, plan, native = fixture()
        plan["J"] += 1e-6
        a, b, c, d = self.patched()
        with a, b, c, d:
            result = subject.check_queue(native, state, plan, "paces", legacy=False)
        self.assertFalse(result["verified"])
        self.assertFalse(result["checks"]["repriced_objective_bitwise"])


if __name__ == "__main__":
    unittest.main()

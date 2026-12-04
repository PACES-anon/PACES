"""Fault tests for independent counting, censoring and exact returned controls."""
from copy import deepcopy
import unittest

import numpy as np

from scripts import check_certificate_closed_loop_statistics as check


def episode(*, complete=True, delay=4_000_000):
    plans = [{"cycle": i, "release_tick": i * 40, "delivery_status": "on_time", "wall_ns": delay,
              "queue": [[1., 1., 1., 1.]], "raw_queue": [[1., 1., 1., 1.]],
              "raw_violating_motor_samples": 0, "material_raw_violating_motor_samples": 0}
             for i in range(20 if complete else 1)]
    tick = (delay + 4_999_999) // 5_000_000
    return {"plans": plans, "completed": complete, "success": complete,
            "exit": None if complete else {"reason": "ground"}, "phase": "primary", "budget_ms": 50,
            "mode": "paces", "case_id": "case_nominal", "start_id": "case",
            "installed": [{"cycle": i, "tick": i * 40 + tick} for i in range(len(plans))],
            "motors": [[1., 1., 1., 1.]] * (800 if complete else 4), "applied_violating_motor_samples": 0,
            "observed_cost": 12. if complete else 0.01, "selection_cost": 12. if complete else None}


def decision():
    result = {name: [[0.1, 0.2, 0.3, 0.4]] for name in check.FIELDS}
    result.update(T=30, status=0, converged=True, refinement_qps=3)
    result.pop("initial_refinement_costates")
    return result


class IndependentStatisticsTests(unittest.TestCase):
    def test_early_exit_retains_denominator_and_invalidates_population_cost(self):
        whole = check.observe(episode(), "measured", 2.)
        truncated = check.observe(episode(complete=False), "measured", 2.)
        result = check.aggregate([whole, truncated], "measured")
        self.assertEqual(result["scheduled"], 40)
        self.assertEqual(result["submitted"], 21)
        self.assertEqual(result["unobserved_after_exit"], 19)
        self.assertEqual(result["effective_delivery_percent"], 52.5)
        self.assertEqual(result["successes"], 1)
        self.assertIsNone(result["full_duration_cost_sum"])
        self.assertEqual(result["available_complete_cost_sum"], 12.)
        self.assertEqual(result["full_duration_cost_cases"], 1)

    def test_failed_latency_remains_and_unknown_raw_is_not_zero(self):
        value = episode()
        value["plans"][-1] = {"cycle": 19, "release_tick": 760, "delivery_status": "error",
                              "wall_ns": 120_000_000, "error": "no feasible upper"}
        value["installed"].pop()
        value["success"] = False
        result = check.aggregate([check.observe(value, "measured", 2.)], "measured")
        self.assertEqual(result["submitted"], 20)
        self.assertEqual(result["invalid"], 1)
        self.assertEqual(result["raw_unknown_requests"], 1)
        self.assertIsNone(result["raw_violations"])
        self.assertAlmostEqual(result["p95_ms"], float(np.percentile([4.] * 19 + [120.], 95)))

    def test_installation_clock_cannot_be_replaced_by_small_reported_latency(self):
        value = episode()
        value["installed"][0]["tick"] = 3
        with self.assertRaisesRegex(ValueError, "Actual first installation"):
            check.observe(value, "measured", 2.)
        value = episode(delay=8_000_000)
        result = check.aggregate([check.observe(value, "measured", 2.)], "measured")
        self.assertEqual(result["first_tick"], 0)
        self.assertEqual(result["first_install_ticks"], {"2": 1})

    def test_motor_count_tampering_is_detected_from_complete_commands(self):
        value = episode()
        value["plans"][2]["raw_queue"][0][3] = 2.1
        with self.assertRaisesRegex(ValueError, "raw motor violation"):
            check.observe(value, "measured", 2.)
        value = episode()
        value["motors"] = [[1., 1., 1., -0.1]]
        with self.assertRaisesRegex(ValueError, "Applied motor violation"):
            check.observe(value, "measured", 2.)

    def test_aggregate_rounding_tolerance_never_applies_to_control_identity(self):
        differences = []
        check.compare_metrics({"p95_ms": 12.3456789}, {"p95_ms": 12.3456789 + 1e-10}, ("group",), differences)
        self.assertEqual(differences, [])
        check.compare_metrics({"scheduled": 960}, {"scheduled": 959}, ("group",), differences)
        self.assertEqual(differences[0]["field"], "scheduled")
        a, b = decision(), decision()
        self.assertTrue(check.decision_equal(a, b))
        b["queue"][0][0] = float(np.nextafter(b["queue"][0][0], np.inf))
        self.assertFalse(check.decision_equal(a, b))

    def test_truncated_cost_cannot_be_declared_full_duration(self):
        value = episode(complete=False)
        value["selection_cost"] = value["observed_cost"]
        with self.assertRaisesRegex(ValueError, "full-duration cost"):
            check.observe(value, "measured", 2.)


if __name__ == "__main__":
    unittest.main()

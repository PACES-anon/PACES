"""Scientific edge cases in descriptive cross-board output comparison."""
import unittest

import json

from .compare_boards import field_difference, field_summary, latency_summary


class CompleteOutputDifferenceTests(unittest.TestCase):
    def test_signed_zero_is_not_bitwise_identity(self):
        d = field_difference({"queue": [[0.0] * 4]}, {"queue": [[-0.0] * 4]}, "queue")
        self.assertTrue(d["shape_equal"])
        self.assertFalse(d["complete_bitwise_equal"])
        self.assertEqual(d["complete_max_abs_difference"], 0.0)
        self.assertNotEqual(d["left_array_sha256"], d["right_array_sha256"])

    def test_different_horizons_are_never_truncated(self):
        d = field_difference({"queue": [[1.0] * 4] * 40}, {"queue": [[1.0] * 4] * 30}, "queue")
        self.assertFalse(d["shape_equal"])
        self.assertFalse(d["complete_bitwise_equal"])
        self.assertIsNone(d["complete_max_abs_difference"])
        self.assertEqual(d["left_shape"], [40, 4])
        self.assertEqual(d["right_shape"], [30, 4])

    def test_all_motor_coordinates_are_compared(self):
        d = field_difference({"queue": [[1., 2., 3., 4.], [5., 6., 7., 8.]]},
                             {"queue": [[1., 2., 3., 4.], [5., 6., 7., 8.00001]]}, "queue")
        self.assertFalse(d["complete_bitwise_equal"])
        self.assertAlmostEqual(d["complete_max_abs_difference"], 1e-5)

    def test_missing_and_null_are_not_conflated(self):
        d = field_difference({}, {"previous_controls": None}, "previous_controls")
        self.assertFalse(d["same_availability"])
        self.assertFalse(d["both_numeric"])
        d = field_difference({"previous_controls": None}, {"previous_controls": None}, "previous_controls")
        self.assertTrue(d["same_availability"])
        self.assertNotIn("complete_max_abs_difference", d)

    def test_optional_absence_never_becomes_zero_error(self):
        d = field_difference({}, {}, "solver_nominal_J")
        s = field_summary([{"fields": {"solver_nominal_J": d}}], "solver_nominal_J")
        self.assertEqual(s["same_availability"], 1)
        self.assertEqual(s["both_numeric"], 0)
        self.assertIsNone(s["maximum_complete_abs_difference"])

    def test_complete_queue_deadline_includes_exact_boundary(self):
        plans = [{"wall_ns": n, "converged": True, "independent_queue_check": True}
                 for n in (4999999, 5000000, 5000001)]
        s = latency_summary(plans)
        self.assertEqual(s["valid_complete_queue_within_5ms"], 2)
        self.assertEqual(json.loads(json.dumps(s)), s)


if __name__ == "__main__":
    unittest.main()

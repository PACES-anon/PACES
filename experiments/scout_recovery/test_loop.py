"""Regression checks for independent recovery-queue and diagnostic logging."""

import unittest

from . import loop


class QueueReplayTests(unittest.TestCase):
    def test_checks_first_future_speed_from_actual_initial_measurement(self):
        recovered = dict(T=1, observation=[0., 0., 0., .756, -.756], queue=[[.70, -.70]])
        self.assertEqual(loop.wheel_violation(recovered), (0., 0., 0.))
        still_outside = recovered | dict(queue=[[.75, -.75]])
        speed, accel, target = loop.wheel_violation(still_outside)
        self.assertGreater(speed, 0.)
        self.assertEqual((accel, target), (0., 0.))

    def test_reconstructs_acceleration_even_for_in_box_targets(self):
        p = dict(T=1, observation=[0., 0., 0., .1, 0.], queue=[[-.6, 0.]])
        speed, accel, target = loop.wheel_violation(p)
        self.assertGreater(accel, 0.)
        self.assertEqual((speed, target), (0., 0.))

    def test_auxiliary_metrics_follow_attempts_including_errors(self):
        class Planner:
            def plan(self, case, method, gate):
                if case < 0:
                    raise ValueError("invalid observation")
                return {"selected_repaired": True, "repaired_candidates": 2}

        planner = loop.RecordedRequests(Planner())
        with self.assertRaises(ValueError):
            planner.plan(-1, "adaptive", None)
        planner.plan(0, "adaptive", None)
        row = {"plans": [{"status": "error"}, {"status": "busy"}, {"status": "late"}]}
        planner.attach(row)
        self.assertEqual(row["plans"][0], {"status": "error"})
        self.assertEqual(row["plans"][1], {"status": "busy"})
        self.assertEqual(row["plans"][2], {"status": "late", "selected_repaired": True,
                                         "repaired_candidates": 2})
        self.assertEqual(planner.details, [])

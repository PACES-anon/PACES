"""Dispatch-only change: fresh nominal command, older tube feedback preserved."""

import unittest

import numpy as np

from experiments.orbital_fast import design, run
from experiments.orbital_fast.dispatch_ablation import fresh_nominal_command, one


class DispatchAblationTests(unittest.TestCase):
    def test_fresh_policy_changes_command_instead_of_relabelling_clipping(self):
        model = design.model()
        x = np.asarray(design.original.X0)
        u = np.array([1.0, -0.9683966770991111, 0.0])
        queue = {
            "slot": 0,
            "horizon": 2,
            "inputs": [u.tolist(), [0.2, 0.1, 0.0]],
            "states": [x.tolist(), (model["A"] @ x + model["B"] @ u).tolist()],
        }
        a, _ = run.transition(model, 0.015)
        actual = a @ x
        prior, _ = run.command(model, queue, 0, actual, 0.015)
        fresh, _ = fresh_nominal_command(model, queue, 0, actual, 0.015)
        self.assertGreater(prior[0], 1 + run.CONSTRAINT_TOL)
        np.testing.assert_array_equal(fresh, u)
        self.assertGreater(np.linalg.norm(fresh - np.clip(prior, -1, 1)), 1e-4)

    def test_older_queue_feedback_is_identical(self):
        model = design.model()
        queue = {
            "slot": 0,
            "horizon": 2,
            "inputs": [[0.0, 0.0, 0.0], [0.2, 0.1, 0.0]],
            "states": [[0.0] * 6, [0.0] * 6],
        }
        state = np.array([0.0, 0.0, 0.0, 0.00001, -0.00001, 0.0])
        expected, _ = run.command(model, queue, 1, state)
        actual, _ = fresh_nominal_command(model, queue, 1, state)
        np.testing.assert_array_equal(expected, actual)

    def test_new_streams_are_refused_before_simulation(self):
        case = next(c for c in design.cases("new"))
        with self.assertRaises(ValueError):
            one(case, "fresh_nominal", None)


if __name__ == "__main__":
    unittest.main()

"""Regression checks for measured-delay orbital plant and whole-queue audit."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.atcs_orbital import design
from experiments.atcs_orbital.audit import compare
from experiments.atcs_orbital.run import episode, terminal_membership, transition


class OrbitalRunnerTest(unittest.TestCase):
    def test_exact_split_matches_published_discrete_plant(self):
        model = design.model()
        dt = model["dt_s"]
        a, b = transition(model, dt)
        np.testing.assert_allclose(a, model["A"], atol=1e-15)
        np.testing.assert_allclose(b, model["B"], atol=1e-15)
        a0, b0 = transition(model, 0.035)
        a1, b1 = transition(model, dt - 0.035)
        np.testing.assert_allclose(a1 @ a0, a, atol=1e-15)
        np.testing.assert_allclose(a1 @ b0 + b1, b, atol=1e-15)

    def test_terminal_zonotope_does_not_use_box_outer_bound(self):
        g = np.zeros((6, 1))
        g[:2, 0] = 1e-6
        inside, outside = np.zeros(6), np.zeros(6)
        inside[:2] = (0.8e-6, 0.8e-6)
        outside[:2] = (0.8e-6, -0.8e-6)
        self.assertTrue(terminal_membership(inside, g))
        self.assertFalse(terminal_membership(outside, g))

    def test_delayed_installation_changes_the_plant(self):
        model = dict(design.model(), max_slots=1)
        x = np.zeros(6)
        u = np.array([0.4, -0.2, 0.1])
        target = model["B"] @ u
        fake = SimpleNamespace(reset=lambda: None, commit=lambda plan: None)
        row = {
            "slot": 0,
            "observation": x.tolist(),
            "history": None,
            "status": "accepted",
            "elapsed_ns": 20_000_000,
            "latency_ms": 20.0,
            "delivered": False,
            "horizon": 1,
            "inputs": [u.tolist()],
            "states": [x.tolist(), target.tolist()],
            "generators": [[]] * 6,
            "branch": "C1",
            "solved_lps": 1,
        }
        case = SimpleNamespace(case_id="synthetic", x0=x)
        with (
            patch("experiments.atcs_orbital.run.design.model", return_value=model),
            patch(
                "experiments.atcs_orbital.run.design.load",
                return_value=np.zeros((1, 6)),
            ),
            patch(
                "experiments.atcs_orbital.run.design.preview",
                return_value=(target[None], None, None),
            ),
            patch(
                "experiments.atcs_orbital.run.design.cone",
                return_value=(np.zeros((1, 6)), np.ones(1)),
            ),
            patch(
                "experiments.atcs_orbital.run.propose",
                side_effect=lambda *args: (dict(row), None),
            ),
        ):
            immediate = episode(case, "atcs", 50, "test", fake, immediate=True)
            delayed = episode(case, "atcs", 50, "test", fake)
            missed = episode(case, "atcs", 10, "test", fake)
        np.testing.assert_allclose(immediate["sample_states"][-1], target, atol=1e-14)
        self.assertTrue(immediate["success"])
        self.assertEqual(delayed["segments"][0][1], 0.02)
        self.assertGreater(
            np.max(abs(np.asarray(delayed["sample_states"][-1]) - target)), 1e-8
        )
        self.assertFalse(missed["logs"][0]["delivered"])
        np.testing.assert_array_equal(missed["sample_states"][-1], x)

    def test_entire_control_queue_is_checked(self):
        plan = {
            "status": "valid",
            "horizon": 2,
            "branch": "C1",
            "objective": 2.0,
            "inputs": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "states": [[0.0] * 6] * 3,
            "generators": [[]] * 6,
        }
        other = dict(plan, inputs=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.001]])
        self.assertFalse(compare(plan, other)["match"])


if __name__ == "__main__":
    unittest.main()

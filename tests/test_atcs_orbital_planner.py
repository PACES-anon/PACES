"""Numerical equivalence and published ATCS semantics, beyond smoke coverage."""

import unittest

import numpy as np

from experiments.atcs_orbital.design import X0, model, preview
from experiments.atcs_orbital.planner import Planner, SearchLimit


def assert_feasible(planner, plan, x, ref, rows, rhs):
    n = plan.horizon
    np.testing.assert_allclose(plan.states[0], x, atol=2e-9, rtol=0)
    residual = (
        plan.states[1:] - plan.states[:-1] @ planner.A.T - plan.inputs @ planner.B.T
    )
    assert abs(residual).max() < 2e-9
    assert np.all(plan.inputs >= planner.input_boxes[:n, :, 0] - 2e-9)
    assert np.all(plan.inputs <= planner.input_boxes[:n, :, 1] + 2e-9)
    for j in range(1, n):
        margin = abs(rows[j] @ planner.tube_sets[j]).sum(axis=1)
        assert np.max(rows[j] @ plan.states[j] - rhs[j] + margin) < 2e-9
    expected = n + np.sum(abs(plan.states - ref[: n + 1]) @ planner.q)
    expected += np.sum(abs(plan.inputs) @ planner.r)
    assert abs(plan.objective - expected) < 1e-10


class OrbitalPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        specification = model().copy()
        specification["cap"] = 48
        cls.planners = {
            mode: Planner(specification, mode)
            for mode in ("atcs", "screen", "exhaustive")
        }

    def test_full_scan_and_screens_preserve_entire_solution(self):
        planners = self.planners
        solutions = {}
        refs, rows, rhs = preview(0, 49)
        for name, planner in planners.items():
            planner.reset()
            answer = planner.plan(X0, refs, rows, rhs)
            assert_feasible(planner, answer, X0, refs, rows, rhs)
            assert answer.global_horizon_certified
            np.testing.assert_allclose(
                answer.states[-1], refs[answer.horizon], atol=2e-9, rtol=0
            )
            solutions[name] = answer
        for other in (solutions["atcs"], solutions["exhaustive"]):
            assert other.horizon == solutions["screen"].horizon
            assert other.objective == solutions["screen"].objective
            np.testing.assert_array_equal(other.inputs, solutions["screen"].inputs)
            np.testing.assert_array_equal(other.states, solutions["screen"].states)
        assert solutions["screen"].solved_lps < solutions["atcs"].solved_lps

    def test_c2_uses_previous_horizon_power_and_exact_zonotope(self):
        planners = self.planners
        refs, rows, rhs = preview(7, 49)
        planner = planners["atcs"]
        # One-step equality arrival is generically infeasible for this state, but
        # the exact Algorithm 1 terminal enlargement makes C2 feasible at N=1.
        terminal_error = 0.4 * planner.generators[1][:, 0]
        x = np.linalg.solve(planner.A, refs[1] + terminal_error)
        history = {"horizon": 2, "objective": 2.0, "generators": np.empty((6, 0))}
        answers = []
        for name in ("atcs", "screen", "exhaustive"):
            candidate = planners[name]
            candidate.restore(history)
            answer = candidate.plan(x, refs, rows, rhs)
            assert answer.branch == "C2" and answer.horizon == 1
            np.testing.assert_array_equal(answer.generators, candidate.generators[1])
            coefficients = np.linalg.solve(
                answer.generators, answer.states[-1] - refs[1]
            )
            assert abs(coefficients).max() <= 1 + 2e-7
            assert_feasible(candidate, answer, x, refs, rows, rhs)
            answers.append(answer)
        for other in answers[1:]:
            assert other.objective == answers[0].objective
            np.testing.assert_array_equal(other.inputs, answers[0].inputs)

    def test_forecast_capacity_does_not_silently_truncate_horizon(self):
        specification = model().copy()
        specification["cap"] = 7
        planner = Planner(specification, "atcs")
        with self.assertRaises(SearchLimit) as caught:
            planner.plan(X0, *preview(0, 8))
        assert caught.exception.solved_lps == 7

    def test_eq9_does_not_add_terminal_or_initial_cone_constraints(self):
        planners = self.planners
        planner = planners["screen"]
        planner.reset()
        x = np.zeros(6)
        refs = np.zeros((49, 6))
        # Deliberately impossible cone at every stage. N=1 has no intermediate
        # stage, so the actual Eq.9 problem still has the zero-input optimum J=1.
        rows = np.zeros((49, 4, 6))
        rhs = -np.ones((49, 4))
        answer = planner.plan(x, refs, rows, rhs)
        assert answer.horizon == 1 and answer.objective == 1
        np.testing.assert_array_equal(answer.inputs, np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()

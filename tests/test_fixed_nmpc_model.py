"""Independent physical oracles for the fixed-horizon NMPC comparison.

No validation cohort is imported or generated. CasADi/OCP-description checks
are optional dependencies; no test compiles or runs an acados solver.
"""

import hashlib
import importlib.util
import itertools
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import backend
from reproduction.flight_plant import SYSTEMS_SHA256

HOVER_MOTOR = 9.81 / 4.0
GOAL = np.array([0.0, 0.0, 1.0] + [0.0] * 9)
STATE_WEIGHTS = np.array([5, 5, 5, 1, 1, 1, 20, 20, 10, 1, 1, 1])


def physical_mixer():
    """Construct torque from arm cross force, independently of backend.MIX."""
    locations = (
        0.20 / np.sqrt(2.0) * np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]])
    )
    torques = np.cross(locations, np.array([0.0, 0.0, 1.0])).T
    torques[2] = 0.016 * np.array([1, -1, 1, -1])
    return np.vstack([np.ones(4), torques])


def scalar_cost(states, controls):
    """Scalar, physical-unit evaluation; no backend objective/configuration used."""
    value = 0.05 * len(controls)
    for state, control in zip(states[:-1], controls, strict=True):
        value += 0.5 * sum(
            float(w) * float(x - g) ** 2
            for w, x, g in zip(STATE_WEIGHTS, state, GOAL, strict=True)
        )
        value += 0.5 * 0.08 / HOVER_MOTOR**2 * sum(float(u) ** 2 for u in control)
    value += 150.0 * sum(float(e) ** 2 for e in states[-1] - GOAL)
    return value


def original_plant():
    default = Path(__file__).resolve().parents[3] / "work" / "hop"
    source = Path(os.environ.get("HOP_TUTORIAL", default)) / "systems.py"
    if not source.is_file():
        raise unittest.SkipTest("Set HOP_TUTORIAL to the pinned upstream checkout")
    if hashlib.sha256(source.read_bytes()).hexdigest() != SYSTEMS_SHA256:
        raise AssertionError("HOP_TUTORIAL does not contain the pinned plant")
    spec = importlib.util.spec_from_file_location("_fixed_nmpc_oracle_hop", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_quadrotor(dt=0.05)[0]


def oracle_rollout(plant, state, controls):
    trajectory = [np.array(state, copy=True)]
    for command in controls:
        trajectory.append(
            plant(trajectory[-1], physical_mixer() @ (command + HOVER_MOTOR))
        )
    return np.array(trajectory)


def central_jacobian(function, point, epsilon=1e-6):
    columns = []
    for j in range(len(point)):
        step = np.zeros_like(point)
        step[j] = epsilon
        columns.append(
            (function(point + step) - function(point - step)) / (2 * epsilon)
        )
    return np.column_stack(columns)


class FixedNmpcPhysicalOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = staticmethod(original_plant())

    def test_motor_geometry_and_every_box_vertex_match_original_wrench_plant(self):
        np.testing.assert_allclose(backend.MIX, physical_mixer(), rtol=0, atol=1e-16)
        np.testing.assert_allclose(
            backend.discrete_step(GOAL, np.zeros(4)), GOAL, rtol=0, atol=1e-15
        )
        for corner in itertools.product((0.0, 4.905), repeat=4):
            forces = np.array(corner)
            expected = self.plant(GOAL, physical_mixer() @ forces)
            actual = backend.discrete_step(GOAL, forces - HOVER_MOTOR)
            np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)

    def test_nonlinear_step_and_complete_rollout_match_original_numpy_plant(self):
        # Unit-test states are independent synthetic values, not experiment starts.
        rng = np.random.default_rng(78203)
        for _ in range(12):
            state = GOAL + rng.uniform(-0.3, 0.3, 12)
            controls = rng.uniform(-0.15, 0.15, (10, 4))
            expected = oracle_rollout(self.plant, state, controls)
            actual = backend.rollout(state, controls)
            np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=2e-14)
            self.assertAlmostEqual(
                backend.objective(backend.case_for(10), actual, controls),
                scalar_cost(expected, controls),
                delta=2e-10,
            )

    @unittest.skipUnless(importlib.util.find_spec("casadi"), "CasADi is not installed")
    def test_symbolic_model_and_jacobians_match_original_plant_finite_differences(self):
        import casadi as ca

        x, u, expression = backend.symbolic_dynamics()
        function = ca.Function(
            "independent_quad_check",
            [x, u],
            [expression, ca.jacobian(expression, x), ca.jacobian(expression, u)],
        )
        f = lambda s, c: self.plant(s, physical_mixer() @ (c + HOVER_MOTOR))
        for state in (
            GOAL,
            GOAL
            + np.array(
                [0.2, -0.3, 0.1, 0.3, -0.2, 0.1, 0.22, -0.31, 0.47, 0.4, -0.2, 0.3]
            ),
        ):
            command = np.array([0.17, -0.08, 0.03, -0.11])
            value, a, b = map(np.asarray, function(state, command))
            np.testing.assert_allclose(
                value.ravel(), f(state, command), rtol=2e-14, atol=2e-14
            )
            np.testing.assert_allclose(
                a,
                central_jacobian(lambda s, c=command: f(s, c), state),
                rtol=2e-7,
                atol=3e-9,
            )
            np.testing.assert_allclose(
                b,
                central_jacobian(lambda c, s=state: f(s, c), command),
                rtol=2e-7,
                atol=3e-9,
            )
        _, a, b = map(np.asarray, function(GOAL, np.zeros(4)))
        case = backend.case_for(10)
        np.testing.assert_allclose(a, case.A, rtol=0, atol=1e-14)
        np.testing.assert_allclose(b, case.B, rtol=0, atol=1e-14)


class FixedNmpcCostAndShiftTests(unittest.TestCase):
    def test_discrete_sum_cost_includes_initial_stage_terminal_and_physical_effort(
        self,
    ):
        n = 10
        states = GOAL + np.arange((n + 1) * 12).reshape(n + 1, 12) / 1000.0
        controls = np.arange(n * 4).reshape(n, 4) / 100.0 - 0.1
        self.assertAlmostEqual(
            backend.objective(backend.case_for(n), states, controls),
            scalar_cost(states, controls),
            places=12,
        )
        case = backend.case_for(n)
        np.testing.assert_array_equal(case.q, STATE_WEIGHTS)
        np.testing.assert_allclose(
            case.r, np.full(4, 0.08 / HOVER_MOTOR**2), rtol=0, atol=0
        )
        np.testing.assert_array_equal(case.qf, np.full(12, 300.0))

    def test_elapsed_shift_handles_four_eight_and_expired_slots_without_mutation(self):
        old = np.arange(40, dtype=float).reshape(10, 4)
        saved = old.copy()
        for shift in (0, 4, 8, 10, 12):
            expected = np.zeros_like(old)
            if shift < 10:
                expected[: 10 - shift] = saved[shift:]
            actual = backend.shifted_controls(old, 10, shift)
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(old, saved)
        np.testing.assert_array_equal(
            backend.shifted_controls(None, 10, 4), np.zeros((10, 4))
        )
        for invalid in (-1, 1.5):
            with self.assertRaises(ValueError):
                backend.shifted_controls(old, 10, invalid)

    @unittest.skipUnless(
        importlib.util.find_spec("acados_template"), "acados_template is not installed"
    )
    def test_actual_ocp_weights_scaling_and_boxes_recover_the_same_scalar_objective(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            for scheme in ("SQP_RTI", "SQP"):
                ocp = backend.build_ocp(10, scheme, directory)
                options = ocp.solver_options
                self.assertEqual(options.integrator_type, "DISCRETE")
                self.assertEqual(options.nlp_solver_type, scheme)
                self.assertEqual(options.nlp_solver_max_iter, 20)
                self.assertEqual(options.nlp_solver_tol_stat, 1e-6)
                self.assertEqual(options.qp_solver_warm_start, 0)
                np.testing.assert_array_equal(options.cost_scaling, np.ones(11))
                np.testing.assert_array_equal(ocp.constraints.idxbu, np.arange(4))
                np.testing.assert_array_equal(
                    ocp.constraints.lbu, np.full(4, -HOVER_MOTOR)
                )
                np.testing.assert_array_equal(
                    ocp.constraints.ubu, np.full(4, HOVER_MOTOR)
                )
                states = GOAL + np.arange(132).reshape(11, 12) / 1000.0
                controls = np.arange(40).reshape(10, 4) / 100.0
                value = 0.05 * 10
                for k in range(10):
                    residual = (
                        ocp.cost.Vx @ states[k]
                        + ocp.cost.Vu @ controls[k]
                        - ocp.cost.yref
                    )
                    value += (
                        0.5 * options.cost_scaling[k] * residual @ ocp.cost.W @ residual
                    )
                residual = ocp.cost.Vx_e @ states[-1] - ocp.cost.yref_e
                value += (
                    0.5 * options.cost_scaling[-1] * residual @ ocp.cost.W_e @ residual
                )
                self.assertAlmostEqual(value, scalar_cost(states, controls), places=12)


class FakeNonlinearSolver:
    """Return a controlled imperfect shooting iterate without running a solver."""

    def __init__(self, controls, states, status=0):
        self.controls, self.states, self.status = controls, states, status
        self.guesses = {}

    def set(self, stage, field, value):
        self.guesses[stage, field] = np.array(value, copy=True)

    def constraints_set(self, stage, field, value):
        self.guesses[stage, field] = np.array(value, copy=True)

    def options_set(self, field, value):
        pass

    def solve(self):
        return self.status

    def get(self, stage, field):
        return {"u": self.controls, "x": self.states}[field][stage].copy()

    def get_residuals(self, recompute=False):
        return np.array([0.2, 0.3, 0.0, 0.0])

    def get_stats(self, field):
        return {"sqp_iter": 20 if self.status == 2 else 1, "time_tot": 0.0}[field]


class FixedNmpcRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = staticmethod(original_plant())

    def controller(self, scheme, status):
        instance = backend.FixedNmpc.__new__(backend.FixedNmpc)
        instance.horizon, instance.scheme = 10, scheme
        instance.case = backend.case_for(10)
        instance.previous = np.full((10, 4), 0.01)
        controls = np.full((10, 4), 0.02)
        shooting_states = np.tile(GOAL + 0.1, (11, 1))
        instance.solver = FakeNonlinearSolver(controls, shooting_states, status)
        return instance

    def test_rti_replays_controls_instead_of_pricing_imperfect_shooting_states(self):
        from experiments.fixed_nmpc.run import validate_queue

        controller = self.controller("SQP_RTI", 0)
        observed = GOAL + np.array([0.1, -0.1, 0.2] + [0.0] * 9)
        result = controller.request(observed, elapsed_stages=8)
        self.assertNotIn("error", result)
        result = validate_queue(observed, result)
        controls = np.asarray(result["queue"]) - HOVER_MOTOR
        reference = oracle_rollout(self.plant, observed, controls)
        np.testing.assert_allclose(result["states"], reference, rtol=1e-14, atol=1e-14)
        self.assertAlmostEqual(
            result["common_rollout_J"], scalar_cost(reference, controls), places=11
        )
        self.assertGreater(result["trajectory_defect"], 0.01)
        self.assertNotAlmostEqual(result["common_rollout_J"], result["J"], places=5)
        self.assertFalse(result["converged"])
        np.testing.assert_array_equal(
            controller.solver.guesses[0, "u"], np.full(4, 0.01)
        )
        np.testing.assert_array_equal(controller.solver.guesses[2, "u"], np.zeros(4))

    def test_iteration_limited_sqp_is_usable_without_claiming_convergence(self):
        from experiments.fixed_nmpc.run import validate_queue

        result = self.controller("SQP", 2).request(GOAL, elapsed_stages=4)
        self.assertNotIn("error", result)
        result = validate_queue(GOAL, result)
        self.assertEqual(result["status"], 2)
        self.assertTrue(result["iteration_limit"])
        self.assertFalse(result["converged"])
        self.assertGreater(result["trajectory_defect"], 0.0)

    def test_failed_request_clears_stale_nominal_history(self):
        controller = self.controller("SQP_RTI", 1)
        result = controller.request(GOAL, elapsed_stages=4)
        self.assertIn("error", result)
        self.assertIsNone(controller.previous)
        controller.solver.status = 0
        result = controller.request(GOAL, elapsed_stages=4)
        self.assertNotIn("error", result)
        self.assertFalse(result["warm_started"])
        for k in range(10):
            np.testing.assert_array_equal(
                controller.solver.guesses[k, "u"], np.zeros(4)
            )

    def test_request_timer_starts_before_observation_dependent_initialization(self):
        from unittest.mock import patch

        events = []

        def clock():
            events.append("clock")
            return len(events) * 1000

        class Observation:
            def __array__(self, dtype=None, copy=None):
                events.append("observation")
                return np.array(GOAL, dtype=dtype, copy=True)

        controller = self.controller("SQP_RTI", 0)
        with patch.object(backend, "perf_counter_ns", clock):
            result = controller.request(Observation(), elapsed_stages=0)
        self.assertNotIn("error", result)
        self.assertEqual(events, ["clock", "observation", "clock"])
        self.assertEqual(result["wall_ns"], 2000)


if __name__ == "__main__":
    unittest.main()

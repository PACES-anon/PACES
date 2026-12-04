import unittest
from dataclasses import replace

import numpy as np

from .tasks import (
    CONTROL_DT,
    DURATION,
    HOVER,
    LEVER,
    PAIR_LIMIT,
    PHYSICS_DT,
    SATURATION_FRACTION,
    TICKS,
    Plant,
    _accelerations,
    actuator_commands,
    cases,
    disturbances,
    get_model,
    metrics,
    physical_output,
    reference,
)


class TaskTests(unittest.TestCase):
    def test_small_signal_models_match_plant_linearization(self):
        eps = 1e-6
        for robot, trim in (
            ("rotor", [0, 1.5, 0, 0, 0, 0]),
            ("arm", [0.1, 0.55, 0, 0]),
        ):
            m = get_model(robot)
            x = np.asarray(trim, dtype=float)
            u = np.zeros(2)
            nx = len(x)

            def flow(y, force):
                return np.r_[y[nx // 2 :], _accelerations(robot, y, force)]

            fdA = np.column_stack(
                [
                    (flow(x + e, u) - flow(x - e, u)) / (2 * eps)
                    for e in eps * np.eye(nx)
                ]
            )
            fdB = np.column_stack(
                [(flow(x, u + e) - flow(x, u - e)) / (2 * eps) for e in eps * np.eye(2)]
            )
            np.testing.assert_allclose(fdA, m["Ac"], atol=6.0e-6)
            np.testing.assert_allclose(fdB, m["Bc"], atol=6.0e-7)
            A = m["A_tick"]
            B = m["B_tick"]
            n = round(CONTROL_DT / PHYSICS_DT)
            np.testing.assert_allclose(
                np.linalg.matrix_power(A, n), m["A"], atol=1.0e-12
            )
            np.testing.assert_allclose(
                sum(np.linalg.matrix_power(A, j) @ B for j in range(n)),
                m["B"],
                atol=1.0e-12,
            )

    def test_task_pairing_and_reference_velocity(self):
        cohort = cases()
        self.assertEqual(len(cohort), 24)
        self.assertEqual(len(set(c.case_id for c in cohort)), 24)
        for robot in ("rotor", "arm"):
            selected = [c for c in cohort if c.robot == robot]
            for a, b in zip(selected[:6], selected[6:]):
                self.assertEqual((a.seed, a.x0), (b.seed, b.x0))
                np.testing.assert_array_equal(disturbances(a), disturbances(b))
                n = len(b.x0) // 2
                t = 1.3
                eps = 1.0e-5
                derivative = (reference(b, t + eps)[:n] - reference(b, t - eps)[:n]) / (
                    2 * eps
                )
                np.testing.assert_allclose(derivative, reference(b, t)[n:], atol=1.0e-8)
                self.assertTrue(np.any(abs(reference(b, t)[n:]) > 0))
                self.assertTrue(np.all(reference(b, 3.5)[n:] == 0))

    def test_joint_wrench_faces_attainable_and_actuator_lag(self):
        case = cases()[0]
        m = get_model("rotor")
        case = replace(case, x0=(0.0, 1.5, 0.0, 0.0, 0.0, 0.0))
        p = Plant(case, m, np.zeros((TICKS, 3)))
        states = [p.state.copy()]
        raw = []
        applied = []
        actual = []
        for _ in range(30):
            states.append(p.step([0.0, 1.2]).copy())
            raw.append(p.raw.copy())
            applied.append(p.applied.copy())
            actual.append(p.actual.copy())
        result = metrics(case, m, states, raw, applied, actual)
        np.testing.assert_array_equal(p.applied, [0, PAIR_LIMIT])
        np.testing.assert_allclose(
            actuator_commands("rotor", p.applied),
            np.array([0, PAIR_LIMIT, PAIR_LIMIT, 0]) + HOVER,
        )
        np.testing.assert_allclose(
            physical_output("rotor", p.applied)[-2:],
            [4 * HOVER + 2 * PAIR_LIMIT, 2 * LEVER * PAIR_LIMIT],
        )
        self.assertTrue(
            np.all(np.asarray(result["axis_peak_fraction"]) >= SATURATION_FRACTION)
        )
        self.assertGreater(result["both_near_ticks"], 0)
        self.assertLess(actual[0][1], applied[0][1])
        self.assertEqual(
            result["violation_events"],
            dict(state=0, raw=1, applied=0, actual=0, physical_motor=0),
        )

    def test_final_hold_accounts_for_entire_interval(self):
        case = next(c for c in cases() if c.task == "arm_reach")
        m = get_model("arm")
        times = np.arange(TICKS + 1) * PHYSICS_DT
        states = reference(case, times)
        inputs = np.zeros((TICKS, 2))
        self.assertTrue(metrics(case, m, states, inputs, inputs, inputs)["success"])
        states[-4, 1] += 2 * m["thresholds"][1]
        self.assertFalse(metrics(case, m, states, inputs, inputs, inputs)["success"])
        self.assertAlmostEqual(times[-1], DURATION)

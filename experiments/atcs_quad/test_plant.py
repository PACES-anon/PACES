"""Checks for reference timing, paired forcing and the command/actuator interface."""
import unittest

import numpy as np

from . import plant


class PlantTests(unittest.TestCase):
    def test_frozen_tasks_and_forcing(self):
        starts = plant.cases()
        self.assertEqual(starts, plant.cases())
        self.assertEqual(len({c.case_id for c in starts}), 12)
        for fixed, moving in zip(starts[:6], starts[6:]):
            self.assertEqual((fixed.z0, fixed.v0, fixed.seed), (moving.z0, moving.v0, moving.seed))
            ticks = np.arange(1200)
            full = np.array([plant.disturbance(moving, k) for k in ticks])
            np.testing.assert_array_equal(full, [plant.disturbance(fixed, k) for k in ticks])
            np.testing.assert_array_equal(full[::5], [plant.disturbance(moving, k) for k in ticks[::5]])
            self.assertLessEqual(np.max(np.abs(full)), plant.DISTURBANCE_BOUND_MPS2)

    def test_reference_velocity_and_terminal_hold(self):
        case = plant.cases()[6]
        t = np.linspace(0.5, 2.7, 25)
        epsilon = 1e-5
        numerical_v = (plant.reference(case, t + epsilon)[:, 0]
                       - plant.reference(case, t - epsilon)[:, 0]) / (2 * epsilon)
        np.testing.assert_allclose(plant.reference(case, t)[:, 1], numerical_v, atol=2e-9)
        np.testing.assert_array_equal(plant.reference(case, 3.), plant.reference(case, 9.))
        self.assertEqual(plant.reference(case, 3.)[1], 0.0)

    def test_step_keeps_requested_accepted_and_achieved_forces(self):
        case = plant.cases()[0]
        physical = plant.Plant(case)
        matched = plant.Plant(case, matched=True)
        request = plant.motors_from_acceleration(8.)
        physical.step(request)
        matched.step(request)
        np.testing.assert_array_equal(physical.raw_motor_n, request)
        np.testing.assert_array_equal(physical.accepted_motor_n, np.full(4, plant.COMMAND_MAX_N))
        relaxation = -np.expm1(-plant.DT / plant.MOTOR_TAU_S)
        expected = plant.HOVER_MOTOR_N + relaxation * (plant.COMMAND_MAX_N - plant.HOVER_MOTOR_N)
        np.testing.assert_allclose(physical.motor_n, np.full(4, expected), atol=1e-14)
        np.testing.assert_array_equal(matched.motor_n, matched.accepted_motor_n)
        resultant = plant.wrench(physical.motor_n)
        np.testing.assert_allclose(resultant, [4 * expected, 0, 0, 0], atol=1e-14)
        dt, a = plant.DT, 3. + plant.disturbance(case, 0)
        np.testing.assert_allclose(matched.state, [case.z0 + case.v0 * dt + 0.5 * a * dt**2,
                                                   case.v0 + a * dt], atol=1e-14)
        self.assertEqual(physical.time, dt)

    def test_nonvertical_commands_are_not_simulated_as_level_flight(self):
        sim = plant.Plant(plant.cases()[0])
        invalid = plant.motors_from_acceleration(0.)
        invalid[0] += 0.1
        with self.assertRaises(ValueError):
            sim.step(invalid)
        self.assertEqual(sim.tick, 0)


if __name__ == "__main__":
    unittest.main()

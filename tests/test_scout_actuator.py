"""Physical sampled-controller checks on the unchanged official-mesh plant."""
from pathlib import Path
import unittest

import mujoco
import numpy as np

from experiments.scout_actuation.actuator import SampledWheelGovernor
from experiments.scout_mujoco.plant import Plant


MODEL = Path("build/reviewer-live-deps/scout/plant/model.xml")


@unittest.skipUnless(MODEL.exists(), "prepare the pinned Scout model first")
class SampledWheelGovernorTests(unittest.TestCase):
    def setUp(self):
        self.robot = Plant(MODEL)
        self.governor = SampledWheelGovernor(self.robot)

    def moving_reset(self, speed):
        r = self.robot
        r.reset(0., 0., 0.)
        r.data.qvel[0] = speed
        r.data.qvel[r._wheels] = speed/r.radius
        r.data.ctrl[r._drives] = speed/r.radius
        mujoco.mj_forward(r.model, r.data)
        self.governor.reset(r)

    def step(self, target, **kwargs):
        r = self.robot
        before = r.data.qvel[r._wheels].copy()*r.radius
        result = self.governor.command(r, target, **kwargs)
        self.assertTrue(result.feasible)
        self.assertGreater(result.prediction_steps, 0)
        self.assertGreaterEqual(result.wall_seconds, 0.)
        self.assertGreaterEqual(result.cpu_seconds, 0.)
        self.assertLessEqual(np.max(abs(result.motor_targets_mps)), .75)
        r.data.ctrl[r._drives] = result.motor_targets_mps/r.radius
        mujoco.mj_step(r.model, r.data)
        mujoco.mj_forward(r.model, r.data)
        after = r.data.qvel[r._wheels].copy()*r.radius
        np.testing.assert_allclose(after, result.predicted_wheel_speeds_mps,
                                   atol=1e-12, rtol=0.)
        self.assertLessEqual(np.max(abs(after-before))/r.dt, 1.+1e-9)
        self.assertLessEqual(np.max(abs(after)), .75+1e-10)
        return result

    def test_command_does_not_mutate_measured_state_or_model(self):
        r = self.robot
        arrays = {name: getattr(r.data, name).copy() for name in
                  ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "xpos", "xmat")}
        model_arrays = {name: getattr(r.model, name).copy() for name in
                        ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange",
                         "geom_friction", "body_mass", "body_inertia")}
        old_time = r.data.time
        self.governor.command(r, [.7, -.3])
        for name, expected in arrays.items():
            np.testing.assert_array_equal(getattr(r.data, name), expected)
        for name, expected in model_arrays.items():
            np.testing.assert_array_equal(getattr(r.model, name), expected)
        self.assertEqual(old_time, r.data.time)

    def test_initial_hold_then_exhaustion_uses_physical_deceleration(self):
        for speed in (0., .2, .4):
            with self.subTest(speed=speed):
                self.moving_reset(speed)
                for _ in range(100):
                    self.step([speed, speed])
                for _ in range(400):
                    self.step([0., 0.])
                self.assertLess(np.max(abs(self.robot.data.qvel[self.robot._wheels]))
                                * self.robot.radius, 1e-6)

    def test_differential_turn_reversal_and_speed_boundary(self):
        # Includes unequal front/rear contact load: a two-side servo inverse
        # alone did not satisfy four independent acceleration limits here.
        for k in range(2200):
            target = ([.75, .4] if k < 900 else
                      [-.3, .6] if k < 1700 else [0., 0.])
            self.step(target)

    def test_small_planned_acceleration_tracks_continuous_reference(self):
        for _ in range(150):
            r = self.robot
            current = r.data.qvel[r._wheels]*r.radius
            result = self.step([.3, .3], desired_next_mps=current+.25*r.dt)
            np.testing.assert_allclose(result.predicted_wheel_speeds_mps-current,
                                       .25*r.dt, atol=1e-7, rtol=0.)

    def test_infeasible_initial_state_is_reported_not_repaired(self):
        self.moving_reset(2.)
        before = self.robot.data.qvel.copy()
        result = self.governor.command(self.robot, [0., 0.])
        self.assertFalse(result.feasible)
        self.assertGreater(result.predicted_speed_excess_mps+
                           result.predicted_acceleration_excess_mps2, 0.)
        np.testing.assert_array_equal(self.robot.data.qvel, before)

    def test_invalid_input_is_rejected(self):
        for target in ([np.nan, 0.], [0.], [0., 0., 0.]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.governor.command(self.robot, target)


if __name__ == "__main__":
    unittest.main()

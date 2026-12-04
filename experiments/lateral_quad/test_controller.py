"""Verify that every planned motor tick is the command used by the simulation."""

from types import SimpleNamespace
import unittest

import numpy as np

from ..cross_task.design import frozen_cases, frozen_model, preview
from ..cross_task.tasks import PERIOD, TICKS, Plant, actuator_commands
from .controller import make_controller


class MotorQueueTests(unittest.TestCase):
    def test_replay_complete_queue_with_measured_motor_state(self):
        case = next(c for c in frozen_cases() if c.task == "rotor_intercept")
        plant = Plant(case, frozen_model("rotor"), np.zeros((TICKS, 3)))
        plant.actual = np.array([0.09, -0.08])
        controller = make_controller("screen")
        ref = preview(case, 0)
        plan = controller.plan(plant, case, 0, ref)
        controller.validate(plan, plant, case, 0, ref)
        queue = dict(slot=0, **controller.pack(plan))
        nominal = controller.motor_queue(plan)
        rebuilt = controller.motor_queue_from_log(
            dict(
                **queue,
                observation=plant.state.tolist(),
                actual_pair=plant.actual.tolist(),
            )
        )
        np.testing.assert_array_equal(rebuilt, nominal)
        requested = []
        for tick in range(PERIOD * plan.horizon):
            raw = controller.command(queue, tick, plant, case, None)
            plant.step(raw)
            requested.append(actuator_commands("rotor", plant.applied))
        np.testing.assert_allclose(requested, nominal, rtol=0.0, atol=1e-12)

    def test_no_control_without_installed_trajectory(self):
        case = next(c for c in frozen_cases() if c.task == "rotor_intercept")
        obs = SimpleNamespace(state=np.array(case.x0), actual=np.zeros(2))
        controller = make_controller("atcs")
        np.testing.assert_array_equal(
            controller.command(None, 0, obs, case, np.ones(6)), np.zeros(2)
        )


if __name__ == "__main__":
    unittest.main()

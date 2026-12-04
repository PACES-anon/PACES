import unittest

import numpy as np

from .design import frozen_cases, frozen_model, programs
from .immediate import LinearPlant, load_map
from .tasks import PERIOD, TICKS, Plant


class MatchedPlantTests(unittest.TestCase):
    def test_full_control_slot_matches_predictor_plus_integrated_frozen_load(self):
        for robot in ("arm", "rotor"):
            c = next(c for c in frozen_cases() if c.robot == robot)
            m = frozen_model(robot)
            load = programs()[c.case_id + "_load"]
            sim = LinearPlant(c, m, load)
            initial = sim.state.copy()
            force = np.array([0.12, -0.04])
            disturbance = np.zeros_like(initial)
            for j in range(PERIOD):
                sim.step(force)
                disturbance = m["A_tick"] @ disturbance + load_map(robot) @ load[j]
            np.testing.assert_allclose(
                sim.state, m["A"] @ initial + m["B"] @ force + disturbance, atol=2e-12
            )
            np.testing.assert_allclose(sim.actual, force, atol=1.0e-15)

    def test_command_limiter_matches_both_physical_tasks(self):
        for c in (frozen_cases()[0], frozen_cases()[-1]):
            m = frozen_model(c.robot)
            dist = programs()[c.case_id + "_load"]
            exact = LinearPlant(c, m, dist)
            physical = Plant(c, m, dist)
            for command in ([1.0, 2.0], [-3.0, 0.2], [-2.0, -0.9]):
                exact.step(command)
                physical.step(command)
                np.testing.assert_array_equal(exact.applied, physical.applied)

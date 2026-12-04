import math
import unittest

import numpy as np

from experiments.scout_refine.guidance import RefinedGuidance
from experiments.scout_mujoco.planner import SPEED_CAP, TRACK
from .guidance import SettlingGuidance, TRAVEL_PREVIEW_S, YAW_ACCELERATION


class SettlingGuidanceTests(unittest.TestCase):
    def test_wheel_margin_and_nominal_maneuver(self):
        for angle in (0., .1, .3, .7, 1.2, math.pi):
            obs = (-2., 0., angle, 0., 0.)
            base = RefinedGuidance()(obs)
            got = SettlingGuidance()(obs)
            peak_rate = min(2*SPEED_CAP/TRACK, math.sqrt(YAW_ACCELERATION*abs(base[1])))
            margin = SPEED_CAP - TRACK*peak_rate/2
            # In this wheel model the acceleration bound is 1 m/s^2.
            distance = TRAVEL_PREVIEW_S*margin + .5*margin**2
            with self.subTest(angle=angle):
                self.assertAlmostEqual(abs(got[0]), min(abs(base[0]),distance))
                self.assertEqual(math.copysign(1.,got[0]), math.copysign(1.,base[0]))
                np.testing.assert_array_equal(got[1:],base[1:])
        self.assertEqual(SettlingGuidance()((-2.,0.,math.pi,0.,0.))[0],0.)

    def test_reflected_turn_and_actual_wheel_speeds(self):
        x,y,yaw,left,right = -1.6,.35,.4,.45,.55
        first = SettlingGuidance()((x,y,yaw,left,right))
        second = SettlingGuidance()((x,-y,-yaw,right,left))
        np.testing.assert_array_equal(second,[first[0],-first[1],right,left,right,left])

    def test_capture_alignment_and_hysteresis_match_frozen_reference(self):
        first, second = SettlingGuidance(), RefinedGuidance()
        for radius,phase in ((.28,"acquire"),(.07,"align"),(.11,"align"),(.16,"acquire")):
            obs = (-radius,.01,-.7,.27,.35)
            np.testing.assert_array_equal(first(obs),second(obs))
            self.assertEqual(first.phase,phase)
            self.assertEqual(first.phase,second.phase)


if __name__ == "__main__":
    unittest.main()

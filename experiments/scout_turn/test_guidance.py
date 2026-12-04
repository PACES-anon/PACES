"""Regression checks for the independently switchable terminal policy."""
import math
import unittest

import numpy as np

from experiments.adaptive_reach.closed_loop import tracking_state
from .guidance import Guidance


class GuidanceTest(unittest.TestCase):

    def test_baseline_matches_original_all_ranges(self):
        for pos in ((-.9, .3), (-.18, -.07), (.17, .1), (0., 0.)):
            for yaw in (0., .8, -1.65, math.pi):
                obs = (*pos, yaw, .03, -.1)
                np.testing.assert_array_equal(Guidance(False, False)(obs), tracking_state(obs))

    def test_capture_is_inactive_before_approach_radius(self):
        for arc in (False, True):
            obs = (-1.1, -.45, .75, .1, .2)
            np.testing.assert_array_equal(Guidance(arc, True)(obs), Guidance(arc, False)(obs))

    def test_align_then_reacquire_hysteresis(self):
        control = Guidance(False, True)
        for r, phase in ((.4, "approach"), (.3, "acquire"), (.10, "acquire"),
                         (.07, "align"), (.1, "align"), (.121, "acquire")):
            state = control((-r, 0., -.4, .13, .16))
            self.assertEqual(control.phase, phase)
            self.assertEqual(list(state[2:]), [.13, .16, .13, .16])
            if phase == "align":
                self.assertEqual(state[1], -.4)
        self.assertEqual(Guidance(False, True).phase, "approach")

    def test_can_reverse_on_antipodal_tangent(self):
        obs = (-.22, 0., math.pi, 0., 0.)
        for arc in (False, True):
            state = Guidance(arc, True)(obs)
            self.assertGreater(state[0], .0)
            self.assertAlmostEqual(state[1], .0)


if __name__ == "__main__":
    unittest.main()

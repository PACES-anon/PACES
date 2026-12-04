import math
import unittest

import numpy as np

from experiments.scout_mujoco.planner import TAU
from experiments.scout_turn.guidance import Guidance
from .guidance import RefinedGuidance


class BrakingPreviewTests(unittest.TestCase):
    def test_moving_toward_offset_dock_requests_steering_earlier(self):
        obs = (-1., .4, 0., .5, .5)
        out = RefinedGuidance()(obs)
        prior = Guidance(False, True)(obs)
        self.assertGreater(out[1], prior[1])
        self.assertAlmostEqual(out[1], math.atan2(.4, 1. - (.3*.5 + .5**2/2)))
        np.testing.assert_array_equal(out[[0,2,3,4,5]], prior[[0,2,3,4,5]])
        reflected = RefinedGuidance()((-1., -.4, 0., .5, .5))
        self.assertEqual(out[1], -reflected[1])

    def test_does_not_look_back_after_projected_stop_passes_dock(self):
        obs = (-.38, .16, 0., .75, .75)
        np.testing.assert_array_equal(RefinedGuidance()(obs), Guidance(False, True)(obs))

    def test_acquisition_and_alignment_hysteresis(self):
        guidance, prior = RefinedGuidance(), Guidance(False, True)
        np.testing.assert_array_equal(guidance((-.25,.05,.2,.3,.4)), prior((-.25,.05,.2,.3,.4)))
        for i, x in enumerate((-.06, -.1)):
            with self.subTest(i=i):
                obs = (x, .01, -.5, .21, .33)
                state = guidance(obs)
                self.assertEqual(guidance.phase, "align")
                self.assertAlmostEqual(state[0], x*math.cos(-.5)+.01*math.sin(-.5)+TAU*.27)
                self.assertEqual(state[1], -.5)
                np.testing.assert_array_equal(state[2:], [.21,.33,.21,.33])
        guidance((-.13,0.,0.,0.,0.))
        self.assertEqual(guidance.phase, "acquire")

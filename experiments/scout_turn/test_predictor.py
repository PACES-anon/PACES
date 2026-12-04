"""Check exact dock closure, left/right symmetry, branch choice and wheel limits."""
import math
from unittest import TestCase

from experiments.scout_mujoco.planner import SPEED_CAP, TRACK

from .predictor import PREVIEW_S, docking_arc, geometry


class DockingArcTests(TestCase):
    def test_forward_and_reverse_arc_end_at_dock_with_zero_yaw(self):
        for x in (-1., -.01, 0., .01, 1.):
            for y in (-1., -1e-12, 0., 1e-12, 1.):
                with self.subTest(x=x, y=y):
                    length, yaw, curvature = docking_arc(x, y)
                    half_turn = curvature*length/2
                    chord = length*(math.sin(half_turn)/half_turn if half_turn else 1.)
                    self.assertAlmostEqual(x + chord*math.cos(yaw + half_turn), 0.)
                    self.assertAlmostEqual(y + chord*math.sin(yaw + half_turn), 0.)
                    self.assertAlmostEqual(yaw + 2*half_turn, 0.)
                    self.assertLessEqual(abs(half_turn), math.pi/2)

    def test_reflection_reverses_only_heading_and_curvature(self):
        length, yaw, curvature = docking_arc(-1.2, .4)
        self.assertEqual(docking_arc(-1.2, -.4), (length, -yaw, -curvature))
        along, heading = geometry((-1.2,.4,-.3,0.,0.), True)
        self.assertEqual(geometry((-1.2,-.4,.3,0.,0.), True), (along, -heading))

    def test_preview_obeys_both_nominal_wheel_speed_limits(self):
        for x in (-1.3, .6):
            for y in (-.6, 0., .6):
                length, yaw, curvature = docking_arc(x, y)
                along, target = geometry((x, y, yaw, 0., 0.), True)
                with self.subTest(x=x, y=y):
                    self.assertEqual(target, yaw)
                    self.assertGreaterEqual(-along*length, 0.)
                    self.assertLessEqual(abs(along), abs(length))
                    for side in (-1, 1):
                        speed = abs(along*(1 + side*curvature*TRACK/2)/PREVIEW_S)
                        self.assertLessEqual(speed, SPEED_CAP + 1e-15)

    def test_straight_line_and_coincident_target(self):
        self.assertEqual(geometry((-.1,0.,0.,0.,0.), True), (-.1,0.))
        self.assertEqual(geometry((.1,0.,0.,0.,0.), True), (.1,0.))
        self.assertEqual(geometry((0.,0.,1.,0.,0.), True), (0.,0.))
        self.assertEqual(geometry((0.,0.,1.,0.,0.), False), (0.,0.))

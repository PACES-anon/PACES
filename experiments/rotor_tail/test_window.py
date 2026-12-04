import unittest
import numpy as np
from experiments.persson_ldl import problem
from . import window,bounds


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.item = next(v for v in problem.inputs() if v.platform=="rotor" and v.family=="demanding")
        problem.prepare([cls.item])
        bounds.prepare([cls.item])
        window.prepare([cls.item])

    def test_excluded_horizons_and_incumbent(self):
        v = self.item
        old = window.begin(v,"old")
        new = window.begin(v)
        self.assertGreaterEqual(new.first,old.first)
        self.assertGreater(new.first,v.case.first)
        self.assertEqual(old.upper,new.upper)
        cost,queue = problem.recover(v,v.case.cap,new.anchor_controls)
        self.assertAlmostEqual(cost,new.upper,places=9)
        self.assertAlmostEqual(problem.validate_queue(v,v.case.cap,queue),new.upper,places=9)
        self.assertTrue(all(new.floors[h]>new.upper+window.GUARD*max(1.,abs(new.upper))
                            for h in range(v.case.first,new.first)))
        self.assertLessEqual(new.floors[new.first],new.upper+window.GUARD*max(1.,abs(new.upper)))

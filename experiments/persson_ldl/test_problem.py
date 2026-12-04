"""Cross-check stationary PACES matrices and active physical-boundary recovery."""
import unittest

import numpy as np
from experiments.multistep_reach.common import FreePrefix
from . import problem


class PhysicalProblemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = problem.inputs()
        problem.prepare(cls.items)

    def test_fixed_starts_and_relaxed_prefix(self):
        self.assertEqual(len({(v.platform,v.label) for v in self.items}),114)
        for idx in (0,23,42,47,48,49,110,113):
            item = self.items[idx]
            qr = FreePrefix(item.case)
            certificate = problem.prefix(item)
            for t in range(1,item.case.cap):
                qr.advance(item.case)
                truth = qr.free + (t+1)*item.case.price
                floor = certificate.lower(t)
                self.assertLessEqual(floor,truth+1e-11)
                self.assertAlmostEqual(floor,truth,delta=2e-9*max(1,abs(truth)))

    def test_replay_complete_winner(self):
        for i in (0,48,113):
            v = self.items[i]
            u = np.broadcast_to(v.case.umax,(12,len(v.case.r))).copy()
            # For wheel trajectories, only test inputs well inside all speed limits.
            if v.platform=="scout":
                u *= .1
            J,queue = problem.recover(v,12,u)
            self.assertAlmostEqual(J,problem.validate_queue(v,12,queue),places=9)
            broken = queue.copy()
            broken[-1,0] += 20.
            with self.assertRaises((ArithmeticError,ValueError)):
                problem.validate_queue(v,12,broken)

    def test_out_of_tolerance_candidate_is_unresolved(self):
        item = self.items[0]
        with self.assertRaises(ArithmeticError):
            problem.recover(item,6,np.broadcast_to(item.case.umax+.01,(6,4)))

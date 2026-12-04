"""Check indexing, terminal constraints and pivot reuse against independent, fixed-horizon QPs."""
import unittest
from dataclasses import replace
import numpy as np
from experiments.multistep_reach import common
from . import Sweep


class RecursiveLDLTest(unittest.TestCase):
    def model(self, bounded):
        lo = np.array([-np.inf, -.5]) if bounded else np.full(2,-np.inf)
        return common.Case(name="native audit", x0=np.array([.4,.12]),
            A=np.array([[1.,.2],[0.,.9]]), B=np.array([[.05],[.23]]),
            q=np.array([1.,0.]), r=np.array([.3]), qf=np.array([7.,2.]),
            umin=np.array([-.22]), umax=np.array([.32]), xmin=lo, xmax=-lo,
            dt=.2, first=3, cap=14, price=.05)

    def test_adjacent_horizons_and_two_box_layouts(self):
        for bounded in (False,True):
            case=self.model(bounded)
            oracle=common.HorizonQPs(case)
            with Sweep(case,eps_abs=1e-8,eps_rel=1e-8,rho=.3,max_iter=50000) as sweep:
                for h in range(case.first,case.cap+1):
                    result=sweep.solve(h)
                    self.assertEqual(result["status"],1)
                    self.assertEqual(result["recursive_updates"],int(h>case.first))
                    cost, controls, _, _=oracle.solve(case,h,case.A@case.x0)
                    constant=.5*((case.x0**2) @ case.q) + h*case.price
                    self.assertAlmostEqual(cost,result["solver_objective"]+constant,places=6)
                    np.testing.assert_allclose(controls,result["controls"],rtol=0.,atol=5e-7)

    def test_out_of_sequence_and_single_candidate(self):
        case=replace(self.model(False),cap=3)
        with Sweep(case) as sweep:
            with self.assertRaises(ValueError):
                sweep.solve(4)
            self.assertEqual(sweep.solve(3)["status"],1)
            with self.assertRaises(ValueError):
                sweep.solve(3)
        with self.assertRaises(ValueError):
            sweep.solve(4)

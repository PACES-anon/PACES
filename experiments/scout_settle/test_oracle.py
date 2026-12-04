from types import SimpleNamespace
import unittest

from .oracle import compare_curves


class ExhaustiveAuditTests(unittest.TestCase):
    def setUp(self):
        self.case = SimpleNamespace(first=3,cap=5)
        self.recorded = dict(T=3,J=1.,queue=[[0,0]]*3)
        self.full = self.recorded | dict(candidates={3:1.,4:1.,5:2.},qps=3)
        self.affine = self.recorded | dict(candidates={3:1.,4:1.},qps=2,screened=1,
                                           horizon_lowers={3:.9,4:.95,5:1.1},guard=.01)

    def test_guarded_exclusion_and_earliest_tie(self):
        same,rows = compare_curves(self.case,self.recorded,self.full,self.affine)
        self.assertTrue(same)
        self.assertFalse(rows[-1]["visited"])
        self.assertTrue(rows[-1]["exclusion_valid"])
        for wrong in (self.affine | {"T":4},self.affine | {"queue":[[1,0]]*3}):
            self.assertFalse(compare_curves(self.case,self.recorded,self.full,wrong)[0])

    def test_unsafe_bounds_and_mismatched_recovered_cost(self):
        for lower in (1.005,2.05):
            self.affine["horizon_lowers"][5] = lower
            self.assertFalse(compare_curves(self.case,self.recorded,self.full,self.affine)[0])
        self.affine["horizon_lowers"][5] = 1.5
        self.affine["candidates"][4] = 1.00001
        self.assertFalse(compare_curves(self.case,self.recorded,self.full,self.affine)[0])

    def test_missing_or_nonfinite_curves_rejected(self):
        for corrupted in ({3:.9,5:1.5},{3:.9,4:float("nan"),5:1.5}):
            with self.assertRaises(ValueError):
                compare_curves(self.case,self.recorded,self.full,self.affine|{"horizon_lowers":corrupted})

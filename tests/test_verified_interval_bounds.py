"""Exact rational oracles for the numerical certificate boundary.

Fractions interpret each input float as its exact represented real number.
No native formula, BLAS reduction, solver tolerance, or empirical epsilon is
used to decide containment. These tests include cancellation and subnormals.
"""
from dataclasses import replace
import ctypes as ct
from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.numerical_certification.interval_bounds import IntervalBounds


def f(value):
    return F(float(value))


def exact_primal(model, controls):
    h, n, m = len(controls), len(model.q), len(model.r)
    x = list(map(f,model.x0))
    result = f(model.price)*h
    for k in range(h):
        result += sum(f(model.q[i])*(x[i]-f(model.goal[i]))**2/2 for i in range(n))
        result += sum(f(model.r[j])*f(controls[k,j])**2/2 for j in range(m))
        x = [sum(f(model.A[k,i,j])*x[j] for j in range(n))
             +sum(f(model.B[k,i,j])*f(controls[k,j]) for j in range(m))
             +f(model.d[k,i]) for i in range(n)]
    return result+sum(f(model.qf[i])*(x[i]-f(model.goal[i]))**2/2 for i in range(n))


def exact_dual(model, witness):
    h, n, m = len(witness), len(model.q), len(model.r)
    y = [[f(v) for v in row] for row in witness]
    result = f(model.price)*h
    result += sum(f(model.q[i])*(f(model.x0[i])-f(model.goal[i]))**2/2 for i in range(n))
    result += sum(y[0][i]*sum(f(model.A[0,i,j])*f(model.x0[j]) for j in range(n)) for i in range(n))
    for k in range(h):
        result += sum(y[k][i]*f(model.d[k,i]) for i in range(n))
        for j in range(m):
            c = sum(f(model.B[k,i,j])*y[k][i] for i in range(n))
            u = min(f(model.umax[j]),max(f(model.umin[j]),-c/f(model.r[j])))
            result += f(model.r[j])*u*u/2+c*u
        if k:
            for j in range(n):
                c = sum(f(model.A[k,i,j])*y[k][i] for i in range(n))-y[k-1][j]
                result += c*f(model.goal[j])-c*c/(2*f(model.q[j]))
    for j in range(n):
        c = -y[-1][j]
        result += c*f(model.goal[j])-c*c/(2*f(model.qf[j]))
    return result


def model(seed=11, h=4):
    rng = np.random.default_rng(seed)
    n,m = 3,2
    return LocalQuadraticModel(
        rng.normal(0,.7,(h,n,n)),rng.normal(0,.5,(h,n,m)),rng.normal(0,.3,(h,n)),
        rng.normal(0,2,n),rng.normal(0,.4,n),np.array([.2,1.3,2.]),np.array([.13,.71]),
        np.array([3.,.3,1.]),np.array([-.3,-.1]),np.array([.2,.6]),.071)


class VerifiedIntervals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = IntervalBounds(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def assert_contains(self, enclosure, value):
        self.assertTrue(enclosure.usable,enclosure.reason)
        self.assertLessEqual(f(enclosure.lower),value)
        self.assertGreaterEqual(f(enclosure.upper),value)

    def test_independent_rational_dual_and_primal(self):
        for seed in range(7):
            problem = model(seed)
            rng = np.random.default_rng(seed+100)
            witness = rng.normal(0,5,(4,3))
            controls = rng.uniform(problem.umin,problem.umax,(4,2))
            for h in range(1,5):
                lo = self.engine.lower(problem,witness,h)
                hi = self.engine.upper(problem,controls[:h])
                dual, primal = exact_dual(problem,witness[:h]),exact_primal(problem,controls[:h])
                self.assert_contains(lo,dual)
                self.assert_contains(hi,primal)
                self.assertLessEqual(dual,primal)

    def test_active_face_boundary_and_cancellation(self):
        problem = LocalQuadraticModel(np.array([[[1.,1.],[1.,-1.]]]),
            np.array([[[1.,-1.],[-1.,1.]]]),np.array([[1e-12,-1e-12]]),
            np.array([1e8,-1e8]),np.array([1.,-1.]),np.array([.1,2.]),
            np.array([1.,1.]),np.array([.5,.3]),np.array([-.5,-.5]),np.array([.5,.5]),0.)
        for c in (.5,np.nextafter(.5,0.),np.nextafter(.5,1.),0.,-1e-200):
            witness = np.array([[c,0.]])
            self.assert_contains(self.engine.lower(problem,witness),exact_dual(problem,witness))
        controls = np.array([[problem.umin[0],problem.umax[1]]])
        self.assert_contains(self.engine.upper(problem,controls),exact_primal(problem,controls))

    def test_subnormal_and_underflow_are_enclosed(self):
        tiny = np.nextafter(0.,1.)
        problem = LocalQuadraticModel(np.array([[[tiny]]]),np.array([[[tiny]]]),
            np.array([[tiny]]),np.array([1.]),np.array([0.]),np.array([tiny]),
            np.array([1.]),np.array([1.]),np.array([-1.]),np.array([1.]),tiny)
        controls,witness = np.array([[tiny]]),np.array([[tiny]])
        self.assert_contains(self.engine.upper(problem,controls),exact_primal(problem,controls))
        self.assert_contains(self.engine.lower(problem,witness),exact_dual(problem,witness))

    def test_input_violation_is_rejected_not_clipped(self):
        problem = model()
        controls = np.tile(problem.umax,(4,1))
        controls[2,0] = np.nextafter(problem.umax[0],np.inf)
        answer = self.engine.upper(problem,controls)
        self.assertFalse(answer.usable)
        self.assertEqual(answer.reason,"input-infeasible controls")
        self.assertEqual(answer.lower,-np.inf)
        self.assertEqual(answer.upper,np.inf)

    def test_overflow_nonfinite_and_bad_shapes_fail_closed(self):
        problem = model()
        answer = self.engine.lower(problem,np.full((4,3),np.finfo(float).max))
        self.assertFalse(answer.usable)
        answer = self.engine.lower(problem,np.full((4,3),np.nan))
        self.assertFalse(answer.usable)
        with self.assertRaises(ValueError): self.engine.lower(problem,np.zeros((4,2)))
        with self.assertRaises(ValueError): self.engine.lower(problem,np.zeros((4,3)),0)
        with self.assertRaises(ValueError): self.engine.lower(problem,np.zeros((4,3)),True)

    def test_floor_encloses_zero_witness_with_nonzero_input_box(self):
        problem = replace(model(),umin=np.array([.03,-.7]),umax=np.array([.2,-.1]))
        for h in range(1,5):
            self.assert_contains(self.engine.floor(problem,h),exact_dual(problem,np.zeros((h,3))))

    def test_metadata_and_rounding_environment(self):
        self.assertTrue(self.engine.metadata["environment_supported"])
        flags = self.engine.metadata["compiler_flags"]
        self.assertIn("-fno-fast-math",flags)
        self.assertIn("-ffp-contract=off",flags)
        self.assertEqual(len(self.engine.metadata["source_sha256"]),64)

    def test_changed_rounding_mode_is_rejected_on_each_call(self):
        runtime = ct.CDLL(None)
        if not hasattr(runtime,"fesetround"):
            self.skipTest("Host does not export fenv controls")
        runtime.fegetround.argtypes = []
        runtime.fegetround.restype = ct.c_int
        runtime.fesetround.argtypes = [ct.c_int]
        runtime.fesetround.restype = ct.c_int
        problem = model()
        original = runtime.fegetround()
        changed = False
        try:
            # Probe accepted ABI constants; never assume a bit pattern is a
            # rounding direction. All changes are restored in finally.
            for candidate in (0x400,0x800,0xc00,0x400000,0x800000,0xc00000):
                if runtime.fesetround(candidate) == 0 and runtime.fegetround() != original:
                    changed = True
                    answer = self.engine.floor(problem,1)
                    self.assertFalse(answer.usable)
                    self.assertEqual(answer.reason,"unsupported floating-point environment")
                    break
        finally:
            runtime.fesetround(original)
        if not changed:
            self.skipTest("No supported alternate rounding constant found")
        self.assertTrue(self.engine.floor(problem,1).usable)

    def test_wide_exponent_rational_property(self):
        rng = np.random.default_rng(705)
        usable = 0
        for _ in range(100):
            numbers = np.ldexp(rng.uniform(.5,1.,9),rng.integers(-200,201,9))
            a,b,d,x,g,q,r,qf,y = numbers
            problem = LocalQuadraticModel(np.array([[[a]]]),np.array([[[b]]]),
                np.array([[-d]]),np.array([x]),np.array([-g]),np.array([q]),
                np.array([r]),np.array([qf]),np.array([-.3]),np.array([.7]),.1)
            witness,controls = np.array([[-y]]),np.array([[.125]])
            for answer,value in ((self.engine.lower(problem,witness),exact_dual(problem,witness)),
                                 (self.engine.upper(problem,controls),exact_primal(problem,controls))):
                if answer.usable:
                    usable += 1
                    self.assert_contains(answer,value)
                else:
                    self.assertEqual((answer.lower,answer.upper),(-np.inf,np.inf))
        self.assertGreater(usable,150)


if __name__ == "__main__":
    unittest.main()

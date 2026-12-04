"""Exact-enclosure and reference-identity tests for request-scoped reuse.

These extend the independent rational oracle, then compare every interval bit
with the frozen engine. The optimization may remove duplicate arithmetic and
argument preparation, but must not change a candidate's ranking score.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import ctypes as ct
import gc
import struct
import tempfile
import unittest
import weakref

import numpy as np

from experiments.certificate_reuse.interval_bounds import IntervalBounds
from experiments.numerical_certification.interval_bounds import IntervalBounds as Reference
from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from tests import test_verified_interval_bounds as oracle


def signature(value):
    return (struct.pack("!d", value.lower), struct.pack("!d", value.upper),
            value.usable, value.reason)


class ExactEnclosures(oracle.VerifiedIntervals):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = IntervalBounds(cls.temporary.name)


class BindingIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = IntervalBounds(cls.temporary.name)
        cls.reference = Reference(cls.temporary.name)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def assert_same(self, left, right):
        self.assertEqual(signature(left), signature(right))

    def test_sparse_signed_and_dense_models_preserve_every_endpoint(self):
        rng = np.random.default_rng(812)
        for case in range(24):
            h, n, m = 1+case % 7, 1+case % 5, 1+case % 3
            A = rng.normal(0, .5, (h,n,n))
            B = rng.normal(0, .2, (h,n,m))
            A[rng.random(A.shape)<.4] = -0.0
            B[rng.random(B.shape)<.4] = 0.0
            problem = LocalQuadraticModel(A, B, rng.normal(0,.1,(h,n)),
                rng.normal(0,2,n), rng.normal(0,.1,n), rng.uniform(.01,3,n),
                rng.uniform(.01,3,m), rng.uniform(.01,3,n),
                rng.uniform(-1,-.1,m), rng.uniform(.1,1,m), float(rng.random()))
            bound = self.engine.bind(problem)
            witness = rng.normal(0,3,(h,n))
            controls = rng.uniform(problem.umin, problem.umax, (h,m))
            controls[0] = problem.umin
            controls[-1] = problem.umax
            for length in range(1,h+1):
                self.assert_same(bound.lower(problem,witness,length),
                                 self.reference.lower(problem,witness,length))
                self.assert_same(bound.upper(problem,controls[:length]),
                                 self.reference.upper(problem,controls[:length]))
                self.assert_same(bound.floor(problem,length), self.reference.floor(problem,length))

    def test_wide_exponent_status_and_endpoint_identity(self):
        rng = np.random.default_rng(1722)
        for _ in range(120):
            values = np.ldexp(rng.choice([-1.,1.],9)*rng.uniform(.5,1.,9),
                              rng.integers(-500,501,9))
            a,b,d,x,g,q,r,qf,y = values
            problem = LocalQuadraticModel(np.array([[[a]]]),np.array([[[b]]]),
                np.array([[d]]),np.array([x]),np.array([g]),np.array([abs(q)]),
                np.array([abs(r)]),np.array([abs(qf)]),np.array([-.3]),np.array([.7]),.1)
            bound = self.engine.bind(problem)
            witness, controls = np.array([[y]]),np.array([[.125]])
            self.assert_same(bound.lower(problem,witness),self.reference.lower(problem,witness))
            self.assert_same(bound.upper(problem,controls),self.reference.upper(problem,controls))
            self.assert_same(bound.floor(problem,1),self.reference.floor(problem,1))

    def test_subnormals_and_signed_zero_identity(self):
        tiny = np.nextafter(0.,1.)
        for scale in (0.0, -0.0, tiny, -tiny, np.finfo(float).tiny):
            problem = LocalQuadraticModel(np.array([[[scale]]]),np.array([[[scale]]]),
                np.array([[scale]]),np.array([scale]),np.array([-scale]),np.array([tiny]),
                np.array([1.]),np.array([1.]),np.array([-1.]),np.array([1.]),tiny)
            bound = self.engine.bind(problem)
            for value in (0.0, -0.0, tiny, -tiny):
                queue = np.array([[value]])
                self.assert_same(bound.lower(problem,queue),self.reference.lower(problem,queue))
                self.assert_same(bound.upper(problem,queue),self.reference.upper(problem,queue))
            self.assert_same(bound.floor(problem,1),self.reference.floor(problem,1))

    def test_rebinding_and_changed_descriptor_never_reuse_old_model(self):
        problem = oracle.model()
        bound = self.engine.bind(problem)
        witness = np.zeros((4,3))
        controls = np.zeros((4,2))
        alternatives = [replace(problem, price=.3), replace(problem,x0=problem.x0+.2),
                        replace(problem,goal=problem.goal-.5),replace(problem,A=problem.A+.1),
                        replace(problem,B=problem.B+.2),replace(problem,d=problem.d-.1),
                        replace(problem,q=problem.q*2),replace(problem,r=problem.r*2),
                        replace(problem,qf=problem.qf*2),replace(problem,umin=problem.umin-.1),
                        replace(problem,umax=problem.umax+.1),replace(problem)]
        for other in alternatives:
            with self.assertRaisesRegex(ValueError,"different frozen model"):
                bound.lower(other,witness)
            with self.assertRaisesRegex(ValueError,"different frozen model"):
                bound.upper(other,controls)
            with self.assertRaisesRegex(ValueError,"different frozen model"):
                bound.floor(other,1)
            new = self.engine.bind(other)
            self.assert_same(new.lower(other,witness),self.reference.lower(other,witness))
            self.assert_same(new.upper(other,controls),self.reference.upper(other,controls))
        self.assert_same(bound.lower(problem,witness),self.reference.lower(problem,witness))

    def test_binding_owns_model_and_arrays_without_owner_cycles(self):
        problem = oracle.model()
        model_ref, array_ref = weakref.ref(problem), weakref.ref(problem.A)
        bound = self.engine.bind(problem)
        del problem
        gc.collect()
        self.assertIsNotNone(model_ref())
        self.assertIsNotNone(array_ref())
        self.assert_same(bound.floor(model_ref(),2),self.reference.floor(model_ref(),2))
        del bound
        # These owners need no generation-2 collection to become reclaimable.
        self.assertIsNone(model_ref())
        self.assertIsNone(array_ref())

    def test_fortran_models_and_strided_values(self):
        original = oracle.model(h=6)
        problem = replace(original,A=np.asfortranarray(original.A),
                          B=np.asfortranarray(original.B),d=np.asfortranarray(original.d))
        self.assertFalse(problem.A.flags.c_contiguous)
        bound = self.engine.bind(problem)
        rng = np.random.default_rng(31)
        witness = rng.normal(size=(12,3))[::2,::-1]
        controls = rng.uniform(problem.umin,problem.umax,(12,2))[::2]
        self.assertFalse(witness.flags.c_contiguous)
        for h in range(1,7):
            self.assert_same(bound.lower(problem,witness,h),self.reference.lower(problem,witness,h))
            self.assert_same(bound.upper(problem,controls[:h]),self.reference.upper(problem,controls[:h]))
        # One binding retains the original descriptor; a caller changing the
        # original constructor buffers cannot change either engine's problem.
        self.assertTrue(all(not getattr(problem,k).flags.writeable for k in
                            ("A","B","d","x0","goal","q","r","qf","umin","umax")))

    def test_independent_concurrent_calls_share_no_writable_output(self):
        problem = oracle.model()
        bound = self.engine.bind(problem)
        rng = np.random.default_rng(77)
        items = [(rng.normal(size=(4,3)),rng.uniform(problem.umin,problem.umax,(4,2)))
                 for _ in range(24)]
        expected = [(signature(self.reference.lower(problem,y)),
                     signature(self.reference.upper(problem,u))) for y,u in items]
        def evaluate(item):
            y,u = item
            return signature(bound.lower(problem,y)),signature(bound.upper(problem,u))
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = list(pool.map(evaluate,items))
        self.assertEqual(expected,actual)

    def test_invalid_witness_controls_and_horizons_keep_fail_closed_contract(self):
        problem = oracle.model()
        bound = self.engine.bind(problem)
        for witness in (np.full((4,3),np.nan),np.full((4,3),np.inf),
                        np.full((4,3),np.finfo(float).max)):
            self.assert_same(bound.lower(problem,witness),self.reference.lower(problem,witness))
        controls = np.tile(problem.umax,(4,1))
        controls[0,0] = np.nextafter(problem.umax[0],np.inf)
        self.assert_same(bound.upper(problem,controls),self.reference.upper(problem,controls))
        for h in (0,5,True,np.bool_(False),1.2):
            with self.assertRaises(ValueError): bound.floor(problem,h)
        with self.assertRaises(ValueError): bound.lower(problem,np.zeros((4,2)))
        with self.assertRaises(TypeError): self.engine.bind(object())
        witness = np.zeros((4,3))
        witness[2:] = np.nan
        self.assert_same(bound.lower(problem,witness,2),self.reference.lower(problem,witness,2))

    def test_rounding_environment_rechecked_after_binding(self):
        runtime = ct.CDLL(None)
        if not hasattr(runtime,"fesetround"):
            self.skipTest("Host does not export fenv controls")
        runtime.fegetround.argtypes = []
        runtime.fegetround.restype = ct.c_int
        runtime.fesetround.argtypes = [ct.c_int]
        runtime.fesetround.restype = ct.c_int
        problem = oracle.model()
        bound = self.engine.bind(problem)
        original,changed = runtime.fegetround(),False
        try:
            for candidate in (0x400,0x800,0xc00,0x400000,0x800000,0xc00000):
                if runtime.fesetround(candidate) == 0 and runtime.fegetround() != original:
                    changed = True
                    for actual in (bound.floor(problem,1),bound.lower(problem,np.zeros((4,3))),
                                   bound.upper(problem,np.zeros((4,2)))):
                        self.assertFalse(actual.usable)
                        self.assertEqual(actual.reason,"unsupported floating-point environment")
                    break
        finally:
            runtime.fesetround(original)
        if not changed:
            self.skipTest("No supported alternate rounding constant found")
        self.assert_same(bound.floor(problem,1),self.reference.floor(problem,1))


if __name__ == "__main__":
    unittest.main()

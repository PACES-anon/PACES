"""Bitwise witnesses and unchanged prepared-bound failure/ownership contract."""
import gc
import tempfile
import unittest
from unittest.mock import Mock
import weakref

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.runtime_tail.native_forward import ForwardBounds as ReferenceForward
from experiments.execution_tail.native_bounds import NativeBounds as PreparedBounds
from experiments.first_tick.native_forward import ForwardBounds, source_text, OLD_COLUMNS, NEW_COLUMNS, SOURCE
from experiments.first_tick.native_bounds import NativeBounds


def model(seed, n=12, m=4, cap=12):
    rng = np.random.default_rng(seed)
    return LocalQuadraticModel(np.tile(.9*np.eye(n), (cap, 1, 1))+rng.normal(0, .015, (cap,n,n)),
        rng.normal(0, .1, (cap,n,m)), rng.normal(0, .03, (cap,n)), rng.normal(0, 2., n),
        np.zeros(n), rng.uniform(.5,2.,n), rng.uniform(.2,1.,m), rng.uniform(2.,5.,n),
        np.full(m,-.35), np.full(m,.35), 1.)


def semantics(value):
    if isinstance(value, dict):
        return {k:semantics(v) for k,v in value.items() if not k.endswith("_ns")}
    if isinstance(value, (list, tuple)):
        return [semantics(v) for v in value]
    return value


class Bounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.forward = ReferenceForward(cls.directory.name)
        cls.batched = ForwardBounds(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def pair(self, **kwargs):
        return (PreparedBounds(self.directory.name, bound_engine="prepared", **kwargs),
                NativeBounds(self.directory.name, **kwargs))

    def assertSame(self, left, right, path=""):
        if isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys(), path)
            for name in left:
                self.assertSame(left[name], right[name], path+"/"+name)
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right), path)
            for i,(a,b) in enumerate(zip(left,right)):
                self.assertSame(a,b,path+"/"+str(i))
        elif isinstance(left, np.ndarray):
            self.assertEqual(left.shape, right.shape, path)
            self.assertEqual(left.dtype, right.dtype, path)
            self.assertEqual(left.tobytes(), right.tobytes(), path)
        else:
            self.assertEqual(left, right, path)

    def test_generated_source_changes_only_independent_column_scheduling(self):
        actual = source_text()
        original = SOURCE.read_text()
        self.assertEqual(original.count(OLD_COLUMNS), 1)
        self.assertEqual(actual.count(NEW_COLUMNS), 1)
        # Everything after the message-forward function is unchanged: dual
        # repricing, per-horizon adjoints, finite guards and statuses.
        anchor = "static void dual_pair("
        self.assertEqual(actual[actual.index(anchor):], original[original.index(anchor):])
        self.assertIn("-ffp-contract=off", self.batched.metadata["flags"])
        self.assertNotIn("-ffast-math", self.batched.metadata["flags"])

    def test_complete_forward_witnesses_are_bitwise_equal_for_multiple_dimensions(self):
        for n,m in ((12,4),(3,2),(1,1),(7,3)):
            for seed in range(8):
                task = model(seed,n,m)
                a = self.forward.evaluate(task,[12,1,7,7])
                b = self.batched.evaluate(task,[12,1,7,7])
                self.assertSame(semantics(a),semantics(b),str((n,m,seed)))

    def test_compact_path_matches_raw_outputs_without_exposing_scratch(self):
        for seed in range(8):
            task = model(seed)
            a = self.forward.evaluate(task,[3,8,12])
            b = self.batched.evaluate_raw(task,[3,8,12])
            for name in b:
                self.assertSame(a[name],b[name],name)
            saved = [u.copy() for u in b["free_controls"]]
            self.batched.evaluate_raw(model(seed+100),[12,12,12])
            for x,y in zip(saved,b["free_controls"]):
                self.assertSame(x,y)
                self.assertFalse(np.shares_memory(y,self.batched._multiplier_scratch))

    def test_public_forward_results_keep_independent_storage(self):
        first = self.batched.evaluate(model(9),[3,12])
        snapshots = {k:v.copy() for k,v in first.items() if isinstance(v,np.ndarray)}
        second = self.batched.evaluate(model(10),[3,12])
        for name,saved in snapshots.items():
            self.assertSame(saved,first[name],name)
            self.assertFalse(np.shares_memory(first[name],second[name]),name)

    def test_bounds_guards_faces_cache_and_all_counters_remain_equal(self):
        for use_forward in (False,True):
            for stop in (False,True):
                a,b = self.pair(use_forward=use_forward,stop_on_exclusion=stop)
                for n,m in ((12,4),(3,2)):
                    for seed in range(8):
                        task = model(seed,n,m)
                        for passes in (0,1,2):
                            kwargs = dict(seed_controls=np.full((6,m),.35),face_passes=passes,incumbent=40.)
                            x,y = a.evaluate(task,[3,7,12],**kwargs),b.evaluate(task,[3,7,12],**kwargs)
                            self.assertSame(semantics(x),semantics(y),str((use_forward,stop,n,m,seed,passes)))

    def test_model_pointer_reuse_is_identity_scoped_and_owns_lifetime(self):
        instance = NativeBounds(self.directory.name)
        task = model(11)
        tracked = weakref.ref(task)
        first = instance.evaluate(task,[3,8,12],face_passes=0)
        pointer_tuple = instance._model_pointers
        result_bytes = first["values"].tobytes()
        instance.evaluate(task,[3,8,12],face_passes=2)
        self.assertIs(instance._model_pointers,pointer_tuple)
        del task
        gc.collect()
        self.assertIsNotNone(tracked())
        instance.evaluate(model(12),[3,8,12],face_passes=0)
        gc.collect()
        self.assertIsNone(tracked())
        self.assertEqual(result_bytes,first["values"].tobytes())
        self.assertIsNot(instance._model_pointers,pointer_tuple)

    def test_forward_exception_preserves_original_riccati_fallback(self):
        old,new = self.pair(stop_on_exclusion=True)
        for instance in (old,new):
            instance.forward.evaluate = Mock(side_effect=ArithmeticError("injected forward failure"))
        task = model(3)
        a,b = old.evaluate(task,[3,8,12],face_passes=0),new.evaluate(task,[3,8,12],face_passes=0)
        self.assertSame(semantics(a),semantics(b))
        self.assertEqual(b["riccati_solves"],3)

    def test_partial_forward_failure_preserves_per_horizon_fallback(self):
        old,new = self.pair(stop_on_exclusion=True)
        def partial(instance):
            evaluate = instance.forward.evaluate
            def wrapper(task,targets):
                result = evaluate(task,targets)
                result["status"][1] = 2
                return result
            instance.forward.evaluate = wrapper
        partial(old); partial(new)
        task = model(19)
        a,b = old.evaluate(task,[3,8,12],face_passes=0),new.evaluate(task,[3,8,12],face_passes=0)
        self.assertSame(semantics(a),semantics(b))
        self.assertEqual(b["riccati_solves_by_horizon"].tolist(),[0,1,0])

    def test_native_interface_failure_preserves_original_fallback(self):
        old,new = self.pair(stop_on_exclusion=True)
        old.forward.function = Mock(return_value=7)
        new.forward.engine.function = Mock(return_value=7)
        task = model(3)
        a,b = old.evaluate(task,[3,8,12],face_passes=0),new.evaluate(task,[3,8,12],face_passes=0)
        self.assertSame(semantics(a),semantics(b))
        self.assertEqual(b["forward_error"],"ArithmeticError: Forward-bound interface failed: 7")

    def test_numerical_forward_failure_matches_without_false_bound(self):
        cap,n,m = 12,3,2
        task = LocalQuadraticModel(np.tile(np.eye(n)*1e150,(cap,1,1)),np.ones((cap,n,m)),
            np.zeros((cap,n)),np.zeros(n),np.zeros(n),np.ones(n),np.full(m,1e-300),
            np.ones(n),np.full(m,-1.),np.ones(m),1.)
        a,b = self.forward.evaluate(task,[3,8,12]),self.batched.evaluate(task,[3,8,12])
        self.assertSame(semantics(a),semantics(b))
        self.assertTrue(np.all(b["status"]!=0))
        self.assertTrue(np.all(np.isneginf(b["values"])))

    def test_invalid_inputs_and_unknown_mode_remain_rejected(self):
        instance = NativeBounds(self.directory.name)
        task = model(4)
        instance.evaluate(task,[3,8,12],face_passes=0)
        for kwargs in ({"seed_controls":np.full((3,4),np.nan)},{"face_passes":-1},{"incumbent":np.inf}):
            with self.assertRaises(ValueError):
                instance.evaluate(task,[3,8,12],**kwargs)
        for hs in ([],[0],[13],[2.5]):
            with self.assertRaises(ValueError):
                instance.evaluate(task,hs,face_passes=0)
        with self.assertRaises(TypeError):
            instance.evaluate(None,[3])
        with self.assertRaises(ValueError):
            NativeBounds("/tmp/unused",bound_engine="unregistered")


if __name__ == "__main__":
    unittest.main()

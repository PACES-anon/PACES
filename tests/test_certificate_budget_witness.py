"""Owned native proposals, unchanged native work, and exact dual containment."""
from dataclasses import replace
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from experiments.certificate_budget.witness import (
    install_native_witnesses, free_witness, release_native_witnesses)
from experiments.certificate_reuse.interval_bounds import IntervalBounds
from experiments.first_tick.native_forward import ForwardBounds
from experiments.shared_face.engineering.bounder import NativeBounds
from tests.test_first_tick_bounds import model
from tests.test_verified_interval_bounds import exact_dual, exact_primal, f


class NativeWitnessReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.reference = ForwardBounds(cls.directory.name)
        cls.verifier = IntervalBounds(cls.directory.name)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def bounder(self, **kwargs):
        result = NativeBounds(self.directory.name, **kwargs)
        self.assertTrue(install_native_witnesses(result))
        return result

    def test_retains_exact_native_output_with_one_original_evaluation(self):
        instance = self.bounder()
        native = instance.forward.engine
        original = native.function
        native.function = Mock(wraps=original)
        for dims in ((3,2,9),(12,4,12),(1,1,3)):
            n,m,cap = dims
            problem = model(19,n,m,cap)
            targets = sorted(set((1,cap//2,cap)))
            expected = self.reference.evaluate(problem,targets)
            before = native.function.call_count
            instance.evaluate(problem,targets,face_passes=0)
            self.assertEqual(native.function.call_count,before+1)
            for i,h in enumerate(targets):
                actual = free_witness(instance,problem,h)
                self.assertIsNotNone(actual)
                self.assertEqual(actual.tobytes(),expected["multipliers"][i].tobytes())
                self.assertFalse(actual.flags.writeable)
                self.assertFalse(np.shares_memory(actual,native._multiplier_scratch))
            instance.evaluate(problem,targets,face_passes=0)
            self.assertEqual(native.function.call_count,before+1)
            self.assertIsNotNone(free_witness(instance,problem,targets[-1]))

    def test_native_witness_strict_interval_contains_independent_rational_dual(self):
        instance = self.bounder()
        for seed in range(6):
            problem = model(seed,3,2,7)
            instance.evaluate(problem,[1,3,7],face_passes=0)
            for h in (1,3,7):
                witness = free_witness(instance,problem,h)
                enclosure = self.verifier.lower(problem,witness,horizon=h)
                expected = exact_dual(problem,witness)
                self.assertTrue(enclosure.usable,enclosure.reason)
                self.assertLessEqual(f(enclosure.lower),expected)
                self.assertGreaterEqual(f(enclosure.upper),expected)
                self.assertLessEqual(expected,exact_primal(problem,np.zeros((h,2))))

    def test_fresh_outputs_survive_scratch_overwrite_and_model_switch(self):
        instance = self.bounder()
        problem = model(13,3,2,8)
        instance.evaluate(problem,[2,8],face_passes=0)
        first = free_witness(instance,problem,8)
        saved = first.copy()
        instance.forward.engine._multiplier_scratch.fill(np.nan)
        self.assertEqual(saved.tobytes(),first.tobytes())
        other = replace(problem,x0=problem.x0+.1)
        self.assertIsNone(free_witness(instance,other,8))
        instance.evaluate(other,[2,8],face_passes=0)
        self.assertIsNone(free_witness(instance,problem,8))
        self.assertIsNotNone(free_witness(instance,other,8))
        self.assertEqual(saved.tobytes(),first.tobytes())

    def test_partial_failure_uses_no_native_witness_for_failed_target(self):
        instance = self.bounder()
        evaluate = instance.forward.forward.evaluate
        def partial(problem,targets):
            value = evaluate(problem,targets)
            value["status"][1] = 2
            return value
        instance.forward.forward.evaluate = partial
        problem = model(7,3,2,9)
        result = instance.evaluate(problem,[2,5,9],face_passes=0)
        self.assertIsNotNone(free_witness(instance,problem,2))
        self.assertIsNone(free_witness(instance,problem,5))
        self.assertIsNotNone(free_witness(instance,problem,9))
        self.assertIn(5,instance._free_cache)  # Original Riccati fallback survives.
        self.assertEqual(result["riccati_solves_by_horizon"].tolist(),[0,1,0])

    def test_failed_native_retry_never_exposes_stale_multiplier(self):
        instance = self.bounder()
        problem = model(1,3,2,8)
        instance.evaluate(problem,[8],face_passes=0)
        self.assertIsNotNone(free_witness(instance,problem,8))
        instance._free_cache.clear()
        instance.forward.engine.function = Mock(return_value=7)
        result = instance.evaluate(problem,[8],face_passes=0)
        self.assertIn("interface failed",result["forward_error"])
        self.assertIsNone(free_witness(instance,problem,8))
        self.assertIn(8,instance._free_cache)

    def test_nonfinite_or_bad_layout_retention_fails_to_legacy_path(self):
        instance = self.bounder()
        evaluate = instance.forward.forward.evaluate
        def invalid(problem,targets):
            value = evaluate(problem,targets)
            instance.forward.engine._multiplier_scratch.fill(np.nan)
            return value
        instance.forward.forward.evaluate = invalid
        problem = model(4,3,2,8)
        instance.evaluate(problem,[8],face_passes=0)
        self.assertIsNone(free_witness(instance,problem,8))
        self.assertIn(8,instance._free_cache)

    def test_release_drops_request_cache_and_installation_is_idempotent(self):
        instance = self.bounder()
        original = instance.forward
        self.assertTrue(install_native_witnesses(instance))
        self.assertIs(instance.forward,original)
        problem = model(12,3,2,7)
        instance.evaluate(problem,[3,7],face_passes=0)
        free_witness(instance,problem,3)
        report = release_native_witnesses(instance)
        self.assertEqual(report["captured"],2)
        self.assertEqual(report["hits"],1)
        self.assertEqual(report["additional_native_solves"],0)
        self.assertIsNone(instance.forward.model)
        self.assertEqual(instance.forward.multipliers,{})
        self.assertIsNone(free_witness(instance,problem,3))

    def test_unsupported_bounder_and_invalid_horizon(self):
        self.assertFalse(install_native_witnesses(None))
        self.assertFalse(install_native_witnesses(object()))
        instance = NativeBounds(self.directory.name,use_forward=False)
        self.assertFalse(install_native_witnesses(instance))
        self.assertIsNone(free_witness(instance,model(8),3))
        self.assertFalse(release_native_witnesses(instance)["installed"])
        for value in (True,np.bool_(False),1.5):
            with self.assertRaises(ValueError):
                free_witness(instance,model(8),value)


if __name__ == "__main__":
    unittest.main()

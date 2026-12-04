"""Neighbor optimization: exact endpoints and independent rational enclosures.

The original evaluator remains the reference. Tests exercise every exponent
boundary, signed zero, subnormal transitions, randomized bit patterns, rejected
floating environments and every pre-existing model-binding contract.
"""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.strict_latency import interval_bounds as candidate
from experiments.certificate_reuse.interval_bounds import IntervalBounds as Reference
from tests import test_verified_interval_bounds as oracle
from tests import test_certificate_reuse_bounds as binding


class RationalEnclosures(oracle.VerifiedIntervals):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = candidate.IntervalBounds(cls.temporary.name)


class BindingIdentity(binding.BindingIdentity):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = candidate.IntervalBounds(cls.temporary.name)
        cls.reference = Reference(cls.temporary.name)


class NeighborOnlyBindingIdentity(BindingIdentity):
    """Retain the neighbor-only implementation as a separately tested ablation."""
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = candidate.IntervalBounds(cls.temporary.name, variant="neighbors")
        cls.reference = Reference(cls.temporary.name)


class AdjacentEncoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.engine = candidate.IntervalBounds(cls.temporary.name)
        cls.adjacent = cls.engine.library.paces_interval_neighbors
        cls.adjacent.argtypes = [ct.c_int, candidate.DP, candidate.DP]
        cls.adjacent.restype = ct.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def check_neighbors(self, values):
        values = np.ascontiguousarray(values, dtype=np.float64)
        result = np.empty((len(values), 2), dtype=np.float64)
        self.assertEqual(self.adjacent(len(values), candidate._pointer(values),
                                      candidate._pointer(result)), 0)
        with np.errstate(all="ignore"):
            expected = np.column_stack((np.nextafter(values, -np.inf),
                                        np.nextafter(values, np.inf)))
        finite = ~np.isnan(values)
        np.testing.assert_array_equal(result[finite].view(np.uint64),
                                      expected[finite].view(np.uint64))
        self.assertTrue(np.isnan(result[~finite]).all())

    def test_all_exponent_boundaries_and_signed_zeros(self):
        # Both sides of every representable exponent transition, including
        # subnormal/normal and max-finite/infinity boundaries.
        bits = []
        for exponent in range(2048):
            base = exponent << 52
            for value in (base-1, base, base+1):
                if 0 <= value <= 0x7ff0000000000000:
                    bits.extend((value, value | 0x8000000000000000))
        bits.extend((0, 0x8000000000000000, 0x7ff8000000000000,
                     0xfff8000000000000))
        self.check_neighbors(np.asarray(bits, dtype=np.uint64).view(np.float64))

    def test_random_binary64_bit_patterns(self):
        rng = np.random.default_rng(390512)
        bits = rng.integers(0, 2**64, size=60000, dtype=np.uint64)
        self.check_neighbors(bits.view(np.float64))

    def test_minmax_preserves_libc_values_ties_and_nonfinite_operands(self):
        rng = np.random.default_rng(992715)
        # Random representation pairs include both infinities/NaNs and wide
        # exponents. The Cartesian edge set includes every signed-zero tie.
        bits = rng.integers(0, 2**64, size=(60000, 2), dtype=np.uint64)
        edges = np.array([0., -0., np.nextafter(0., 1.), -np.nextafter(0., 1.),
                          np.finfo(float).tiny, -np.finfo(float).tiny,
                          np.finfo(float).max, -np.finfo(float).max,
                          1., -1., np.inf, -np.inf, np.nan, -np.nan])
        pairs = np.concatenate((bits.view(np.float64),
                                np.array([(a,b) for a in edges for b in edges])))
        left, right = (np.ascontiguousarray(pairs[:, i]) for i in (0, 1))
        for variant in candidate.VARIANTS:
            engine = candidate.IntervalBounds(self.temporary.name, variant=variant)
            function = engine.library.paces_interval_minmax
            function.argtypes = [ct.c_int]+[candidate.DP]*4
            function.restype = ct.c_int
            actual, expected = np.empty_like(pairs), np.empty_like(pairs)
            self.assertEqual(function(len(left), candidate._pointer(left),
                candidate._pointer(right), candidate._pointer(actual),
                candidate._pointer(expected)), 0)
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            # NaN payloads are outside interval outputs; non-NaN encodings,
            # especially signed zero, must agree exactly with this libc.
            mask = ~np.isnan(expected)
            np.testing.assert_array_equal(actual[mask].view(np.uint64),
                                          expected[mask].view(np.uint64))

    def test_variant_names_and_build_flags_are_explicit(self):
        with self.assertRaises(ValueError):
            candidate.IntervalBounds(self.temporary.name, variant="unknown")
        hashes = []
        for variant in candidate.VARIANTS:
            engine = candidate.IntervalBounds(self.temporary.name, variant=variant)
            self.assertEqual(engine.metadata["variant"], variant)
            self.assertIn("-DPACES_FINITE_MINMAX="+str(int(variant == "neighbors_minmax")),
                          engine.metadata["compiler_flags"])
            hashes.append(engine.metadata["library_sha256"])
        self.assertNotEqual(*hashes)

    def test_unsupported_layout_fails_before_arithmetic(self):
        # Deliberately misdeclare one expected format encoding in a test-only
        # build; no changed executable is used by another test or campaign.
        source = candidate.SOURCE.read_text()
        old = "UINT64_C(0x3ff0000000000000), UINT64_C(0xbff0000000000000)"
        self.assertEqual(source.count(old), 1)
        with tempfile.TemporaryDirectory() as directory:
            altered = Path(directory)/"wrong_layout.c"
            altered.write_text(source.replace(old,
                "UINT64_C(0x3ff0000000000001), UINT64_C(0xbff0000000000000)"))
            with patch.object(candidate, "SOURCE", altered):
                engine = candidate.IntervalBounds(directory)
            self.assertFalse(engine.metadata["environment_supported"])
            model = oracle.model()
            for result in (engine.floor(model, 1),
                           engine.lower(model, np.zeros((4, 3))),
                           engine.upper(model, np.zeros((4, 2)))):
                self.assertFalse(result.usable)
                self.assertEqual(result.reason, "unsupported floating-point environment")

    def test_flush_to_zero_environment_is_rejected(self):
        code = r"""
        #include <stdint.h>
        #if defined(__SSE__)
        #include <xmmintrin.h>
        uint64_t enable_flush(void) {
            uint64_t old = _mm_getcsr();
            _mm_setcsr((unsigned)old | 0x8040u);
            return old;
        }
        void restore_flush(uint64_t old) { _mm_setcsr((unsigned)old); }
        int supported(void) { return 1; }
        #elif defined(__aarch64__) || defined(__arm64__)
        uint64_t enable_flush(void) {
            uint64_t old, changed;
            __asm__ volatile("mrs %0, fpcr" : "=r"(old));
            changed = old | (UINT64_C(1) << 24);
            __asm__ volatile("msr fpcr, %0" :: "r"(changed));
            return old;
        }
        void restore_flush(uint64_t old) {
            __asm__ volatile("msr fpcr, %0" :: "r"(old));
        }
        int supported(void) { return 1; }
        #else
        uint64_t enable_flush(void) { return 0; }
        void restore_flush(uint64_t old) { (void)old; }
        int supported(void) { return 0; }
        #endif
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path/"flush.c").write_text(code)
            shared = path/("flush.dylib" if sys.platform == "darwin" else "flush.so")
            subprocess.run([shutil.which("cc"), "-O2", "-fPIC",
                            "-dynamiclib" if sys.platform == "darwin" else "-shared",
                            str(path/"flush.c"), "-o", str(shared)],
                           check=True, capture_output=True, text=True)
            helper = ct.CDLL(str(shared))
            helper.enable_flush.argtypes = []
            helper.enable_flush.restype = ct.c_uint64
            helper.restore_flush.argtypes = [ct.c_uint64]
            helper.restore_flush.restype = None
            if not helper.supported():
                self.skipTest("No test-only flush control for this architecture")
            model = oracle.model()
            bound = self.engine.bind(model)
            witness, controls = np.zeros((4, 3)), np.zeros((4, 2))
            old = helper.enable_flush()
            try:
                for result in (bound.floor(model, 1), bound.lower(model, witness),
                               bound.upper(model, controls)):
                    self.assertFalse(result.usable)
                    self.assertEqual(result.reason, "unsupported floating-point environment")
            finally:
                helper.restore_flush(old)
            self.assertTrue(bound.floor(model, 1).usable)


if __name__ == "__main__":
    unittest.main()

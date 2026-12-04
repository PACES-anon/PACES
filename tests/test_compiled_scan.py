"""Cover native stream decisions, reference replays, and on-demand model access."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from reproduction import prefix_compiled
from reproduction.prefix_lqr import Stage
from reproduction.prefix_qr_v3 import search as reference


class CompiledScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = TemporaryDirectory()
        cls.addClassCleanup(cache.cleanup)
        cls.addClassCleanup(setattr, prefix_compiled, "_kernel", prefix_compiled._kernel)
        backward = prefix_compiled.native_backward
        cls.addClassCleanup(setattr, backward, "_kernel", backward._kernel)
        if not prefix_compiled.prepare_native(Path(cache.name)):
            raise unittest.SkipTest("a C compiler and the optional LAPACK/CPython runtime are required")

    def setUp(self):
        n, m = 5, 2
        rng = np.random.default_rng(497)
        self.x = rng.normal(size=n)
        h = np.diag(rng.uniform(.4, 2., n))
        r = np.diag(rng.uniform(.8, 1.7, m))
        c = 3*h
        self.stages = [
            Stage(.9*np.eye(n) + rng.normal(0., .2, (n,n)), rng.normal(0., .5, (n,m)),
                  rng.normal(size=n), h, rng.normal(size=n), c, rng.normal(size=n), r)
            for _ in range(15)
        ]

    def test_cost_at_every_endpoint_and_native_stop(self):
        for t in range(1, len(self.stages) + 1):
            actual = prefix_compiled._search(self.x, iter(self.stages[:t]), t, .05, "off")
            expected = reference(self.x, self.stages[:t], t, .05, "off")
            np.testing.assert_allclose([actual.cost, actual.prefix_cost],
                                       [expected.cost, expected.prefix_cost], rtol=2e-12, atol=1e-12)
        expected = reference(self.x, self.stages, 2, 10., "prefix")
        self.assertLess(expected.scanned, len(self.stages))
        def limited():
            yield from self.stages[:expected.scanned]
            self.fail("requested a stage after certification")
        counts = prefix_compiled.backend_counts()
        actual = prefix_compiled._search(self.x, limited(), 2, 10., "prefix")
        self.assertEqual((actual.horizon, actual.scanned), (expected.horizon, expected.scanned))
        self.assertEqual(prefix_compiled.backend_counts()["native"], counts["native"] + 1)

    def test_tie_and_dense_factor_use_reference_arithmetic(self):
        n, m = 4, 2
        zero, eye = np.zeros(n), np.eye(n)
        for h in (eye, np.triu(np.ones((n,n)))):
            stage = Stage(eye, np.ones((n,m)), zero, h, zero, 2*eye, zero, np.eye(m))
            visited = []
            def stream():
                for k in range(6):
                    visited.append(k)
                    yield stage
            counts = prefix_compiled.backend_counts()
            result = prefix_compiled._search(zero, stream(), 1, 0., "off")
            self.assertEqual((result.horizon, result.scanned, result.cost), (1,6,0.))
            self.assertEqual(visited, list(range(6)))
            self.assertEqual(prefix_compiled.backend_counts()["scipy"], counts["scipy"] + 1)

    def test_invalid_minimum_is_rejected_before_accessing_model(self):
        def never():
            self.fail("read from an invalid optimization")
            yield
        with self.assertRaisesRegex(ValueError, "positive integer"):
            prefix_compiled._search(self.x, never(), 1.5, .1, "prefix")
        for price in (-.1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                prefix_compiled._search(self.x, never(), 1, price, "prefix")

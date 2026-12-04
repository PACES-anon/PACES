"""Compare line searches against the pinned HOP implementation when available."""
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from reproduction.forward_prefix import forward_prefix

hop = Path(os.environ.get("HOP", "upstream_hop")).resolve()


@unittest.skipUnless((hop / "ddp.py").exists(), "set HOP to the tutorial checkout")
class ForwardPrefixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(hop))
        cls.addClassCleanup(sys.path.remove, str(hop))
        from ddp import forward_pass
        cls.reference = staticmethod(forward_pass)

    def compare(self, dynamics, direction):
        runs = []
        for method in (self.reference, forward_prefix):
            times = []
            def counted(x, u):
                times.append(None)
                return dynamics(x, u)
            nominal = np.ones((7, 1))
            controls = np.zeros((6, 1))
            outcome = method(counted, nominal, controls, np.zeros(1), np.zeros(1),
                             np.zeros((1, 1)), np.eye(1) * 0.01, np.eye(1), 0, 1,
                             [np.array([direction])], [np.zeros((1, 1))])
            runs.append((outcome, len(times)))
        for left, right in zip(runs[0][0], runs[1][0]):
            np.testing.assert_array_equal(left, right)
        return runs

    def test_rejected_prefix_does_not_extend_to_domain_end(self):
        (old, calls_old), (new, calls_new) = self.compare(lambda x, u: x + u, 1.0)
        self.assertFalse(new[-1])
        self.assertLess(calls_new, calls_old)

    def test_improved_prefix_still_requires_finite_suffix(self):
        def dynamics(x, u):
            return np.full_like(x, np.nan) if x[0] == 0 and u[0] == 0 else x + u
        _, (new, _) = self.compare(dynamics, -1.0)
        self.assertTrue(new[-1])
        self.assertEqual(new[1][0, 0], -0.5)

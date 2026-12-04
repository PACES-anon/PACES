"""Regression checks for retaining the first whitened control map as the root."""
import unittest

import numpy as np

from reproduction.prefix_lqr import Stage
from reproduction.prefix_qr_v3 import search

if __package__:
    from .test_prefix_fast import batch_costs, oracle_decision
else:
    from test_prefix_fast import batch_costs, oracle_decision


class FirstStageRootTest(unittest.TestCase):
    def test_dense_root_and_overactuated_fallback_match_direct_control_space(self):
        rng = np.random.default_rng(14368)
        n = 4
        x0 = rng.normal(size=n)
        for first_width in (2, n, n+2):
            stages = []
            for m, r, p in ((first_width, 3, 2), (2, 0, 6), (3, 2, 1), (1, 1, 0)):
                A = .85*np.eye(n) + rng.normal(scale=.15, size=(n,n))
                B = rng.normal(size=(n,m))  # The first stored root can have a nonzero upper triangle.
                a = rng.normal(size=n)
                H, C = rng.normal(size=(r,n)), rng.normal(size=(p,n))
                Lr = 2*np.eye(m) + rng.normal(scale=.10, size=(m,m))
                stages.append(Stage(A,B,a,H,rng.normal(size=r),C,rng.normal(size=p),Lr))
            costs = np.array([batch_costs(x0, stages[:t]) for t in range(1,len(stages)+1)])
            for t, (free, terminal) in enumerate(costs, start=1):
                with self.subTest(first_width=first_width, t=t):
                    result = search(x0, iter(stages[:t]), t, .08, "off")
                    np.testing.assert_allclose((result.prefix_cost,result.cost), (free,terminal+t*.08),
                                               rtol=2e-12, atol=2e-12)
            for mode in ("off", "time", "prefix"):
                for price in (0., .08, 8.):
                    with self.subTest(first_width=first_width, mode=mode, price=price):
                        expected = oracle_decision(*costs.T, 1, price, mode)
                        result = search(x0, iter(stages), 1, price, mode)
                        self.assertEqual((result.horizon,result.scanned), (expected[0],expected[2]))
                        np.testing.assert_allclose((result.cost,result.prefix_cost,result.future_lower_bound),
                                                   (expected[1],expected[3],expected[4]), rtol=2e-12, atol=2e-12)

    def test_zero_width_first_control_and_online_tie(self):
        # The empty observation and control maps leave x unchanged. The one
        # admissible endpoint of the positive-price stream wins immediately.
        x0 = np.array([1., -2.])
        stage = Stage(np.eye(2),np.empty((2,0)),np.zeros(2),np.empty((0,2)),
                      np.empty(0),np.eye(2),x0,np.empty((0,0)))

        def single():
            yield stage
            self.fail("Read past the certified endpoint")

        result = search(x0, single(), 1, .25)
        self.assertEqual((result.horizon,result.scanned,result.cost), (1,1,.25))
        tied = search(x0, iter([stage]*3), 1, 0.)
        self.assertEqual((tied.horizon,tied.scanned,tied.cost), (1,3,0.))


if __name__ == "__main__":
    unittest.main()

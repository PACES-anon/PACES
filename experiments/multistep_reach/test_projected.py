"""Independent convex oracle and analytic edge cases for the projected bound."""

from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import lsq_linear

from .projected import Projected


class ProjectedBoundTests(unittest.TestCase):
    def test_free_prefix_center_is_not_a_hard_endpoint(self):
        case = SimpleNamespace(A=[[1.]], B=[[0.]], q=[0.], qf=[1.], umin=[0.],
                               umax=[0.], cap=2, price=0.)
        tube = Projected(case)
        # V(x)=(x-1)^2/2, terminal x^2/2, free continuation x'=x.
        # The minimum is 1/4 at x=1/2. Treating the center as fixed gives 1/2.
        bound = tube.lower(1, np.ones(1), np.ones((1, 1)), 0.)
        self.assertAlmostEqual(bound, .25, places=12)
        self.assertTrue(np.isposinf(tube.lower(2, np.ones(1), np.zeros((1, 1)), 0.)))

    def test_stacked_running_residuals_share_one_prefix_penalty(self):
        case = SimpleNamespace(A=[[1.]], B=[[0.]], q=[2.], qf=[1.],
                               umin=[0.], umax=[0.], cap=4, price=0.)
        # min_z (z² + 3(1+z)²)/2 = 3/8 at the first unread arrival;
        # each additional stage increases the coefficient by two.
        bound = Projected(case).lower(1, np.ones(1), np.ones((1, 1)), 0.)
        self.assertAlmostEqual(bound, 3/8, places=12)
        case.q = [0.]
        self.assertAlmostEqual(Projected(case).lower(1, np.ones(1), np.ones((1, 1)), 0.),
                               1/4, places=12)

    def test_joint_state_and_input_fit_for_each_remaining_horizon(self):
        for flip, deficient, price in product([1., -1.], [True, False], [0., .17]):
            A = np.array([[1., .13 * flip], [-.09, .94]])
            B = np.array([[.25, -.31], [.18, .07]])
            root = np.array([[.15, -.12], [-.07, .2]])[:, :1 if deficient else 2]
            mean = np.array([2.3, -1.7])
            qf = np.array([[1.3, -.31], [-.31, .8]])
            cap = 6
            q = np.array([[.4, .07], [.07, .3]])
            case = SimpleNamespace(A=A, B=B, q=q, qf=qf, umin=np.array([-.28, -.4]),
                                   umax=np.array([.7, .19]), cap=cap, price=price)
            tube = Projected(case)
            C = np.linalg.cholesky(qf).T
            H = np.linalg.cholesky(q).T
            gram = root @ root.T
            for t in range(1, cap):
                exact_suffix = []
                for j in range(1, cap-t+1):
                    # All latent coordinates and all future box controls are
                    # optimized simultaneously. Independent terminal coordinates
                    # may not choose different future controls.
                    transition = np.linalg.matrix_power(A, j)
                    G = np.column_stack([np.linalg.matrix_power(A, j-i-1) @ B for i in range(j)])
                    rows = np.block([[np.eye(root.shape[1]), np.zeros((root.shape[1], G.shape[1]))],
                                     [C @ transition @ root, C @ G]])
                    rhs = np.r_[np.zeros(root.shape[1]), -C @ transition @ mean]
                    for i in range(j):
                        prefix = np.linalg.matrix_power(A, i)
                        influence = np.zeros((len(mean), G.shape[1]))
                        for k in range(i):
                            influence[:, 2*k:2*k+2] = np.linalg.matrix_power(A, i-k-1) @ B
                        rows = np.vstack((rows, np.column_stack((H @ prefix @ root, H @ influence))))
                        rhs = np.r_[rhs, -H @ prefix @ mean]
                    lo = np.r_[np.full(root.shape[1], -np.inf), np.tile(case.umin, j)]
                    hi = np.r_[np.full(root.shape[1], np.inf), np.tile(case.umax, j)]
                    fit = lsq_linear(rows, rhs, bounds=(lo, hi), method="bvls", tol=1e-13)
                    self.assertTrue(fit.success)
                    exact_suffix.append(.7 + (t+j)*price + fit.cost)
                base = .7 + (t+1)*price
                bound = tube.lower(t, mean, gram, .7)
                self.assertGreaterEqual(bound, base)
                self.assertLessEqual(bound, min(exact_suffix) + 1e-11)
                self.assertGreater(bound, base + .01)


if __name__ == "__main__":
    unittest.main()

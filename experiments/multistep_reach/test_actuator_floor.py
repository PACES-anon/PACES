"""Independent control-space checks of the LQ expansion and reach-distance bound."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import lsq_linear

from .actuator_floor import floors


def residual_model(case, T):
    """Stack all weighted residuals as W u+d and keep the state maps."""
    n, m = case.B.shape
    offset = case.x0.copy()
    sensitivity = np.zeros((n, T * m))
    matrix, value, states = [], [], []
    for k in range(T):
        states.append((sensitivity, offset))
        root = np.sqrt(case.q)
        matrix.append(root[:, None] * sensitivity)
        value.append(root * offset)
        command = np.zeros((m, T * m))
        command[:, m*k:m*k+m] = np.eye(m)
        matrix.append(np.sqrt(case.r)[:, None] * command)
        value.append(np.zeros(m))
        sensitivity = case.A @ sensitivity + case.B @ command
        offset = case.A @ offset
    states.append((sensitivity, offset))
    matrix.append(np.sqrt(case.qf)[:, None] * sensitivity)
    value.append(np.sqrt(case.qf) * offset)
    return np.vstack(matrix), np.concatenate(value), states


class ActuatorFloorTest(unittest.TestCase):
    def test_dense_optimum_and_squared_distance_expansion(self):
        case = SimpleNamespace(A=np.array([[1., .125], [0., 1.]]),
                               B=np.array([[.125], [.5]]), x0=np.array([1.5, .25]),
                               umin=np.array([-.125]), umax=np.array([.25]),
                               q=np.array([.5, 0.]), r=np.array([.25]),
                               qf=np.array([2., .5]), cap=7, price=.03125)
        # All coefficients are dyadic. Positive A and B make the corner
        # controls attain the extrema of every reachable component.
        lo, hi = [case.x0], [case.x0]
        for _ in range(case.cap):
            lo.append(case.A @ lo[-1] + case.B @ case.umin)
            hi.append(case.A @ hi[-1] + case.B @ case.umax)
        lo, hi = np.asarray(lo), np.asarray(hi)
        relaxed, aware = floors(case, lo, hi)
        without_rollout, no_actuator = floors(case)
        np.testing.assert_array_equal(without_rollout, relaxed)
        self.assertIsNone(no_actuator)
        self.assertEqual(aware[0], .5 * (case.qf @ np.square(case.x0)))
        for t in range(1, case.cap + 1):
            W, d, maps = residual_model(case, t)
            nominal = np.linalg.lstsq(W, -d, rcond=None)[0]
            trial = np.linspace(case.umin.item(), case.umax.item(), t)
            def cost(u):
                return .5 * np.sum((W @ u + d)**2) + t * case.price

            # The first variation at the unconstrained optimum vanishes.
            self.assertAlmostEqual(cost(trial) - cost(nominal),
                                   .5 * np.sum((W @ (trial - nominal))**2))
            self.assertAlmostEqual(relaxed[t], cost(nominal))
            xs = np.array([s @ nominal + x for s, x in maps])
            dx = xs - np.clip(xs, lo[:t+1], hi[:t+1])
            du = nominal - np.clip(nominal, case.umin, case.umax)
            penalty = np.sum(dx[:-1]**2 @ case.q) + dx[-1]**2 @ case.qf + du @ du * case.r[0]
            self.assertAlmostEqual(aware[t], cost(nominal) + .5 * penalty)
            bounded = lsq_linear(W, -d, bounds=(case.umin.item(), case.umax.item()), tol=1e-13)
            self.assertTrue(bounded.success)
            self.assertLessEqual(aware[t], cost(bounded.x) + 1e-10)
        self.assertGreater(aware[-1], relaxed[-1] + .1)

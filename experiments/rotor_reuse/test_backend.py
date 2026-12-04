"""Regression checks for block elimination, previous-observation state and motor recovery."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

import numpy as np

from experiments.multistep_reach import common, flight
from .backend import CondensedHorizonQPs, PersistentHorizonQPs, block_operators


class RotorBackends(unittest.TestCase):
    def setUp(self):
        self.case = replace(flight.cases()[0], first=1, cap=9)
        self.rng = np.random.default_rng(331)
        self.x = self.rng.normal(0, .17, len(self.case.x0))

    def test_block_cost_and_endpoint_match_uneliminated_dynamics(self):
        case = self.case
        for length in (1, 2, 3, 4):
            with self.subTest(length=length):
                controls = self.rng.normal(0, .12, (length, len(case.r)))
                hessian, endpoint, rhs_linear, rhs_endpoint = block_operators(case, length)
                vector = np.r_[self.x, controls.ravel()]
                x = self.x.copy()
                cost = 0.
                for u in controls:
                    cost += .5 * ((x*x) @ case.q + (u*u) @ case.r)
                    x = case.A @ x + case.B @ u
                np.testing.assert_allclose(endpoint @ vector, x, atol=1e-13)
                self.assertAlmostEqual(.5 * (vector @ hessian @ vector), cost, places=12)
                # Independent first-step RHS covers partial blocks with an arbitrary offset.
                rhs = case.A @ self.x + self.rng.normal(0, .02, len(x))
                x = rhs.copy()
                baseline = rhs.copy()
                delta = 0.
                for k, u in enumerate(controls):
                    if k:
                        delta += .5 * (((x*x - baseline*baseline) @ case.q))
                        x = case.A @ x
                        baseline = case.A @ baseline
                    delta += .5 * ((u*u) @ case.r)
                    x += case.B @ u
                n = len(self.x)
                uvec = controls.ravel()
                predicted = .5 * (uvec @ hessian[n:, n:] @ uvec) + uvec @ rhs_linear @ rhs
                self.assertAlmostEqual(delta, predicted, places=12)
                np.testing.assert_allclose(rhs_endpoint @ rhs + endpoint[:, n:] @ uvec, x, atol=1e-13)

    def test_permuted_and_concurrent_rhs_updates(self):
        reference = common.HorizonQPs(self.case)
        observations = [replace(self.case, x0=scale*self.x) for scale in (1., -2., .5, 1.)]
        for backend in (PersistentHorizonQPs, CondensedHorizonQPs):
            prepared = backend(self.case)
            for horizon in (1, 4, 5, 9):
                def solve(qp, case):
                    first = case.A @ case.x0
                    value, controls, states, violation = qp.solve(case, horizon, first)
                    self.assertEqual(violation, 0.)
                    return value, flight.command_queue(case, controls, states)
                with self.subTest(backend=backend.__name__, horizon=horizon):
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        trials = list(pool.map(lambda case: solve(prepared, case), observations))
                    for case, (value, queue) in zip(observations, trials):
                        expected, motors = solve(reference, case)
                        self.assertAlmostEqual(value / expected, 1., places=8)
                        np.testing.assert_allclose(queue, motors, rtol=0., atol=1e-6)

    def test_condensation_requires_unbounded_internal_states(self):
        bounded = replace(self.case, xmax=np.ones(len(self.case.x0)))
        with self.assertRaisesRegex(ValueError, "unbounded internal states"):
            CondensedHorizonQPs(bounded)

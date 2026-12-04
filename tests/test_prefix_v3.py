"""Independent regression cases for the v3 orchestration shortcuts."""
import unittest

import numpy as np

from reproduction.prefix_v3 import _constant_input_rollout, _StageTargets


class OrchestrationTest(unittest.TestCase):
    def test_exact_autonomous_equilibrium_requires_one_model_call(self):
        seen = []
        def transition(x, u):
            seen.append(tuple(x))
            return x + u
        x = np.array([1., 2.])
        U = np.zeros((15, 2))
        X = _constant_input_rollout(transition, x, U)
        self.assertEqual(len(seen), 1)
        np.testing.assert_array_equal(X, np.broadcast_to(x, (16, 2)))

    def test_signed_zero_is_not_an_equilibrium(self):
        def transition(x, u):
            return [1. if np.signbit(x[0]) or x[0] == 1 else -0.]
        X = _constant_input_rollout(transition, np.array([0.]), np.zeros((3, 1)))
        self.assertTrue(np.signbit(X[1, 0]))
        np.testing.assert_array_equal(X[2:, 0], [1., 1.])

    def test_wrap_and_dense_weights_agree_with_individual_stages(self):
        rng = np.random.default_rng(807)
        X = rng.normal(3., 5., size=(18, 4))
        goal = X[1] + 1.
        for H in (np.diag([1., 2., 3., 4.]), rng.normal(size=(4,4))):
            C = 2*H
            y, z = _StageTargets(H, C).block(X, goal, [1,3])
            errors = X - goal
            for row in errors:
                for j in (1,3):
                    row[j] = (row[j]+np.pi) % (2*np.pi) - np.pi
            np.testing.assert_allclose(y, [-H @ e for e in errors[:-1]], rtol=1e-15, atol=1e-14)
            np.testing.assert_allclose(z, [-C @ e for e in errors[1:]], rtol=1e-15, atol=1e-14)

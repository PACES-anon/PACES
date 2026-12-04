"""Exact rational oracles and fallback cases for the PiPER lifted-QP certificate."""
from fractions import Fraction
from unittest import TestCase, mock

import numpy as np

from experiments.piper_transfer import planner as p
from experiments.piper_transfer import screening as s


def exact(x):
    return Fraction.from_float(float(x))


def stationary_input():
    return dict(q=np.zeros(6), dq=np.zeros(6), bias=np.zeros(6), mass=np.eye(6),
                damping=np.ones(6), joint_limits=np.tile([-2., 2.], (6, 1)),
                torque_limits=np.tile([-8., 8.], (6, 1)),
                q_ref=np.zeros((13, 6)), dq_ref=np.zeros((13, 6)),
                horizons=tuple(range(4, 13)), dt=0.02)


class PrefixBoundTest(TestCase):
    def test_exact_rational_prefix_oracle_with_cancelling_columns(self):
        k = 4
        base = np.zeros((k+1, 12))
        ref = np.zeros_like(base)
        sens = np.zeros((k+1, 12, 6*k))
        base[0, :2] = [1.1, -0.9]
        # Two active controls, nearly dependent columns, and mixed state weights.
        sens[1, 0, :2] = [1., 1.+2.**-40]
        sens[2, 6, :2] = [1., 1.-2.**-40]
        sens[3, 2, :2] = [-1.2, -1.2]
        ref[1, 0], base[2, 6], ref[3, 2] = -1.7, 1.1, 1.9
        w = [exact(g) for g in np.tile(s._W, k)]
        e = [exact(x)-exact(y) for x, y in zip(base[:k].flat, ref[:k].flat)]
        cols = [[exact(x) for x in sens[:k, :, j].flat] for j in (0, 1)]
        def weighted(x, y):
            return sum(a*b*c for a,b,c in zip(w, x, y))
        aa, bb = (weighted(x, x) + exact(p.TORQUE_WEIGHT) for x in cols)
        ab = weighted(*cols)
        ga, gb = (weighted(e, x) for x in cols)
        optimum = weighted(e, e) - (bb*ga**2-2*ab*ga*gb+aa*gb**2)/(aa*bb-ab**2)
        bound = s._prefix_floor(k, base, sens, ref)
        self.assertGreater(bound, 0.99*float(optimum))
        self.assertLessEqual(exact(bound), optimum)
        # A poor or unusable dual proposal can only weaken the bound.
        for scale in (0., -1234., np.nan):
            with mock.patch.object(s, "_proposal", return_value=np.full(k*12, scale)):
                self.assertLessEqual(exact(s._prefix_floor(k, base, sens, ref)), optimum)

    def test_feasible_upper_against_exact_rational_rollout(self):
        inputs = stationary_input()
        _, args = s._prepare(**inputs)
        base, sens, ref, bias, joint, torque, dt = args
        n = 4
        bias[:] = np.linspace(-1.3, 2.7, 6)
        ref[:, 6:] = np.linspace(-0.1, 0.4, 6)
        commands = np.tile(bias, (n, 1))
        commands += np.linspace(0.02, 0.15, n*6).reshape(n, 6)
        v = [exact(u)-exact(b) for row in commands for u,b in zip(row, bias)]
        running = exact(p.TORQUE_WEIGHT)*sum(value**2 for value in v)
        terminal = Fraction(0)
        for k in range(n+1):
            target = ref[k if k < n else -1]
            weights = s._W if k < n else s._WF
            for j, weight in enumerate(weights):
                x = exact(base[k,j])+sum(exact(a)*u for a,u in zip(sens[k,j], v))
                if j < 6:
                    self.assertLessEqual(exact(joint[j,0]), x)
                    self.assertLessEqual(x, exact(joint[j,1]))
                cost = exact(weight)*(x-exact(target[j]))**2
                if k < n:
                    running += cost
                else:
                    terminal += cost
        true_score = exact(dt)*(exact(p.TIME_PRICE)*n+running)+terminal
        candidate = p.Candidate(n, float(true_score), "optimal", "cholesky")
        upper = s._upper(candidate, commands, *args)
        self.assertLessEqual(true_score, exact(upper))
        self.assertGreaterEqual(upper, candidate.objective)
        commands[0,0] = np.nextafter(torque[0,1], np.inf)
        self.assertEqual(s._upper(candidate, commands, *args), np.inf)

    def test_unverified_boundary_and_unsupported_magnitudes_enumerate(self):
        for change in ("boundary", "range"):
            inputs = stationary_input()
            if change == "boundary":
                inputs["joint_limits"][:,1] = 0.0
            else:
                inputs["torque_limits"] *= 10.0
            with self.subTest(change=change):
                full, _ = s.solve("full", inputs)
                for method in ("time", "paces"):
                    filtered, diag = s.solve(method, inputs)
                    self.assertIsNone(diag["stop_before"])
                    self.assertEqual(filtered.candidates, full.candidates)
                    np.testing.assert_array_equal(filtered.commands, full.commands)

    def test_equal_bounds_do_not_stop_and_backend_errors_surface(self):
        inputs = stationary_input()
        cand_score = inputs["dt"] * (4*p.TIME_PRICE)
        with mock.patch.object(s, "_lower_time", return_value=cand_score), \
             mock.patch.object(p, "_solve_horizon", wraps=p._solve_horizon) as solve:
            plan, diag = s.solve("time", inputs)
            self.assertIsNone(diag["stop_before"])
            self.assertEqual(plan.horizon, 4)
            self.assertEqual(solve.call_count, len(inputs["horizons"]))
        with mock.patch.object(p, "_solve_horizon", side_effect=RuntimeError("unresolved")):
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                s.solve("paces", inputs)

    def test_failed_prefix_factorization_uses_valid_time_only_evidence(self):
        inputs = stationary_input()
        inputs["q_ref"][:,0] = np.linspace(0., 0.13, len(inputs["q_ref"]))
        with mock.patch.object(s, "_proposal", side_effect=np.linalg.LinAlgError) as proposal:
            filtered, diag = s.solve("paces", inputs)
        self.assertTrue(proposal.called)
        time, time_diag = s.solve("time", inputs)
        self.assertEqual(diag["stop_before"], time_diag["stop_before"])
        self.assertEqual(filtered.candidates, time.candidates)
        np.testing.assert_array_equal(filtered.commands, time.commands)

"""A skipped prefix proposal must defer to enumeration or another strict certificate."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.piper_direct_fallback import planner as previous
from experiments.piper_gate.frozen import registered_inputs
from experiments.piper_motion_tail import second
from experiments.piper_proposal_gate import planner as policy
from experiments.piper_screening.frozen import inputs_from
from experiments.piper_transfer import planner


def candidate(n, cost):
    return planner.Candidate(n, cost, 'optimal', 'test')


class PresolveGateTest(unittest.TestCase):
    def test_defer_requires_strict_decrease_and_latest_incumbent(self):
        a, b = candidate(5, 13.), candidate(6, 7.)
        with patch.object(planner, 'TIME_PRICE', 1.):
            self.assertFalse(policy.defer_proposal([a], a, 12, 1.))
            self.assertFalse(policy.defer_proposal([a,b], a, 12, 1.))
            self.assertFalse(policy.defer_proposal([a,b], b, 12, 1.))
            higher = candidate(5, np.nextafter(13., np.inf))
            self.assertTrue(policy.defer_proposal([higher,b], b, 12, 1.))

    def test_decline_never_excludes_a_candidate_by_itself(self):
        args = (None, None, None, None, None, None, 0.02)
        costs = dict(zip(range(4, 13), (0.020, 0.015, 0.011, 0.0034, 0.0031, 0.0032, 0.0033, 0.0034, 0.0035)))
        for upper_valid, expected_count in ((True,5), (False,9)):
            native = Mock()
            native.estimate.side_effect = lambda k,*_: 0.0 if k == 4 else 1.0
            native.supported.return_value = True
            native.upper.side_effect = lambda _,dt,objective,*rest: objective if upper_valid else np.inf
            with patch.object(planner, '_solve_horizon', side_effect=lambda n,*_: (candidate(n,costs[n]), np.zeros((n,6)))) as qp, \
                    patch.object(second, '_floor', side_effect=AssertionError('Unexpected dual proposal')):
                plan, info = policy._screen(native, planner.HORIZONS, args, 0, moving=True)
            self.assertEqual(info['proposal_skips'], 1)
            self.assertEqual(info['dual_proposals'], 0)
            self.assertEqual(qp.call_count, expected_count)
            self.assertEqual(plan.horizon, 8)
            if upper_valid:
                self.assertGreater(info['lower_at_stop'], info['upper_at_stop'])
            else:
                self.assertIsNone(info['stop_before'])

    def test_observed_last_unproductive_attempt_never_calls_dual_solver(self):
        if not (second._location()/'build.json').exists():
            self.skipTest('Build the native PiPER certificate checker first')
        rows, registered = registered_inputs()
        with patch.object(second, '_floor', wraps=second._floor) as actual:
            found = []
            for i in registered:
                x = inputs_from(rows[i]); actual.reset_mock()
                reference,_ = previous.solve(x)
                if actual.call_count:
                    found.append((x,reference))
        self.assertEqual(len(found), 1)
        x, reference = found[0]
        with patch.object(second, '_floor', side_effect=AssertionError('Paid for an unproductive proposal')):
            result, info = policy.solve(x)
        self.assertEqual((info['proposal_skips'], info['dual_proposals'], info['solved']), (1,0,9))
        self.assertEqual(result.candidates, reference.candidates)
        self.assertEqual(result.horizon, reference.horizon)
        self.assertEqual(np.float64(result.objective).tobytes(), np.float64(reference.objective).tobytes())
        self.assertEqual(result.commands.tobytes(), reference.commands.tobytes())

    def test_noncanonical_grid_retains_full_scan_fallback(self):
        rows,_ = registered_inputs(); x=inputs_from(rows[0]); x['horizons']=(4,8,12)
        reference=planner.scan(**x)
        result,info=policy.solve(x)
        self.assertFalse(info['native_dispatch'])
        self.assertEqual((info['dual_proposals'], info['proposal_skips']), (0,0))
        self.assertEqual(result.candidates, reference.candidates)
        self.assertEqual(result.commands.tobytes(), reference.commands.tobytes())

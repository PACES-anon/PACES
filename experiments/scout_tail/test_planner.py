"""Check both regions of the localized admissible Scout screen."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from experiments.scout_settle.affine import canonical
from experiments.scout_settle.affine_cuts import AffineEnvelope
from experiments.scout_turn.closed_loop import make_template
from .planner import CAPTURE, LocalEnvelope, TailPrepared


class LocalScreenTests(TestCase):
    def test_local_floor_is_no_larger_than_the_full_bank(self):
        fallback = Mock()
        case = make_template()
        with np.load(CAPTURE, allow_pickle=False) as data:
            local = LocalEnvelope(data, fallback)
            full = AffineEnvelope(data['constants'], data['coefficients'])
            states = data['states'][::19]
        for x in states:
            x = canonical(x)
            floored = local.lower(case, x)
            all_witnesses = full.lower(case, x)
            self.assertTrue(np.all(np.isfinite(floored)))
            self.assertTrue(np.all(floored <= all_witnesses))
        fallback.lower.assert_not_called()

    def test_distant_state_uses_original_floors(self):
        case = make_template()
        x = np.array([-6., 4., .5, .4, .5, .4])
        with np.load(CAPTURE, allow_pickle=False) as data:
            fallback = Mock()
            local = LocalEnvelope(data, fallback)
        self.assertIs(local.lower(case, x), fallback.lower.return_value)
        fallback.lower.assert_called_once_with(case, x)

    def test_capture_state_matches_exhaustive_recovery(self):
        case = replace(make_template(),x0=np.array([-.014,.04,.65,.23,.65,.23]))
        planner = TailPrepared(case)
        full = planner.plan(case, 'full')
        screened = planner.plan(case)
        self.assertEqual((screened['T'],screened['J']),(full['T'],full['J']))
        np.testing.assert_array_equal(screened['queue'], full['queue'])
        for t,lower in screened['horizon_lowers'].items():
            self.assertLessEqual(lower,full['candidates'][t]+1e-9)

"""Check indexing, signs and rounding of transferred horizons with an exact independent oracle."""

from dataclasses import replace
from fractions import Fraction
from unittest import TestCase

import numpy as np

from experiments.multistep_reach import scout
from experiments.scout_recovery.witness import RationalModel
from .certify import aligned_rows, as_rationals, rational_dual
from .dual import transfer


class TransferTests(TestCase):
    def test_all_padded_and_truncated_lengths(self):
        c = replace(scout.cases()[0], cap=9)
        m = RationalModel(c)
        tube = [m.X]*(1+c.cap)
        rng = np.random.default_rng(28)
        for pivot in (1,4,c.cap):
            # Dyadic values keep extrapolation exactly representable. The exact
            # oracle uses scalar interval minimization and no online summations.
            rows = rng.integers(-12,13,size=(pivot,len(c.x0))) / 8.
            y = as_rationals(rows)
            curve = transfer(c,pivot,rows)
            for t in range(1,c.cap+1):
                exact = max(rational_dual(m,tube,witness) for witness in aligned_rows(y,t))
                self.assertLessEqual(Fraction(curve[t]), exact)
                self.assertAlmostEqual(curve[t],float(exact),places=8)

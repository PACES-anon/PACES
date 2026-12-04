"""Audit interpolated witnesses against rational dual minima and exact baseline commands."""

from dataclasses import replace
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from experiments.scout_recovery.witness import RationalModel
from experiments.scout_screen.certify import rational_dual, as_rationals
from experiments.scout_screen.planner import ScreenPrepared
from experiments.scout_turn.closed_loop import make_template
from .duals import DualBank
from .search import FastPrepared


class BankTests(unittest.TestCase):
    def test_interpolated_values_are_below_exact_duals(self):
        case = make_template()
        bank = DualBank(case)
        for angle in (-.213,.213):
            x = np.array([-1.42,angle,.73,.67,.73,.67])
            c = replace(case,x0=x)
            floors, y = bank.lower(c), bank.interpolate(x)
            m = RationalModel(c)
            for idx in (0,17,29,57):
                witness = as_rationals(y[bank.begin[idx]:bank.end[idx]+1])
                exact = rational_dual(m,[m.X]*(1+c.cap),witness)
                self.assertLessEqual(Fraction(floors[idx]), exact)
                self.assertAlmostEqual(floors[idx],float(exact),places=7)

    def test_nonfinite_bank_entries_cannot_prune(self):
        case = replace(make_template(),x0=np.array([-1.30,.13,.5,.5,.5,.5]))
        fast = FastPrepared(case)
        baseline = ScreenPrepared(case).plan(case)
        corrupt = np.resize([np.nan, np.inf,-np.inf], len(fast.horizons))
        with patch.object(fast.bank,"lower",return_value=corrupt):
            result = fast.plan(case)
        self.assertEqual((result["T"],result["J"]),(baseline["T"],baseline["J"]))
        np.testing.assert_array_equal(result["queue"],baseline["queue"])

    def test_model_change_and_earliest_equal_horizon(self):
        case = replace(make_template(),price=0.,x0=np.zeros(6))
        planner = FastPrepared(case)
        self.assertIsNone(planner.bank.witnesses)
        result = planner.plan(case)
        self.assertEqual(result["T"],case.first)
        self.assertEqual(result["qps"],len(planner.horizons))

    def test_outside_approach_runs_unmodified_search(self):
        case = replace(make_template(),x0=np.array([-.55,.84,.2,-.2,.2,-.2]))
        planner = FastPrepared(case)
        original = ScreenPrepared(case).plan(case)
        with patch.object(planner.bank,"lower",side_effect=AssertionError):
            result = planner.plan(case)
        self.assertEqual(result["candidates"],original["candidates"])
        np.testing.assert_array_equal(result["queue"],original["queue"])

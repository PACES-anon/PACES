"""Guarded dual offsets, symmetry, fallback and earliest-tie checks."""
from dataclasses import replace
from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from experiments.scout_turn.closed_loop import make_template
from experiments.scout_recovery.witness import RationalModel
from experiments.scout_screen.certify import as_rationals, rational_dual
from experiments.scout_refine.duals import DualBank
from experiments.scout_refine.search import FastPrepared
from .affine import AffinePrepared, canonical, symmetric
from .affine_cuts import compile_witness, AffineEnvelope


class PlaneTests(TestCase):
    def test_compiled_planes_bound_exact_rational_dual(self):
        template = make_template()
        bank = DualBank(template)
        witnesses = [bank.interpolate(np.array([-.91,.29,.4,.5,.4,.5])),
                     bank.interpolate(np.array([-1.52,-.43,.56,.38,.56,.38]))]
        offsets, coefficients = zip(*(compile_witness(template, bank.horizons, w) for w in witnesses))
        envelope = AffineEnvelope(offsets, coefficients)
        for obs in ([-1.53,.19,.64,.38,.64,.38],[.1,-.75,-.30,.60,-.30,.60]):
            case = replace(template,x0=np.array(obs))
            model = RationalModel(case)
            floor = envelope.lower(case)
            for i in (0,16,35,57):
                exact = max(rational_dual(model,[model.X]*(1+case.cap),
                                          as_rationals(w[bank.begin[i]:bank.end[i]+1])) for w in witnesses)
                self.assertLessEqual(Fraction(floor[i]),exact)
                self.assertAlmostEqual(float(floor[i]),float(exact),places=7)

    def test_reflections_and_returned_decisions(self):
        template = make_template()
        self.assertTrue(symmetric(template))
        fast, old = AffinePrepared(template), FastPrepared(template)
        original = np.array([-.68,.74,.4,.23,.4,.23])
        mirror = original[[0,1,3,2,5,4]]
        mirror[1] *= -1
        for x in (original,mirror,-original,-mirror):
            np.testing.assert_array_equal(canonical(x),original)
            case = replace(template,x0=x)
            new, previous = fast.plan(case), old.plan(case)
            self.assertEqual((new["T"],new["J"]),(previous["T"],previous["J"]))
            np.testing.assert_array_equal(new["queue"],previous["queue"])

    def test_nonfinite_plane_cannot_exclude(self):
        case=replace(make_template(),x0=np.array([-.77,.14,-.3,.4,-.3,.4]))
        fast = AffinePrepared(case)
        reference = FastPrepared(case).plan(case)
        invalid = np.resize([np.inf,np.nan,-np.inf], len(fast.horizons))
        with patch.object(fast.envelope,"lower",return_value=invalid):
            result = fast.plan(case)
        self.assertEqual(result["T"],reference["T"])
        np.testing.assert_array_equal(result["queue"],reference["queue"])

    def test_model_change_falls_back_and_preserves_ties(self):
        case=replace(make_template(),price=0.,x0=np.zeros(6))
        planner=AffinePrepared(case)
        self.assertIsNone(planner.envelope)
        result=planner.plan(case)
        self.assertEqual(result["T"],case.first)
        self.assertEqual(result["qps"],case.cap-case.first+1)

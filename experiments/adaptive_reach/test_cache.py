"""Regression checks for observation-independent reachability caches."""

from dataclasses import replace
import unittest

import numpy as np

from experiments.multistep_reach import common, flight, scout
from experiments.multistep_reach.actuator_floor import floors
from .planner import Prepared, _ActuatorMaps, model_key


class CacheTests(unittest.TestCase):
    def test_actuator_curve_is_observation_dependent(self):
        for platform in (flight, scout):
            original = platform.cases()
            initial = replace(original[0], cap=12)
            maps = _ActuatorMaps(initial)
            for other in original[::2][:5]:
                case = replace(other, cap=12)
                self.assertEqual(model_key(initial), model_key(case))
                lo, hi = platform.envelope(case)
                _, reference = floors(case, lo, hi)
                np.testing.assert_allclose(maps.lower(case, lo, hi), reference,
                                           atol=2e-9, rtol=5e-12)

    def test_closed_gate_is_lazy_and_accepts_only_the_same_model(self):
        case = replace(scout.cases()[0], first=3, cap=8)
        cache = Prepared(case, scout)
        closed = cache.plan(case, "adaptive", lambda c: False)
        baseline = common.plan(case, cache.templates, scout, "paces")
        self.assertEqual((closed["T"], closed["K"]), (baseline["T"], baseline["K"]))
        np.testing.assert_array_equal(closed["queue"], baseline["queue"])
        self.assertFalse(closed["reach_enabled"])
        self.assertEqual(cache.reach_cache_ms, 0.)
        opened = cache.plan(case, "adaptive", lambda c: True)
        self.assertGreater(opened["cache_build_ms"], 0.)
        self.assertFalse(opened["cache_hit"])
        other = replace(case, x0=.9*case.x0)
        hit = cache.plan(other, "always")
        reference = common.plan(other, cache.templates, scout, "reach")
        self.assertTrue(hit["cache_hit"])
        self.assertEqual((hit["T"], hit["K"]), (reference["T"], reference["K"]))
        np.testing.assert_array_equal(hit["queue"], reference["queue"])
        with self.assertRaises(ValueError):
            cache.plan(replace(case, q=case.q+.5), "paces")


if __name__ == "__main__":
    unittest.main()

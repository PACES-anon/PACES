"""Check the frozen threshold, delayed admission checks, canonical fallback and hold decisions."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.piper_no_gain import planner as policy, selection
from experiments.piper_motion_tail import second
from experiments.piper_transfer import planner as canonical


def stationary_input():
    return dict(q=np.zeros(6), dq=np.zeros(6), mass=np.eye(6), bias=np.zeros(6),
                damping=np.ones(6), joint_limits=np.tile([-2.,2.],(6,1)),
                torque_limits=np.tile([-8.,8.],(6,1)), q_ref=np.zeros((13,6)),
                dq_ref=np.zeros((13,6)), dt=0.020, horizons=canonical.HORIZONS)


class SelectionTest(unittest.TestCase):
    def test_development_rule_and_published_threshold_agree(self):
        recomputed = selection.select(selection.DEVELOPMENT)
        archive = Path(policy.__file__).parent / "data/selection.json"
        self.assertEqual(recomputed, json.loads(archive.read_text()))
        self.assertEqual(policy.THRESHOLD, recomputed["threshold"])


class NoGainGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (second._location() / "build.json").exists():
            raise unittest.SkipTest("Build the native motion-tail checker to exercise its dispatch")
        second.require_native()

    def assert_same(self, actual, full):
        self.assertEqual(actual.horizon, full.horizon)
        self.assertEqual(np.float64(actual.objective).tobytes(), np.float64(full.objective).tobytes())
        self.assertEqual(actual.commands.shape, full.commands.shape)
        self.assertEqual(actual.commands.tobytes(), full.commands.tobytes())

    def test_newly_rejected_request_runs_one_scan_without_proposal(self):
        inputs = stationary_input()
        # Endpoint motion gives a feature inside the interval admitted by the old gate only.
        inputs["q_ref"][-1,0] = 0.008
        native = second._load()[0]
        ratio = native.effort(inputs["mass"], inputs["q_ref"], inputs["dq_ref"],inputs["dt"])
        self.assertGreater(ratio, policy.THRESHOLD)
        self.assertLessEqual(ratio, 0.25)
        full = canonical.scan(**inputs)
        with patch.object(second,"_screen",side_effect=AssertionError("unexpected certificate")), \
                patch.object(canonical,"scan",wraps=canonical.scan) as enumeration:
            plan, info = policy.solve(inputs)
        enumeration.assert_called_once()
        self.assertFalse(info["gate_open"])
        self.assertEqual(info["certificate_ns"],info["gate_ns"])
        self.assertEqual(plan.candidates,full.candidates)
        self.assert_same(plan,full)

    def test_hold_still_requires_original_strict_bound(self):
        x = stationary_input()
        plan, info = policy.solve(x)
        old, old_info = second.solve_native(x)
        self.assert_same(plan,old)
        self.assertEqual(info["stop_before"],old_info["stop_before"])
        self.assertGreater(info["lower_at_stop"],info["upper_at_stop"])
        self.assertEqual(info["solved"],1)

    def test_admitted_feature_on_unsupported_grid_falls_back(self):
        x = stationary_input()
        x["horizons"] = (4,12)
        with patch.object(second,"_screen",side_effect=AssertionError("unexpected certificate")):
            plan, info = policy.solve(x)
        full = canonical.scan(**x)
        self.assertFalse(info["gate_open"])
        self.assertEqual(plan.candidates,full.candidates)
        self.assert_same(plan,full)

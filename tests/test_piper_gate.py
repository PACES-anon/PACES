"""Check gate-only scheduling, feature units and development threshold selection."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.piper_screening import gated
from experiments.piper_transfer import planner, screening


def request():
    return dict(q=np.zeros(6), dq=np.zeros(6), bias=np.zeros(6), mass=np.eye(6),
                damping=np.ones(6), joint_limits=np.tile([-2., 2.], (6, 1)),
                torque_limits=np.tile([-8., 8.], (6, 1)),
                q_ref=np.zeros((13, 6)), dq_ref=np.zeros((13, 6)),
                horizons=planner.HORIZONS, dt=0.02)


class PiperGateTest(unittest.TestCase):
    def test_energy_feature_matches_integrated_affine_torque(self):
        inputs = request()
        duration = 8 * inputs["dt"]
        mass = inputs["mass"]
        mass[0, 1] = mass[1, 0] = 0.3
        velocity = np.linspace(-0.6, 0.5, 6)
        quadratic = np.linspace(-1., 2., 6)
        cubic = np.linspace(1.5, -0.5, 6)
        inputs["dq_ref"][0] = velocity
        inputs["q_ref"][-1] = duration*velocity + duration**2*quadratic + duration**3*cubic
        inputs["dq_ref"][-1] = velocity + 2*duration*quadratic + 3*duration**2*cubic
        a = mass @ (2 * quadratic)
        b = mass @ (6 * cubic)
        integral = duration * (a @ a) + duration**2 * (a @ b) + duration**3/3 * (b @ b)
        time_charge = (12-4) * inputs["dt"] * planner.TIME_PRICE
        self.assertAlmostEqual(gated.effort_ratio(inputs), planner.TORQUE_WEIGHT * integral / time_charge)

    def test_original_planner_on_each_side_of_gate(self):
        for moving in (False, True):
            inputs = request()
            if moving:
                inputs["q_ref"][:, 0] = np.linspace(0., 0.05, 13)
            with self.subTest(moving=moving):
                plan, diag = gated.solve(inputs)
                self.assertEqual(diag["gate_open"], not moving)
                self.assertLessEqual(diag["gate_ns"], diag["certificate_ns"])
                full = planner.scan(**inputs)
                self.assertEqual(plan.horizon, full.horizon)
                self.assertEqual(plan.objective, full.objective)
                self.assertEqual(plan.commands.tobytes(), full.commands.tobytes())
                if moving:
                    self.assertEqual(diag["gate_ns"], diag["certificate_ns"])
                    self.assertEqual(plan.candidates, full.candidates)
                else:
                    self.assertLess(len(plan.candidates), len(full.candidates))
                    self.assertGreater(diag["lower_at_stop"], diag["upper_at_stop"])

    def test_unrecognized_grid_and_nonfinite_feature_use_full_scan(self):
        inputs = request()
        inputs["horizons"] = (4, 12)
        self.assertEqual(gated.effort_ratio(inputs), np.inf)
        plan, diag = gated.solve(inputs)
        self.assertFalse(diag["gate_open"])
        self.assertEqual(plan.candidates, planner.scan(**inputs).candidates)
        with patch.object(gated, "effort_ratio", return_value=float("nan")), \
             patch.object(screening, "solve", wraps=screening.solve) as dispatch:
            gated.solve(inputs)
            self.assertEqual(dispatch.call_args.args[0], "full")

    def test_published_threshold_is_development_winner(self):
        path = Path(__file__).resolve().parents[1] / "experiments/piper_screening/data/gate_development"
        selection = json.loads((path / "selection.json").read_text())
        candidates = selection["candidates"]
        selected = max((c for c in candidates if c["admitted"]),
                       key=lambda c: (c["retained_motion_savings"], -c["threshold"]))
        self.assertEqual(gated.THRESHOLD, selected["threshold"])
        self.assertEqual(gated.THRESHOLD, selection["threshold"])

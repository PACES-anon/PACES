"""Check a torque-limited case outside the nominal PiPER closed-loop archive."""
import gzip
from itertools import islice
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.piper_transfer import planner
from experiments.piper_transfer.audit import verify_prediction


class TorqueBoundTest(unittest.TestCase):
    def test_mid_transfer_with_active_motor_limits(self):
        archive = Path(__file__).resolve().parents[1] / "experiments/piper_transfer/data/replans.jsonl.gz"
        with gzip.open(archive, "rt") as source:
            raw = json.loads(next(islice(source, 150, None)))["input"]
        inputs = {k: np.asarray(value) for k, value in raw.items() if k not in ("dt", "horizons")}
        # In the nominal experiment all unconstrained optima are feasible.
        # This regression forces active faces on the same frozen state and reference.
        limits = inputs["bias"][:, None] + np.array([[-0.18, 0.18]])
        inputs["torque_limits"] = limits
        plan = planner.scan(**inputs, dt=raw["dt"], horizons=raw["horizons"])
        self.assertEqual([c.horizon for c in plan.candidates], raw["horizons"])
        self.assertTrue(np.all(plan.commands <= limits[:, 1] + planner.PRIMAL_TOL))
        self.assertTrue(np.all(plan.commands >= limits[:, 0] - planner.PRIMAL_TOL))
        self.assertEqual(plan.candidates[0].backend, "slsqp")
        verify_prediction(**inputs, dt=raw["dt"], commands=plan.commands, score=plan.objective)


if __name__ == "__main__":
    unittest.main()

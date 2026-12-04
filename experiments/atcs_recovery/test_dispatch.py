import json
from pathlib import Path
import unittest

import numpy as np

from ..atcs_quad.plant import COMMAND_MAX_N, DT
from ..atcs_quad.run import MODEL, PERIOD
from .run import Feedback, frozen_cases, gusts, schedule


class DispatchTests(unittest.TestCase):
    def test_delayed_install_uses_nominal_then_corrects_new_error_without_clipping(
        self,
    ):
        nominal = 4 * COMMAND_MAX_N
        state0 = np.array([1.0, 0.0])
        accel = nominal / MODEL["mass"] - MODEL["gravity"]

        def free(t):
            return state0 + np.array([0.5 * accel * t * t, accel * t])

        queue = dict(
            slot=0,
            horizon=2,
            thrusts=[nominal, nominal],
            states=[state0, free(MODEL["dt"]), free(2 * MODEL["dt"])],
        )
        feedback = Feedback(True)
        offset0 = np.array([0.03, -0.17])
        self.assertAlmostEqual(feedback(queue, 10, free(10 * DT) + offset0), nominal)
        elapsed = (PERIOD - 10) * DT
        offset = offset0 + [elapsed * offset0[1], 0.0]
        shock = np.array([0.0, -0.4])
        # This command can exceed the envelope; the dispatch block contains no extra limiter.
        result = feedback(queue, PERIOD, free(MODEL["dt"]) + offset + shock)
        self.assertAlmostEqual(result, nominal + np.dot(MODEL["gain"], shock))
        self.assertGreater(result, 4 * COMMAND_MAX_N)

    def test_frozen_starts_and_disturbance_identical_across_all_arms(self):
        p = Path(__file__).resolve().parents[1] / "atcs_quad/data/protocol.json"
        original = json.loads(p.read_text())["cases"]
        self.assertEqual([vars(c) for c in frozen_cases()], original)
        first, second = np.array_split(np.asarray(schedule(), dtype=object), 2)
        self.assertEqual(
            [tuple(r[1:]) for r in first], [tuple(r[1:]) for r in reversed(second)]
        )
        self.assertTrue(
            all(v.shape == (1200,) and not v.flags.writeable for v in gusts().values())
        )

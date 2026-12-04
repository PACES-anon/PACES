import unittest
from types import SimpleNamespace

import numpy as np

from .oracle import compare, motor_queue
from .immediate import compare_episodes


class OracleTests(unittest.TestCase):
    def plan(self, thrusts, branch="C1"):
        return SimpleNamespace(horizon=len(thrusts), thrusts=np.array(thrusts), objective=1.,
                               branch=branch, terminal_generators=np.empty((2, 0)))

    def test_all_motor_controls_and_terminal_policy_are_compared(self):
        full = self.plan([8., 9.])
        np.testing.assert_array_equal(motor_queue(full), [[2.] * 4, [2.25] * 4])
        plans = {"exhaustive": full, "atcs": full, "paces": full}
        self.assertEqual(compare(plans), (True, 0., 0.))
        plans["paces"] = self.plan([8., 9.04])
        ok, cost_error, force_error = compare(plans)
        self.assertFalse(ok)
        self.assertEqual(cost_error, 0.)
        self.assertAlmostEqual(force_error, .01)
        plans["paces"] = self.plan([8., 9.], "C2")
        self.assertFalse(compare(plans)[0])

    def test_immediate_failures_and_changed_histories(self):
        requests = [{"slot": 0, "observation": [1., 0.], "history": None, "status": "failed"},
                    {"slot": 1, "observation": [1., 0.], "history": None, "status": "installed",
                     "objective": 3., "branch": "C1", "horizon": 2, "per_motor_N": [2.3, 2.2]}]
        ref = dict(case_id="one", task="altitude_hold", method="atcs", logs=requests, trace_sha256="trace")
        trial = dict(ref, method="paces", logs=[dict(r) for r in requests])
        pair = compare_episodes((ref, trial))
        self.assertTrue(all(r["match"] for r in pair["decisions"]))
        self.assertFalse(pair["decisions"][0]["both_installed"])
        trial["logs"][1]["history"] = "another installed plan"
        result = compare_episodes((ref, trial))["decisions"][1]
        self.assertFalse(result["common_input"])
        self.assertFalse(result["match"])


if __name__ == "__main__":
    unittest.main()

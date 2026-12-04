import unittest
import numpy as np

from .design import frozen_cases, frozen_model, schedule, preview
from .run import Dispatch, run_episode
from .tasks import PERIOD


class ScheduleChecks(unittest.TestCase):
    def test_pairing_and_frozen_references(self):
        seq = schedule()
        self.assertEqual(len(set((o, c.case_id, m, b) for o, c, m, b in seq)), 288)
        self.assertEqual(
            [x[1:] for x in seq[:144]], [x[1:] for x in reversed(seq[144:])]
        )
        for c in frozen_cases():
            m = frozen_model(c.robot)
            self.assertEqual(preview(c, 39).shape, (m["cap"] + 1, len(c.x0)))

    def test_deadline_and_handover(self):
        c = frozen_cases()[0]
        model = frozen_model(c.robot)
        f = Dispatch(model)
        n = len(c.x0)
        row = dict(
            slot=0,
            status="accepted",
            elapsed_ns=50_000_000,
            latency_ms=50,
            delivered=True,
            horizon=2,
            inputs=[[0.15, -0.1], [0.1, 0.12]],
            states=[list(c.x0)] * 3,
        )
        # On installation the common feedback centers on the observed state.
        np.testing.assert_allclose(
            f.command(row, 10, np.asarray(c.x0) + 0.05), [0.15, -0.1], atol=1e-14
        )
        rows = [
            row,
            dict(
                slot=1,
                status="late",
                elapsed_ns=150_000_001,
                latency_ms=150.000001,
                delivered=False,
                horizon=1,
                inputs=[[0.0, 0.0]],
                states=[list(c.x0)] * 2,
            ),
            dict(
                slot=2, status="busy", latency_ms=None, delivered=False, solved_lps=None
            ),
        ]
        for j in range(3, 40):
            rows.append(
                dict(
                    slot=j,
                    status="failed",
                    elapsed_ns=400,
                    latency_ms=0.0004,
                    delivered=False,
                    solved_lps=0,
                    error_kind="infeasible",
                )
            )
        out, _ = run_episode(c, "atcs", 50, "test", archive={"logs": rows})
        self.assertEqual(out["logs"][0]["install_tick"], 10)
        self.assertEqual(out["logs"][2]["status"], "busy")
        self.assertFalse(any(r["delivered"] for r in out["logs"][1:]))

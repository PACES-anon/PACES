"""Deadline and queue-installation regressions for the deterministic physics replay."""

from unittest import TestCase
from .plant import cases
from .run import episode, TICKS, PERIOD


class ScheduleTests(TestCase):
    def test_busy_and_late_releases_do_not_replace_the_queue(self):
        case = cases()[0]
        slots = TICKS // PERIOD
        rows = [
            dict(
                slot=0,
                elapsed_ns=50_000_000,
                latency_ms=50.0,
                status="accepted",
                delivered=True,
                install_tick=10,
                horizon=1,
                thrusts=[9.81],
                states=[[case.z0, case.v0], [case.z0 + 0.15 * case.v0, case.v0]],
                solved_lps=1,
            ),
            dict(
                slot=1,
                elapsed_ns=151_000_000,
                latency_ms=151.0,
                status="late",
                delivered=False,
                horizon=1,
                thrusts=[9.81],
                states=[[1.5, 0], [1.5, 0]],
                solved_lps=1,
            ),
            dict(
                slot=2, latency_ms=None, solved_lps=None, status="busy", delivered=False
            ),
        ]
        for slot in range(3, slots):
            rows.append(
                dict(
                    slot=slot,
                    elapsed_ns=50_000_001,
                    latency_ms=50.000001,
                    status="late",
                    delivered=False,
                    horizon=1,
                    thrusts=[9.81],
                    states=[[1.5, 0], [1.5, 0]],
                    solved_lps=1,
                )
            )
        out = episode(case, "atcs", 50, "test", archive={"logs": rows})
        self.assertEqual(out["logs"][0]["install_tick"], 10)
        self.assertEqual(out["logs"][1]["status"], "late")
        self.assertEqual(out["logs"][2]["status"], "busy")
        self.assertFalse(any(r["delivered"] for r in out["logs"][1:]))

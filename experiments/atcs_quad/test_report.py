"""Regression checks for deadline and event denominators in the simulation report."""

from unittest import TestCase

from .report import fixed_summary, stats


class ReportingTests(TestCase):
    def test_late_and_uninstallable_queues_are_not_credited(self):
        def log(status, latency, delivered=False):
            return {
                "status": status,
                "latency_ms": latency,
                "delivered": delivered,
                "solved_lps": None if latency is None else 1,
            }

        sample = {
            "terminal": "ground",
            "success": False,
            "steps": 100,
            "terminal_position_m": 0.5,
            "terminal_speed_mps": 0.7,
            "actuator_violations": {"raw": 2, "applied": 0, "actual": 1, "torque": 0},
            "logs": [
                log("accepted", 2.0, True),
                log("accepted", 3.0),
                log("busy", None),
                log("ended", 7.0),
                log("late", 63.0),
                log("failed", 4.0),
            ],
        }
        r = stats([sample], "altitude_hold", "primary", 50, "paces", 40)
        self.assertEqual(
            (r["elapsed_releases"], r["planned_releases"], r["submitted"], r["timed"]),
            (6, 40, 5, 5),
        )
        self.assertEqual(
            (r["on_time"], r["installed"], r["success"], r["ground"]), (2, 1, 0, 1)
        )
        self.assertEqual((r["raw_events"], r["actual_events"]), (2, 1))
        self.assertAlmostEqual(r["on_time_rate"], 2 / 6)
        self.assertAlmostEqual(r["installed_planned_rate"], 1 / 40)
        self.assertAlmostEqual(r["p95_ms"], 51.8)

    def test_fixed_input_mismatch_is_retained(self):
        def record(task, match):
            return dict(
                task=task,
                match=match,
                objective_error=0.1 if not match else 0.0,
                control_error=0.2 if not match else 0.0,
                atcs_lps=10,
                paces_lps=4,
                exhaustive_lps=12,
            )

        r = fixed_summary(
            [record("altitude_hold", True), record("moving_capture", False)]
        )
        self.assertEqual((r["all"]["match"], r["all"]["decisions"]), (1, 2))
        self.assertEqual(r["all"]["max_control_error"], 0.2)

    def test_reversed_complete_pairs_and_release_state_are_checked(self):
        from itertools import product
        from .report import audit, METHODS, SIGNALS, TASKS

        cfg = dict(
            source="desktop_simulation",
            tasks=list(TASKS),
            methods=list(METHODS),
            budgets_ms=[50, 100],
            duration_s=0.15,
            period_s=0.15,
            cases=[dict(case_id=t, task=t, seed=5) for t in TASKS],
        )
        episodes = [
            dict(
                case_id=t,
                task=t,
                seed=5,
                method=m,
                budget_ms=b,
                order=o,
                terminal="finished",
                success=True,
                steps=30,
                terminal_position_m=0.0,
                terminal_speed_mps=0.0,
                actuator_violations=dict.fromkeys(SIGNALS, 0),
                logs=[
                    dict(
                        slot=0,
                        status="accepted",
                        delivered=True,
                        latency_ms=2.0,
                        solved_lps=1,
                    )
                ],
            )
            for t, m, b, o in product(TASKS, METHODS, (50, 100), ("primary", "reverse"))
        ]
        episodes = [e for e in episodes if e["order"] == "primary"] + [
            e for e in reversed(episodes) if e["order"] == "reverse"
        ]
        self.assertEqual(audit(cfg, episodes), 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            audit(cfg, episodes[:-1])
        episodes[0]["logs"][0].update(status="late", latency_ms=60.0)
        with self.assertRaisesRegex(ValueError, "installed"):
            audit(cfg, episodes)

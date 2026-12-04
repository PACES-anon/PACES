"""Synthetic checks for tuning provenance and failure-inclusive aggregation."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from .design import build_design, cases, schedule
from .report import select_horizon, summarize, write_report


def episode(case, *, phase="development", horizon=3):
    return {name: case[name] for name in ("case_id", "split", "stratum", "distance",
                                         "side", "speed_mps")} | dict(
        phase=phase, order="primary", budget_ms=0 if phase != "measured" else 50,
        method="fixed", horizon=horizon, success=True, completed=True,
        settled_s=4.0, restricted_settle_s=4.0, execution_cost=10.0,
        physics_failure=None, scheduled_releases=40,
        plans=[dict(cycle=i, status="on_time", wall_ns=1_000_000, cpu_ns=800_000)
               for i in range(40)],
        ending=dict(position_m=.01, heading_rad=.02, speed_mps=.01, yaw_rate_radps=.01),
        applied_command_excess=0., max_wheel_speed_excess=0.,
        max_wheel_acceleration_excess=0.,
    )


def development():
    design = build_design()
    originals = {row["case_id"]: row for row in cases(design, "development")}
    rows = [episode(originals[job["case_id"]], horizon=job["horizon"])
            for job in schedule(design, "development")]
    return design, rows


class SelectionTests(unittest.TestCase):
    def test_complete_grid_and_smaller_horizon_tie(self):
        design, rows = development()
        result = select_horizon(rows, design)
        self.assertEqual(result["selected_horizon"], 3)
        self.assertEqual(len(result["frontier"]), 58)
        self.assertEqual(result["development_episodes"], 1392)
        self.assertFalse(result["latency_used"])
        json.dumps(result, allow_nan=False)

    def test_selection_uses_success_then_settlement_then_cost(self):
        design, rows = development()
        for row in rows:
            if row["horizon"] in (20, 30):
                row["settled_s"] = row["restricted_settle_s"] = 3.
            if row["horizon"] == 30:
                row["execution_cost"] = 9.
        self.assertEqual(select_horizon(rows, design)["selected_horizon"], 30)
        failure = next(row for row in rows if row["horizon"] == 30)
        failure.update(success=False, settled_s=None, restricted_settle_s=8.)
        self.assertEqual(select_horizon(rows, design)["selected_horizon"], 20)

    def test_latency_is_not_read_by_selection(self):
        design, rows = development()
        before = select_horizon(rows, design)
        for row in rows:
            row["plans"] = "unread latency fixture"
            row["latency_p95_ms"] = object()
        self.assertEqual(select_horizon(rows, design), before)

    def test_missing_duplicate_test_leakage_and_phase_rejected(self):
        design, rows = development()
        with self.assertRaises(ValueError):
            select_horizon(rows[:-1], design)
        duplicate = rows[:-1] + [deepcopy(rows[0])]
        with self.assertRaises(ValueError):
            select_horizon(duplicate, design)
        original = deepcopy(rows[0])
        rows[0]["case_id"] = cases(design, "test")[0]["case_id"]
        with self.assertRaises(ValueError):
            select_horizon(rows, design)
        rows[0] = original
        rows[0]["phase"] = "measured"
        with self.assertRaises(ValueError):
            select_horizon(rows, design)

    def test_incomplete_cost_penalty_is_json_safe_and_affects_ranking(self):
        design, rows = development()
        for row in rows:
            # Give every horizon the same one failure, so cost is the deciding
            # term between a complete miss and a truncated physical failure.
            if row["case_id"] == rows[0]["case_id"]:
                row.update(success=False, settled_s=None, restricted_settle_s=8.)
        first = next(row for row in rows if row["horizon"] == 3)
        first.update(success=False, completed=False, settled_s=None,
                     restricted_settle_s=8., execution_cost=0., physics_failure="fixture")
        result = select_horizon(rows, design)
        self.assertEqual(result["selected_horizon"], 4)
        low = result["frontier"][0]
        self.assertIsNone(low["mean_execution_cost"])
        self.assertTrue(low["execution_cost_penalized"])
        self.assertEqual(low["incomplete"], 1)
        json.dumps(result, allow_nan=False)


class ReportingTests(unittest.TestCase):
    def test_errors_late_tails_and_unreleased_remain_in_denominators(self):
        design = build_design()
        case = cases(design, "test")[0]
        row = episode(case, phase="measured")
        row.update(success=False, completed=False, settled_s=None,
                   restricted_settle_s=8., physics_failure="synthetic failure")
        row["plans"] = [
            dict(cycle=0, status="on_time", wall_ns=1_000_000, cpu_ns=500_000),
            dict(cycle=1, status="late", wall_ns=100_000_000, cpu_ns=90_000_000),
            dict(cycle=2, status="error", wall_ns=200_000_000, cpu_ns=180_000_000),
            dict(cycle=3, status="busy"),
        ]
        result = summarize([row])
        group = result["groups"][0]
        self.assertEqual(group["attempted_requests"], 3)
        self.assertEqual(group["scheduled_releases"], 40)
        self.assertEqual(group["useful_deliveries"], 1)
        self.assertEqual(group["effective_delivery_rate"], 1/40)
        self.assertEqual(group["unreleased"], 36)
        self.assertEqual((group["late"], group["error"], group["busy"]), (1, 1, 1))
        self.assertAlmostEqual(group["latency_p95_ms"], 190.)
        self.assertEqual(group["latency_max_ms"], 200.)
        self.assertIsNone(group["mean_execution_cost"])
        self.assertTrue(group["execution_cost_penalized"])
        self.assertEqual(result["per_episode"][0]["physics_failure"], "synthetic failure")
        self.assertTrue(result["per_episode"][0]["endpoint_censored"])

    def test_full_paces_fixed_remain_separate_and_no_survivor_filter(self):
        original = episode(cases(build_design(), "test")[0], phase="measured")
        rows = []
        for method in ("full", "paces", "fixed"):
            row = deepcopy(original)
            row.update(method=method, horizon=3 if method == "fixed" else None)
            rows.append(row)
        rows[1].update(success=False, settled_s=None, restricted_settle_s=8.)
        result = summarize(rows)
        self.assertEqual(len(result["groups"]), 3)
        self.assertEqual(len(result["per_episode"]), 3)
        paces = next(row for row in result["groups"] if row["method"] == "paces")
        self.assertEqual(paces["successes"], 0)
        self.assertEqual(paces["mean_restricted_settle_s"], 8.)
        self.assertEqual(paces["scheduled_releases"], 40)
        self.assertEqual(len(result["stratified"]), 12)

    def test_duplicate_episode_and_bad_timing_rejected(self):
        row = episode(cases(build_design(), "test")[0], phase="measured")
        with self.assertRaises(ValueError):
            summarize([row, row])
        row["plans"][0]["wall_ns"] = float("nan")
        with self.assertRaises(ValueError):
            summarize([row])

    def test_missing_failure_endpoint_is_explicit_and_json_exports_are_finite(self):
        row = episode(cases(build_design(), "test")[0], phase="measured")
        row.update(success=False, completed=False, settled_s=None,
                   restricted_settle_s=8., physics_failure="no finite terminal state")
        row["ending"]["position_m"] = None
        with tempfile.TemporaryDirectory() as directory:
            result = write_report([row], directory)
            group = result["groups"][0]
            self.assertEqual(group["observed_position_m_count"], 0)
            self.assertIsNone(group["mean_position_m"])
            for filename in ("summary.csv", "per_episode.csv", "stratified.csv", "report.json"):
                self.assertTrue((Path(directory)/filename).is_file())
            json.dumps(json.loads((Path(directory)/"report.json").read_text()), allow_nan=False)


if __name__ == "__main__":
    unittest.main()

"""Synthetic, disposable checks for post-hoc Scout task statistics."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from figure_source.publication import scout_fixed_task_analysis as analysis


def cohort():
    return [dict(phase="immediate", order="primary", budget_ms=0, method=method,
        case_id=f"synthetic-{index:02d}", stratum=f"stratum-{index//4:02d}",
        distance="near" if index < 24 else "far", side="left", speed_mps=0.,
        completed=True, execution_cost_penalized=False, success=True,
        restricted_settle_s=3. if method == "paces" else 4.,
        execution_cost=1.8 if method == "paces" else 2.)
        for method in analysis.publication.METHODS for index in range(48)]


def registered_cases():
    return {row["case_id"]: {key:row[key] for key in
            ("case_id", "stratum", "distance", "side", "speed_mps")}
            for row in cohort() if row["method"] == "full"}


class TaskAnalysisTests(unittest.TestCase):
    def test_known_constant_contrast_and_deterministic_bootstrap(self):
        first = analysis.paired_group(cohort(), "immediate", "primary", 0, registered_cases())
        second = analysis.paired_group(cohort(), "immediate", "primary", 0, registered_cases())
        self.assertEqual(first, second)
        settle = first["metrics"]["restricted_settle_s"]
        cost = first["metrics"]["execution_cost"]
        self.assertEqual(settle["posthoc_95_percentile_ci_delta"], [-1., -1.])
        self.assertEqual(settle["mean_ratio_percent"], -25.)
        self.assertAlmostEqual(cost["mean_ratio_percent"], -10.)
        self.assertEqual(cost["paces_better"], 48)
        self.assertEqual(cost["strata_better"], 12)
        self.assertEqual([row["starts"] for row in cost["distance_groups"]], [24, 24])

    def test_duplicate_missing_and_uneven_cohorts_are_rejected(self):
        for kind in ("duplicate", "missing", "uneven", "stratum", "factor"):
            rows = cohort()
            if kind == "duplicate":
                rows[1] = deepcopy(rows[0])
            elif kind == "missing":
                rows.pop()
            elif kind == "uneven":
                for row in rows:
                    if row["case_id"] == "synthetic-00": row["stratum"] = "stratum-01"
            elif kind == "stratum":
                rows[0]["stratum"] = "mismatch"
            else:
                rows[0]["distance"] = "changed"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                analysis.paired_group(rows, "immediate", "primary", 0, registered_cases())

    def test_terminal_speed_can_differ_and_initial_speed_comes_from_design(self):
        rows, initial = cohort(), registered_cases()
        for row in rows:
            row["speed_mps"] = {"full":.1, "paces":.025, "fixed":.06}[row["method"]]
        for case in initial.values():
            case["speed_mps"] = .4
        result = analysis.paired_group(rows, "immediate", "primary", 0, initial)
        self.assertEqual(result["initial_speed_counts"], [dict(initial_speed_mps=.4, starts=48)])
        self.assertEqual(result["metrics"]["restricted_settle_s"]["mean_ratio_percent"], -25.)
        self.assertTrue(all(row["initial_speed_mps"] == .4
                            for row in result["metrics"]["execution_cost"]["stratified"]))
        initial.pop("synthetic-00")
        with self.assertRaisesRegex(ValueError, "registered design"):
            analysis.paired_group(rows, "immediate", "primary", 0, initial)

    def test_partial_execution_is_rejected_but_completed_failures_remain(self):
        rows = cohort()
        rows[0]["completed"] = False
        with self.assertRaisesRegex(ValueError, "complete execution"):
            analysis.paired_group(rows, "immediate", "primary", 0, registered_cases())
        rows = cohort()
        victim = next(row for row in rows if row["method"] == "paces")
        victim.update(success=False, restricted_settle_s=8.)
        result = analysis.paired_group(rows, "immediate", "primary", 0, registered_cases())
        self.assertEqual(result["paces_successes"], 47)
        self.assertEqual(result["metrics"]["restricted_settle_s"]["paces_worse"], 1)
        victim["execution_cost_penalized"] = True
        with self.assertRaisesRegex(ValueError, "partial costs"):
            analysis.paired_group(rows, "immediate", "primary", 0, registered_cases())

    def test_zero_reference_cost_has_no_invented_percentage(self):
        rows = cohort()
        for row in rows:
            row["execution_cost"] = 0.
        cost = analysis.paired_group(rows, "immediate", "primary", 0, registered_cases())["metrics"]["execution_cost"]
        self.assertIsNone(cost["mean_ratio_percent"])
        self.assertIsNone(cost["posthoc_95_percentile_ci_percent"])
        self.assertEqual(cost["tied"], 48)

    def test_both_archive_gates_precede_output_creation(self):
        with TemporaryDirectory(prefix="paces-synthetic-task-") as directory:
            study, out = Path(directory)/"study", Path(directory)/"out"
            # A returned first phase is not enough to admit the analysis.
            with patch.object(analysis.publication, "load_phase",
                              side_effect=[None, ValueError("second phase rejected")]) as load:
                with self.assertRaisesRegex(ValueError, "second phase rejected"):
                    analysis.publish(study, out)
            self.assertEqual([call.args[1] for call in load.call_args_list], ["immediate", "measured"])
            self.assertFalse(out.exists())

    def test_tradeoff_cells_keep_all_groups_and_read_horizon_from_metadata(self):
        paired = []
        for order, budget in analysis.publication.GROUPS:
            rows = cohort()
            for row in rows:
                row.update(phase="measured", order=order, budget_ms=budget)
            paired.append(analysis.paired_group(rows, "measured", order, budget, registered_cases()))
        output = dict(paired=paired, phases={phase:dict(selected_horizon=27)
                      for phase in ("immediate", "measured")})
        selected, points = analysis.tradeoff_points(output)
        self.assertEqual(selected, 27)
        self.assertEqual(len(points["execution_cost"]), 4)
        # Adverse averages remain displayable, rather than being suppressed.
        cell = output["paired"][0]["metrics"]["execution_cost"]
        cell.update(mean_ratio_percent=2., posthoc_95_percentile_ci_percent=[1., 3.])
        self.assertEqual(analysis.tradeoff_points(output)[1]["execution_cost"][0]["estimate"], 2.)
        for kind in ("missing", "duplicate", "horizon", "nonfinite", "undefined"):
            bad = deepcopy(output)
            if kind == "missing": bad["paired"].pop()
            elif kind == "duplicate": bad["paired"][-1] = deepcopy(bad["paired"][0])
            elif kind == "horizon": bad["phases"]["immediate"]["selected_horizon"] = 12
            elif kind == "nonfinite":
                bad["paired"][0]["metrics"]["execution_cost"]["mean_ratio_percent"] = float("nan")
            else:
                bad["paired"][0]["metrics"]["execution_cost"]["posthoc_95_percentile_ci_percent"] = None
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                analysis.tradeoff_points(bad)


if __name__ == "__main__":
    unittest.main()

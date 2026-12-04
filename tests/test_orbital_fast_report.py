"""Scientific reporting preserves the old audit's totals and all LP overhead."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments.orbital_fast.report import (
    DISPATCH_METHODS,
    aggregate,
    dispatch_records,
    lp_counts,
    raw_diagnosis,
    raw_input_events,
    read,
    validate,
)
from experiments.orbital_fast.run import schedule

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_original_archive_strict_success_and_terminal_cone_counts(self):
        rows = read(ROOT / "experiments/atcs_orbital/data/immediate")
        self.assertFalse(validate(rows, immediate=True, allow_partial=True)["complete"])
        summary = {r["method"]: r for r in aggregate(rows)}
        for method, expected_lps in (("legacy_atcs", 2005), ("legacy_screen", 1281)):
            row = summary[method]
            self.assertEqual(
                (row["episodes"], row["completed"], row["success"]), (12, 12, 10)
            )
            self.assertEqual(row["terminal_cone_violating_episodes"], 2)
            self.assertEqual(row["nonterminal_cone_violating_samples"], 0)
            self.assertEqual(
                (row["candidate_lps"], row["auxiliary_lps"], row["canonical_lps"]),
                (expected_lps, 0, 0),
            )
            self.assertEqual((row["submitted"], row["installed"]), (121, 121))

    def test_certificate_and_canonical_overhead_are_not_dropped(self):
        row = {
            "solved_lps": 6,
            "diagnostics": {"candidate_lps": 3, "auxiliary_lps": 2, "canonical_lps": 1},
        }
        self.assertEqual(lp_counts(row), (3, 2, 1))
        with self.assertRaises(ValueError):
            lp_counts(dict(row, solved_lps=3))

    def test_raw_overrun_is_counted_even_when_small(self):
        row = {
            "raw_segments": [[0.015, 11.685, 1.001, -0.95, 0.0]],
            "input_violating_segments": 1,
            "peak_input_violation": 0.001,
        }
        duration, peak = raw_input_events(row)
        self.assertEqual(duration, 11.685)
        self.assertAlmostEqual(peak, 0.001)
        with self.assertRaises(ValueError):
            raw_input_events(dict(row, input_violating_segments=0))
        self.assertEqual(
            raw_input_events(
                dict(row, raw_segments=[], input_violating_segments=0,
                     peak_input_violation=0)
            ),
            (0.0, 0.0),
        )

    def test_completion_is_not_mislabeled_as_strict_success(self):
        rows = read(ROOT / "experiments/atcs_orbital/data/immediate")
        failed = next(r for r in rows if r["terminal"] == "completed" and not r["success"])
        failed["success"] = True
        with self.assertRaisesRegex(ValueError, "strict success"):
            validate(rows, immediate=True, allow_partial=True)

    def test_dispatch_has_separate_192_episode_coverage_and_declared_policy(self):
        # Schema-only records exercise coverage, not experimental outcomes.
        rows = [
            {
                "case_id": c.case_id, "cohort": c.cohort, "seed": c.seed,
                "method": method, "budget_ms": budget, "order": order,
                "immediate": False, "terminal": "search_limit", "success": False,
                "terminal_set_member": False, "state_violating_samples": 0,
                "input_violating_segments": 0, "logs": [],
            }
            for order, c, method, budget in schedule(methods=DISPATCH_METHODS)
        ]
        self.assertEqual(validate(rows, methods=DISPATCH_METHODS)["episodes"], 192)
        with self.assertRaisesRegex(ValueError, "192/384"):
            validate(rows)
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            protocol = {"methods": list(DISPATCH_METHODS)}
            (folder / "protocol.json").write_text(json.dumps(protocol))
            with self.assertRaisesRegex(ValueError, "fresh_nominal"):
                dispatch_records(folder)
            protocol["execution_policy"] = "fresh_nominal"
            (folder / "protocol.json").write_text(json.dumps(protocol))
            (folder / "episodes.jsonl.gz").write_bytes(b"schema-test")
            with patch("experiments.orbital_fast.report.read", return_value=rows):
                _, coverage = dispatch_records(folder)
            self.assertTrue(coverage["complete"])
            self.assertEqual(coverage["expected_episodes"], 192)
            self.assertIn("not an independent holdout", coverage["scope"])

    def test_raw_feedback_reconstruction_matches_original_archive(self):
        rows = read(ROOT / "experiments/atcs_orbital/data/immediate")
        self.assertEqual(raw_diagnosis(rows), [])
        rows[0]["raw_segments"][0][-1] += 0.01
        with self.assertRaisesRegex(ValueError, "feedback reconstruction"):
            raw_diagnosis(rows)


if __name__ == "__main__":
    unittest.main()

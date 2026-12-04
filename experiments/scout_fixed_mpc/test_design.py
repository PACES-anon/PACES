"""Check cohort independence, complete tuning, and counterbalanced scheduling."""

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
from unittest import TestCase

from . import design


class DesignTests(TestCase):
    def setUp(self):
        self.frozen = design.build_design()
        self.selection = {"selected_horizon": 27}

    def test_disjoint_balanced_unfiltered_cohorts(self):
        groups = {split: design.cases(self.frozen, split) for split in design.SPLITS}
        self.assertEqual([len(groups[s]) for s in design.SPLITS], [24, 48])
        for split, repetitions in (("development", 2), ("test", 4)):
            counts = Counter(row["stratum"] for row in groups[split])
            self.assertEqual(len(counts), 12)
            self.assertEqual(set(counts.values()), {repetitions})
        all_rows = groups["development"] + groups["test"]
        self.assertEqual(len({row["case_id"] for row in all_rows}), 72)
        self.assertEqual(len({row["seed"] for row in all_rows}), 72)
        self.assertFalse(self.frozen["generator"]["feasibility_or_outcome_filter"])
        self.assertFalse(self.frozen["tuning"]["test_outcomes_used"])

    def test_distance_turn_and_nonzero_speed_conditions(self):
        for row in self.frozen["cases"]:
            x, y, yaw = row["pose"]
            lo, hi = design.DISTANCES[row["distance"]]
            self.assertLessEqual(lo, -x)
            self.assertLessEqual(-x, hi)
            turn = math.remainder(math.atan2(-y, -x) - yaw, 2 * math.pi)
            self.assertEqual(turn > 0, row["side"] == "left")
            self.assertEqual(row["wheel_speeds_mps"], [row["speed_mps"]] * 2)
        self.assertEqual({r["speed_mps"] for r in self.frozen["cases"]}, {0.0, 0.2, 0.4})

    def test_file_is_immutable_and_checks_all_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "design.json"
            design.write_design(path)
            self.assertEqual(design.load_design(path), self.frozen)
            with self.assertRaises(FileExistsError):
                design.write_design(path)
            for mutate in (lambda d: d["cases"][0]["pose"].__setitem__(0, -0.1),
                           lambda d: d.__setitem__("schema", True),
                           lambda d: d["horizon_grid"].pop()):
                changed = deepcopy(self.frozen)
                mutate(changed)
                path.write_text(json.dumps(changed))
                with self.assertRaises(ValueError):
                    design.load_design(path)

    def test_case_copies_cannot_modify_frozen_inputs(self):
        rows = design.cases(self.frozen, "test")
        rows[0]["pose"][0] = 999.0
        self.assertEqual(self.frozen, design.build_design())

    def test_every_development_start_uses_complete_horizon_grid(self):
        rows = design.schedule(self.frozen, "development")
        self.assertEqual(len(rows), 1392)
        per_case = {}
        for row in rows:
            per_case.setdefault(row["case_id"], []).append(row["horizon"])
            self.assertEqual((row["method"], row["budget_ms"], row["order"]), ("fixed", 0, "primary"))
        self.assertEqual(len(per_case), 24)
        for horizons in per_case.values():
            self.assertEqual(sorted(horizons), list(range(3, 61)))

    def test_full_measurement_census_and_reverse_order(self):
        rows = design.schedule(self.frozen, "measured", self.selection)
        self.assertEqual(len(rows), 576)
        primary = design.schedule(self.frozen, "measured", self.selection, "primary")
        reverse = design.schedule(self.frozen, "measured", self.selection, "reverse")
        self.assertEqual(rows, primary + reverse)
        self.assertEqual(reverse, [row | {"order": "reverse"} for row in reversed(primary)])
        keys = [(r["case_id"], r["method"], r["budget_ms"], r["order"]) for r in rows]
        self.assertEqual(len(set(keys)), len(keys))
        for row in rows:
            self.assertEqual(row["horizon"], 27 if row["method"] == "fixed" else None)

    def test_method_positions_are_balanced_per_budget(self):
        primary = design.schedule(self.frozen, "measured", self.selection, "primary")
        positions = Counter()
        for offset in range(0, len(primary), 3):
            triplet = primary[offset:offset + 3]
            self.assertEqual(len({(r["case_id"], r["budget_ms"]) for r in triplet}), 1)
            for position, row in enumerate(triplet):
                positions[row["budget_ms"], position, row["method"]] += 1
        self.assertEqual(len(positions), 18)
        self.assertEqual(set(positions.values()), {16})

    def test_immediate_is_separate_zero_delay_diagnostic(self):
        rows = design.schedule(self.frozen, "immediate", self.selection)
        self.assertEqual(len(rows), 144)
        self.assertEqual({r["budget_ms"] for r in rows}, {0})
        self.assertEqual({r["order"] for r in rows}, {"primary"})

    def test_invalid_selection_and_phase_fail_before_scheduling(self):
        for selection in (None, 27, {}, {"selected_horizon": True},
                          {"selected_horizon": 2}, {"selected_horizon": 61}):
            with self.assertRaises(ValueError):
                design.schedule(self.frozen, "measured", selection)
        with self.assertRaises(ValueError):
            design.schedule(self.frozen, "development", self.selection)
        with self.assertRaises(ValueError):
            design.schedule(self.frozen, "immediate", self.selection, "reverse")
        with self.assertRaises(ValueError):
            design.schedule(self.frozen, "unknown", self.selection)

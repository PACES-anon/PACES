"""Tests of experimental balance, cohort coverage and rejection boundaries."""
from collections import Counter
from itertools import permutations
import unittest
from unittest.mock import patch

from . import replay


class ReplayProtocolTests(unittest.TestCase):
    def test_each_fixture_balances_positions_and_directed_carryover(self):
        for fixture in range(144):
            groups = [order for _, i, order in replay.schedule() if i == fixture]
            self.assertEqual(len(groups), 8)
            for position in range(4):
                self.assertEqual(Counter(row[position] for row in groups), Counter({a: 2 for a in replay.ARMS}))
            neighbors = Counter(pair for row in groups for pair in zip(row, row[1:]))
            self.assertEqual(neighbors, Counter({p: 2 for p in permutations(replay.ARMS, 2)}))

    def test_full_census_and_alternating_order(self):
        rows = list(replay.schedule())
        self.assertEqual(len(rows), 1152)
        self.assertEqual(len({(p, i) for p, i, _ in rows}), 1152)
        for p in range(8):
            expected = list(range(144)) if p % 2 == 0 else list(reversed(range(144)))
            self.assertEqual([i for phase, i, _ in rows if phase == p], expected)

    def test_smoke_covers_first_and_both_restored_cycles(self):
        samples, _, _ = replay.baseline.archive()
        selected = replay.fixture_indices(samples, smoke=True)
        self.assertEqual(Counter(samples[i]["cycle"] for i in selected), {0: 3, 7: 3, 19: 3})
        rows = list(replay.schedule(selected, smoke=True))
        self.assertEqual(len(rows), 9)
        self.assertEqual({p for p, _, _ in rows}, {0})
        self.assertEqual(replay.fixture_indices(samples), list(range(144)))

    def test_smoke_rejects_missing_history_stratum(self):
        samples, _, _ = replay.baseline.archive()
        with self.assertRaises(ValueError):
            replay.fixture_indices([s for s in samples if s["cycle"] != 19], smoke=True)

    def test_variant_is_explicit_and_smoke_separate(self):
        with self.assertRaises(ValueError):
            replay.policy("unchecked")
        self.assertEqual(replay.policy("proposal_only")["passes"], 8)
        self.assertEqual(replay.policy("proposal_only", True)["passes"], 1)
        for old_variant in ("interval", "proposal"):
            with self.assertRaises(ValueError):
                replay.policy(old_variant)

    def test_candidate_failure_cannot_be_masked_by_reference_success(self):
        outputs = {a: {"identity": a} for a in replay.ARMS}
        checked = []

        def original_checks(mapped, sample, config):
            checked.append(mapped)
            checks = {a + "_valid_return": True for a in replay.baseline.ARMS}
            checks["strict_certificate"] = mapped["paces"] is outputs["paces"]
            return {"checks": checks, "passed": all(checks.values())}

        with patch.object(replay.baseline, "inspect_pair", side_effect=original_checks), \
             patch("experiments.certificate_closed_loop.audit.compare", return_value={"bitwise": False}):
            result = replay.inspect_group(outputs, {}, {})
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["candidate_strict_certificate"])
        self.assertFalse(result["checks"]["old_optimized_complete_bitwise_identity"])
        self.assertIs(checked[1]["paces"], outputs["optimized"])
        self.assertIs(checked[1]["fixed_refined"], outputs["fixed_refined"])


if __name__ == "__main__":
    unittest.main()

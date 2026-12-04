"""Regression checks for the layout crossover schedule and capacity-miss attribution."""
from collections import Counter
import unittest

from experiments.piper_hold_tail import confirm


class HoldTailConfirmationTest(unittest.TestCase):
    def test_each_budget_has_balanced_layout_and_planner_orders(self):
        blocks = confirm.campaign(6)
        for budget in confirm.loop.BUDGETS_MS:
            selected = [b for b in blocks if b["budget_ms"] == budget]
            self.assertEqual(len(selected), 12)
            self.assertEqual(Counter(b["storage"] for b in selected[::2]), {"array": 3, "legacy": 3})
        for slot in range(400):
            self.assertEqual(len({confirm.previous.order(r, slot) for r in range(1, 7)}), 6)
        with self.assertRaises(ValueError):
            confirm.campaign(7)

    def test_two_missed_slots_have_one_owner_across_the_phase_boundary(self):
        def launch(tick, ms):
            return dict(tick=tick, status="installed", latency_ns=int(ms*1e6), certificate_ns=12000,
                        candidate_solves=1)
        recs = [launch(2990, 44.1), dict(tick=3000, status="busy"), dict(tick=3010, status="busy"),
                launch(3020, 1)]
        report = confirm.tails(recs)
        self.assertEqual([e["owner_tick"] for e in report["busy_events"]], [2990,2990])
        self.assertEqual(report["longest_motion"]["tick"], 2990)
        self.assertEqual(report["longest_hold"]["tick"], 3020)
        with self.assertRaises(ValueError):
            confirm.tails([launch(2990, 20), dict(tick=3000, status="busy")])


if __name__ == "__main__":
    unittest.main()

"""Screening study controls, queue ages and first-install metrics."""

from collections import Counter
import unittest

from . import loop


class TimingArchiveTests(unittest.TestCase):
    def test_order_covers_every_start_budget_method_without_duplicates(self):
        rows = list(loop.orders())
        self.assertEqual(len(rows), len(set(rows)))
        self.assertEqual(len(rows), 144)
        for cohort, seeds in loop.COHORTS.items():
            entries = [(s,b,m) for c,s,b,m in rows if c == cohort]
            expected = {(s,b,m) for s in seeds for b in (50,100) for m in loop.METHODS}
            self.assertEqual(set(entries), expected)
            for budget in (50,100):
                order = [m for _,b,m in entries if b == budget]
                for method in loop.METHODS:
                    counts = Counter(i%3 for i,m in enumerate(order) if m==method)
                    self.assertLessEqual(max(counts.values())-min(counts.values()), 1)

    def test_queue_age_and_expiry_follow_observation_time(self):
        # Request at 200ms installs 20ms later; its single slot expires at 300ms.
        plans = [{"cycle":0,"status":"late","T":3},
                 {"cycle":1,"status":"on_time","T":1,"installed_tick":110},
                 {"cycle":2,"status":"on_time","T":3,"installed_tick":204},
                 {"cycle":3,"status":"busy"}]
        rows = list(loop.queue_metadata(plans, 2_000_000))
        self.assertIsNone(rows[0]["previous_source_cycle"])
        self.assertEqual(rows[1]["installed_age_ms"], 20.)
        self.assertEqual(rows[2]["previous_source_cycle"], 1)
        self.assertFalse(rows[2]["previous_queue_active"])
        self.assertEqual(rows[3]["previous_age_ms"], 200.)
        self.assertTrue(rows[3]["previous_queue_active"])
        self.assertEqual(rows[2]["installed_age_ms"], 8.)


if __name__ == "__main__":
    unittest.main()

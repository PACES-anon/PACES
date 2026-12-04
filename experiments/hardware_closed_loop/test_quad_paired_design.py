"""Check trial identity and balance independently of the schedule generator."""

from collections import Counter
import unittest

from . import quad_paired_design as design


class PairedDesignTest(unittest.TestCase):
    def test_schedule_and_independent_starts(self):
        data = design.registration()
        states = {s["start_id"]: s for s in data["starts"]}
        self.assertEqual(len(states), 24)
        self.assertEqual(len({tuple(s["state"]) for s in states.values()}), 24)
        self.assertEqual(len({s["seed"] for s in states.values()}), 24)
        rows = data["episodes"]
        self.assertEqual([r["order"] for r in rows], list(range(96)))
        self.assertEqual(len({r["episode_id"] for r in rows}), 96)
        first = rows[::2]
        self.assertEqual(len({r["pair_id"] for r in first}), 48)
        counts = Counter((r["family"], r["deadline_ms"], r["queue_timing"]) for r in first)
        self.assertEqual(counts, {(f, d, t): 6 for f in design.FAMILIES
                                  for d in design.DEADLINES for t in design.TIMINGS})
        self.assertEqual(Counter((r["start_id"], r["deadline_ms"]) for r in first),
                         {(s, d): 1 for s in states for d in design.DEADLINES})
        for a, b in zip(first, rows[1::2]):
            self.assertEqual((a["start_id"], a["pair_id"], a["deadline_ms"]),
                             (b["start_id"], b["pair_id"], b["deadline_ms"]))
            self.assertEqual((a["within_pair"], b["within_pair"]), (0, 1))
            self.assertEqual({a["queue_timing"], b["queue_timing"]}, set(design.TIMINGS))
        for i in range(12):
            block = rows[8*i:8*i+8]
            self.assertEqual({r["block"] for r in block}, {i})
            self.assertEqual(len({(r["family"], r["deadline_ms"]) for r in block}), 4)

    def test_changed_input_is_not_registered(self):
        data = design.registration()
        data["starts"][0]["state"][0] += .001
        with self.assertRaises(ValueError):
            design.validate(data)


if __name__ == "__main__":
    unittest.main()

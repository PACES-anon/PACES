import json
import unittest

from experiments.piper_proposal_gate import closed_loop as experiment


class EquivalenceTest(unittest.TestCase):
    def test_strict_margin_separates_direction_from_equivalence(self):
        classify = experiment.classify_interval
        self.assertEqual(classify((-9.9,9.9),10),"equivalent")
        self.assertEqual(classify((-10,5),10),"inconclusive")
        self.assertEqual(classify((-5,10),10),"inconclusive")
        self.assertEqual(classify((-12,-11),10),"faster_than_band")
        self.assertEqual(classify((11,12),10),"slower_than_band")

    def test_zero_match_rounds_are_retained_without_discarding_viable_draws(self):
        design = json.loads(experiment.DESIGN.read_text())
        # An empty first round followed by 71 rounds with paired 5 µs differences.
        empty = {m:[] for m in experiment.campaign.METHODS}
        block = dict(full=[100_000]*15,gated=[107_000]*15,optimized=[105_000]*15)
        groups = [empty] + [block] * 71
        result = experiment.matched_statistics(groups,design)
        self.assertEqual(result["matched_requests"],1065)
        self.assertEqual(result["nonempty_rounds"],71)
        self.assertEqual(result["paired_round_percentile_ci95_us"],[5.0,5.0])
        self.assertEqual(result["equivalence"],"equivalent")
        sparse = experiment.matched_statistics([block]*35 + [empty]*37,design)
        self.assertEqual(sparse["equivalence"],"inconclusive")
        self.assertIsNone(sparse["paired_round_percentile_ci95_us"])

    def test_unequal_pairs_and_missing_rounds_raise(self):
        design = dict(closed_loop_rounds_per_budget=2)
        bad = dict(full=[2], gated=[], optimized=[3])
        with self.assertRaises(ValueError):
            experiment.matched_statistics([bad,bad],design)
        with self.assertRaises(ValueError):
            experiment.matched_statistics([],design)

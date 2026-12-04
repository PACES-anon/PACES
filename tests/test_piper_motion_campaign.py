"""Balanced method order and round pairing in the PiPER motion experiment."""
from collections import Counter
import unittest

import numpy as np

from experiments.piper_motion_tail import closed_loop as campaign


class MotionCampaignTest(unittest.TestCase):
    def test_every_release_gets_each_order_twice(self):
        entries = campaign.schedule(12)
        self.assertEqual(len({row["directory"] for row in entries}), 72)
        for slot in range(400):
            observed = Counter(campaign.ORDERS[(r + slot) % 6] for r in range(12))
            self.assertEqual(set(observed), set(campaign.ORDERS))
            self.assertEqual(set(observed.values()), {2})
        with self.assertRaises(ValueError):
            campaign.schedule(5)

    def test_round_interval_resamples_the_two_methods_together(self):
        baseline = [np.asarray([2000, 4000]), np.asarray([550000, 750000])]
        logs = {"full": {"moving": baseline}, "optimized": {"moving": [a - 500 for a in baseline]}}
        result = campaign.round_interval(logs, "full", "moving")
        self.assertAlmostEqual(result["optimized_minus_comparator_us"], -0.5)
        np.testing.assert_allclose(result["paired_round_percentile_ci95_us"], [-0.5, -0.5])
        self.assertEqual(result["rounds_faster"], 2)

"""Frozen-order balance and reuse of the baseline Scout guidance."""
from collections import Counter
import gzip
import json
import unittest
from unittest.mock import patch

from . import closed_loop as loop
from .guidance import Guidance


class TurningStudyTests(unittest.TestCase):
    def test_guidance_failure_has_an_elapsed_time_and_no_requested_qp_input(self):
        class FailedGuidance:
            def __init__(self, *flags):
                pass

            def __call__(self, obs):
                raise ValueError("Failed before creating QP input")

        controller = loop.Recorder(None, FailedGuidance())
        obs = loop.np.zeros(5)
        result = loop.bench.measured_request(controller, None, obs, "screen", state_fn=controller.state)
        self.assertGreater(result["wall_ns"], 0)
        plans = [dict(result, status="error", observation=obs.tolist())]
        controller.attach(plans)
        self.assertNotIn("requested_x0", plans[0])
        with patch("experiments.scout_turn.guidance.Guidance", FailedGuidance):
            self.assertEqual(loop.audit_guidance({"mode":"arc", "plans":plans}), 0)

    def test_order_is_paired_disjoint_and_balanced_within_each_stratum(self):
        arms = list(loop.ARMS)
        groups = json.loads(loop.STARTS.read_text())
        held = list(loop.orders("heldout"))
        self.assertEqual(len(set(held)), 256)
        self.assertEqual(len(list(loop.orders("diagnostic"))), 24)
        self.assertTrue({x["seed"] for x in groups["heldout"]}.isdisjoint(
            x["seed"] for x in groups["diagnostic"]))
        for family in ("left", "right"):
            seeds = [x["seed"] for x in groups["heldout"] if x["family"] == family]
            self.assertEqual(len(seeds), 16)
            first = Counter()
            for seed in seeds:
                block = [(b, m) for s, b, m in held if s == seed]
                self.assertEqual(len(block), 8)
                self.assertEqual(set(block), {(b, m) for b in (50, 100) for m in arms})
                first[block[0][0]] += 1
            self.assertEqual(first, {50: 8, 100: 8})
            for budget in (50, 100):
                seqs = [[m for s, b, m in held if s == seed and b == budget] for seed in seeds]
                for pos in range(4):
                    self.assertEqual(Counter(seq[pos] for seq in seqs), dict.fromkeys(arms, 4))
                carry = Counter((a,b) for seq in seqs for a,b in zip(seq,seq[1:]))
                self.assertEqual(carry, {(a,b):4 for a in arms for b in arms if a != b})

    def test_baseline_on_every_archived_screened_observation(self):
        checked = 0
        with gzip.open(loop.PRIOR.parent / loop.bench.RAW, "rt") as stream:
            for row in map(json.loads, stream):
                if row["mode"] != "screen":
                    continue
                guidance = Guidance(*loop.ARMS["baseline"])
                for plan in row["plans"]:
                    obs = loop.np.asarray(plan["observation"])
                    loop.np.testing.assert_array_equal(guidance(obs), loop.bench.tracking_state(obs))
                    checked += 1
        self.assertEqual(checked, 1920)


if __name__ == "__main__":
    unittest.main()

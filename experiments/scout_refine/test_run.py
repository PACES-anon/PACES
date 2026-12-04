"""Check paired start/order balance and the measurement-to-replay interface."""
from collections import Counter
import json
import unittest

from . import run


class RefinementStudyTests(unittest.TestCase):
    def test_closed_loop_order_and_frozen_poses(self):
        starts = json.loads(run.STARTS.read_text())
        seeds = {s["seed"] for s in starts["heldout"]}
        self.assertEqual(seeds, {s for s in range(12100, 12164) if s % 4 in (1, 2)})
        self.assertEqual({s["seed"] for s in starts["diagnostic"]}, {11118, 11126})
        self.assertTrue(seeds.isdisjoint(s["seed"] for s in starts["diagnostic"]))
        orders = list(run.orders("heldout"))
        self.assertEqual(len(orders), 384)
        self.assertEqual(len(set(orders)), len(orders))
        self.assertEqual(len(list(run.orders("diagnostic"))), 24)
        for side in ("left", "right"):
            subset = [r["seed"] for r in starts["heldout"] if r["family"] == side]
            self.assertEqual(len(subset), 16)
            for b in run.BUDGETS:
                budget_positions, carries = Counter(), Counter()
                slots = [Counter() for _ in run.ARMS]
                for seed in subset:
                    group = [(budget, arm) for s, budget, arm in orders if s == seed]
                    budget_positions[list(dict.fromkeys(budget for budget, _ in group)).index(b)] += 1
                    seq = [m for budget, m in group if budget == b]
                    self.assertEqual(set(seq), set(run.ARMS))
                    carries.update(zip(seq, seq[1:]))
                    for count, m in zip(slots, seq, strict=True):
                        count[m] += 1
                self.assertEqual(sorted(budget_positions.values()), [5,5,6])
                self.assertTrue(all(c == dict.fromkeys(run.ARMS, 4) for c in slots))
                self.assertEqual(carries, {(a,b):4 for a in run.ARMS for b in run.ARMS if a != b})

    def test_guidance_replay_enforces_phase_and_unattempted_requests(self):
        obs = run.np.array([-.20, .035, .1, .2, .1])
        guidance = run.make_guidance("capture")
        state = guidance(obs)
        p = dict(status="on_time", requested_x0=state.tolist(), observation=obs,
                 phase=guidance.phase, wall_ns=1)
        row = dict(mode="capture", plans=[dict(status="busy"), p])
        self.assertEqual(run.audit_guidance(row), 1)
        p["phase"] = "mismatched"
        with self.assertRaises(ValueError):
            run.audit_guidance(row)
        row["plans"] = [dict(status="busy", requested_x0=state.tolist())]
        with self.assertRaises(ValueError):
            run.audit_guidance(row)

    def test_baseline_solver_and_guidance_are_shared_across_arms(self):
        obs = run.np.array([-.20, .035, .1, .2, .1])
        run.np.testing.assert_array_equal(run.make_guidance("capture")(obs), run.make_guidance("search")(obs))
        self.assertIs(type(run.make_search("guidance", run.prior.make_template())), run.prior.ScreenPrepared)

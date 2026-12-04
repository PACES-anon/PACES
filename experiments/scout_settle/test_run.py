"""Check seed/order allocation and ledger-to-guidance consistency."""
from collections import Counter
import unittest

from . import run


class TrialTests(unittest.TestCase):
    def test_assignments_and_order_balance(self):
        starts = run.starts("heldout")
        schedule = list(run.orders("heldout"))
        self.assertEqual(len(schedule),768)
        self.assertEqual(len(set(schedule)),768)
        self.assertEqual({s["seed"] for s in starts}, {s for s in range(13100,13228) if s%4 in (1,2)})
        self.assertEqual({s["seed"] for s in run.starts("diagnostic")},{12105,12141})
        self.assertEqual(len(list(run.orders("diagnostic"))),24)
        for side in ("left","right"):
            seeds = [s["seed"] for s in starts if s["family"] == side]
            self.assertEqual(len(seeds),32)
            for b in run.BUDGETS:
                budget_order, carryover = Counter(), Counter()
                positions = [Counter() for _ in run.ARMS]
                for seed in seeds:
                    group = [(budget,mode) for s,budget,mode in schedule if s == seed]
                    budget_order[list(dict.fromkeys(x for x,_ in group)).index(b)] += 1
                    arms = [m for budget,m in group if budget == b]
                    self.assertEqual(set(arms),set(run.ARMS))
                    for slot, mode in zip(positions,arms,strict=True):
                        slot[mode] += 1
                    carryover.update(zip(arms,arms[1:]))
                self.assertEqual(sorted(budget_order.values()),[10,11,11])
                self.assertTrue(all(slot==dict.fromkeys(run.ARMS,8) for slot in positions))
                self.assertEqual(carryover,{(a,b):8 for a in run.ARMS for b in run.ARMS if a!=b})

    def test_reverse_order_stress_only(self):
        main = list(run.orders("heldout"))
        repeat = list(run.orders("repeat"))
        self.assertEqual(repeat,[r for r in reversed(main) if r[1]==20 and r[2] in ("reference","both")])
        self.assertEqual(len(repeat),128)
        self.assertEqual(run.starts("heldout"),run.starts("repeat"))

    def test_untimed_or_mismatched_guidance_is_rejected(self):
        obs=run.np.array([-.17,.01,.1,.12,.11])
        control=run.make_guidance("reference")
        state=control(obs)
        p=dict(status="on_time",wall_ns=5,observation=obs,requested_x0=state.tolist(),phase=control.phase)
        r=dict(mode="reference",plans=[dict(status="busy"),p])
        self.assertEqual(run.audit_guidance(r),1)
        p["requested_x0"][1] += .01
        with self.assertRaises(ValueError):
            run.audit_guidance(r)
        r["plans"]=[dict(status="busy",wall_ns=9)]
        with self.assertRaises(ValueError):
            run.audit_guidance(r)

    def test_counterfactual_release_coverage(self):
        cycles={(s+tuple(run.ARMS).index(m)+run.BUDGETS.index(b)) % 40 for s,b,m in run.orders("heldout")}
        self.assertEqual(cycles,set(range(40)))

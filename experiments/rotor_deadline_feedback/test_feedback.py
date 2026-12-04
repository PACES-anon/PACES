"""Counterbalance and shared-plant tests on a synthetic state; no held-out timing."""
from collections import Counter
from dataclasses import replace
import unittest
import numpy as np

from experiments.rotor_feedback import replay
from experiments.rotor_deadline import api
from . import run, cohort, verify


class DeadlineFeedbackTest(unittest.TestCase):
    def test_frozen_order(self):
        order=cohort.schedule("primary")
        self.assertEqual(len(set(order)),144)
        self.assertEqual(len(order),144)
        self.assertEqual(cohort.schedule("reverse"),[r for r in reversed(order) if r[2]==50])
        for group in cohort.GROUPS:
            for budget in cohort.BUDGETS:
                jobs=[arm for g,_,b,arm in order if g==group and b==budget]
                for pos in range(3):
                    self.assertEqual(Counter(jobs[pos::3]),dict.fromkeys(cohort.MODES,4))

    def test_late_canonical_replay_and_ground(self):
        template=run.prototype()
        prep,_ = api.prepare([template],modes=("full",))
        state=run.physical.BOUNDED.GOAL.copy()
        state[0]+=.17
        p=run.timed_call(prep,template,"full",state)
        self.assertNotIn("error",p)
        self.assertGreater(p["qps"],0)
        # A service accepted by the deadline can arrive after termination.
        p["wall_ns"]=20_000_000
        def step(x, w):
            y=x.copy()
            y[2]-=.6
            return y
        record=run.physical.simulate(step,lambda _:p,state,50)
        record.update(cohort="unit",start=0,budget_ms=50,mode="full",family="synthetic")
        row,_=replay.episode(step,verify.CanonicalReference(template),template.case,record,state)
        self.assertEqual(record["exit"],dict(reason="ground",tick=2))
        self.assertEqual(row["on_time"],1)
        self.assertIsNone(row["first_delivery_ms"])
        self.assertEqual(row["queues_checked"],1)
        self.assertLessEqual(row["max_queue_error_n"],1e-12)


if __name__=="__main__":
    unittest.main()

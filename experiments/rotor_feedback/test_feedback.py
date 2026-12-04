"""Verify late, busy, errored, accepted and interrupted hover episodes."""
from dataclasses import replace
import unittest
import numpy as np
from . import run, replay


class HoverSchedule(unittest.TestCase):
    def test_measured_slots_and_ground_exit(self):
        case = replace(run.local.flight.cases()[0],price=.05)
        model = run.local.common.HorizonQPs(case)
        durations = iter((435_000_001, 51_000_000, 4_900_000))
        def request(x):
            dt = next(durations,3_000_000)
            obs=replace(case,x0=run.relative(x))
            value, controls, states, _ = model.solve(obs,6,obs.A@obs.x0)
            queue=run.local.flight.command_queue(obs,controls,states)
            return dict(wall_ns=dt,T=6,J=value,qps=1,queue=queue.tolist())
        def step(x,w):
            return x.copy()
        state=run.BOUNDED.GOAL.copy()
        record=run.simulate(step,request,state,50)
        record.update(cohort="smoke",budget_ms=50,mode="fresh",start=0,family="mild")
        self.assertEqual([r["status"] for r in record["plans"][:5]],
                         ["late","busy","busy","late","on_time"])
        row,_=replay.episode(step,model,case,record,state)
        self.assertEqual(row["completed"],True)
        self.assertEqual(row["first_delivery_ms"],805.)
        def fall(x,w):
            value=x.copy()
            value[2]-=.6
            return value
        record=run.simulate(fall,lambda x:dict(wall_ns=1,error="test"),state,50)
        self.assertEqual(record["exit"],dict(tick=2,reason="ground"))
        record.update(cohort="smoke",budget_ms=50,mode="fresh",start=0,family="mild")
        row,_=replay.episode(fall,model,case,record,state)
        self.assertFalse(row["success"])
        self.assertIsNone(row["position_m"])

"""Coverage for schedule reversal and a nontrivial matched restart on a development state."""
import json
import unittest

import numpy as np

from experiments.persson_ldl import problem
from . import bench, bounds, cohort, verify, window


class RotorSweepTest(unittest.TestCase):
    def test_counterbalance(self):
        order=cohort.schedule(48)
        self.assertEqual(len(order),1152)
        self.assertEqual(len(set(order)),1152)
        for i in (0,2):
            a=[(start,method) for start,method,repeat in order if repeat==i+1]
            b=[(start,method) for start,method,repeat in order if repeat==i+2]
            self.assertEqual(a,b[::-1])

    def test_certified_restart_replays_full_winner(self):
        item=problem.inputs()[24]  # previously published demanding input
        problem.prepare([item])
        bounds.prepare([item])
        window.prepare([item])
        head=window.begin(item)
        self.assertGreater(head.first,item.case.first)
        records={}
        for mode in ("restart_full","window"):
            result=bench.request(item,mode,keep_controls=(mode=="restart_full"))
            records[mode]=json.loads(json.dumps(result | {"mode":mode}))
        ref,trial=records["restart_full"],records["window"]
        tape={c["T"]:np.asarray(raw) for c,raw in zip(ref["candidates"],ref["candidate_controls"],strict=True)}
        verify.check_sweep(item,trial,ref,tape,head)
        check=verify.compare(trial,ref)
        self.assertTrue(check["matches_horizon"] and check["canonical_bitwise"] and check["exact_queue"])
        self.assertLess(trial["qps"],ref["qps"])
        self.assertEqual(trial["candidates"][0]["T"],head.first)
        self.assertEqual(trial["dispatch_total_ns"],trial["wall_ns"]+trial["canonical"]["wall_ns"])


if __name__=="__main__":
    unittest.main()

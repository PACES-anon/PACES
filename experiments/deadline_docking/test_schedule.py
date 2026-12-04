"""Deterministic synthetic timing only for event-boundary unit tests."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import run_deadline as rd


def main():
    f=SimpleNamespace(exogenous=lambda seed:(np.zeros(4),np.zeros(48),np.zeros((24,4))),
        GOAL=np.zeros(4),ZERO_INPUT=np.zeros(2),Q=None,R=None,QF=None,TIME_COST=.035,
        N=40,HMIN=3,wrapped=lambda x:x)
    def trial(latencies, deadline=50):
        delays=iter(latencies)
        def mock(*args):
            ns=next(delays)*1_000_000
            u=np.array([[1.,0.],[.4,0.],[.1,0.]])
            return dict(wall_ns=ns,wall_ms=ns/1e6,cpu_ms=0,cpu_ns=0,error=None),u
        with patch.object(rd,"query",mock):
            return rd.episode(0,False,deadline,"HOP",None,f,4,False)
    a=trial([30,250,50])
    assert [p["status"] for p in a["plans"]]==["accepted","late","busy","accepted"]
    assert abs(a["zero_initial_s"]-.03)<1e-12 and abs(a["zero_exhausted_s"]-.35)<1e-12
    assert a["segments"][1]["source_cycle"]==0 and a["segments"][1]["input_index"]==0
    b=trial([200]*4,200)
    assert all(p["status"]=="accepted" for p in b["plans"])
    assert abs(b["zero_initial_s"]-.20)<1e-12
    assert [(s["source_cycle"],s["input_index"]) for s in b["segments"][2:4]]==[(0,2),(0,3)]
    print("3 boundary behaviors passed: in-cycle install, late/busy/empty fallback, equality at next release")


if __name__=="__main__":
    main()

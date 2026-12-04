"""At the old cap, isolate the physical cost of allowing independent wrench extrema."""
import argparse
from pathlib import Path

import clarabel
import numpy as np
from scipy import sparse

from experiments.multistep_reach.common import HorizonQPs
from experiments.multistep_reach import flight
from experiments.persson_ldl import problem, verify


def diagnose(data,out):
    items,rows,_ = verify.load(data)
    source = {r["index"]:r for r in rows if r["repeat"]==1 and r["mode"]=="full"}
    records = []
    templates = {}
    for i,item in enumerate(items):
        if (item.platform,item.family)!=("rotor","demanding"):
            continue
        c = item.case
        t,n,m = c.cap,len(c.q),len(c.r)
        if item.key not in templates:
            base = HorizonQPs(c)
            P,q,A,b,cones = base.tables[t]
            # Keep the dynamics and expressed cost in original motor coordinates.
            # Replace the four motor intervals by projections onto four wrench axes.
            mix = flight.flight.MIX
            wc = sparse.hstack((sparse.csc_matrix((t*m,t*n)),
                                sparse.kron(sparse.eye(t),mix)),format="csc")
            limits = np.abs(mix) @ c.umax
            if not np.array_equal(c.umin,-c.umax):
                raise ValueError("Projection assumes centered equal motor boxes")
            matrix = sparse.vstack((A[:t*n],wc,-wc),format="csc")
            rhs = np.r_[b[:t*n],np.tile(limits,t),np.tile(limits,t)]
            templates[item.key] = (P,q,matrix,rhs,cones,base.options,limits)
        P,q,A,b,cones,options,limits = templates[item.key]
        rhs = b.copy()
        rhs[:n] = c.A@c.x0
        result = clarabel.DefaultSolver(P,q,A,rhs,cones,options).solve()
        if str(result.status)!="Solved":
            raise ArithmeticError(f"Wrench-box solve failed: {item.label}")
        u = np.asarray(result.x[n*t:]).reshape(t,m)
        x = np.empty((t+1,n))
        x[0] = c.x0
        for k,uk in enumerate(u):
            x[k+1] = c.A@x[k]+c.B@uk
        J = .5*((x[:-1]**2).sum(axis=0)@c.q+(u**2).sum(axis=0)@c.r+x[-1]**2@c.qf)+t*c.price
        physical = source[i]
        coupled = physical["candidates"][-1]
        violation = max(0.,float(np.max(np.abs(u @ flight.flight.MIX.T)-limits)))
        if coupled["T"]!=t or violation>1e-6 or J>coupled["J"]+1e-6:
            raise ValueError("Independent projected boxes did not relax the original QP")
        excess = np.maximum(c.umin-u,u-c.umax)
        records.append(dict(label=item.label,T=t,coupled_cap_cost=coupled["J"],wrench_box_cap_cost=J,
                    incumbent=physical["J"],projected_minus_incumbent=J-physical["J"],
                    cost_lost_by_decoupling=coupled["J"]-J,
                    motor_violation_slots=int(np.any(excess>1e-6,axis=1).sum()),
                    maximum_motor_violation_n=float(max(0.,excess.max())),maximum_wrench_violation=violation))
    out.mkdir(parents=True,exist_ok=True)
    verify.write_csv(out/"wrench_relaxation.csv",records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("experiments/persson_ldl/data"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    diagnose(args.data,args.out)

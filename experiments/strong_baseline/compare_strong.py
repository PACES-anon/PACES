"""Interleaved complete solves. Requires pinned HOP checkout and shared reproduction code."""
import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop",type=Path,required=True)
    p.add_argument("--reproduction",type=Path,required=True)
    p.add_argument("--derivatives",nargs="+",default=["analytic","central"])
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--random-starts",type=int,default=0)
    p.add_argument("--methods",nargs="+",default=["HOP","LFT_off","LFT_time","LFT_prefix","QR_off","QR_prefix","covariance_prefix"])
    args=p.parse_args()
    sys.path[:0]=[str(args.hop.resolve()),str(args.reproduction.resolve())]
    import ddp
    import quadrotor_benchmark as qb
    from quadrotor_derivatives import quad_jacobian
    from systems import make_quadrotor
    from affine_lft import lft_search,covariance_search
    qr_search=qb.search
    numerical=ddp.linearize_trajectory
    rng=np.random.default_rng(args.seed)
    for case in range(max(args.random_starts,1)):
        prob=make_quadrotor()
        if args.random_starts:
            x0=prob[1]
            x0[:3]=rng.uniform(-3,3,3)
            x0[3:6]=rng.uniform(-.25,.25,3)
            x0[6:9]=rng.uniform(-.12,.12,3)
        for deriv in args.derivatives:
            assert deriv in ("analytic","central")
            for rep in range(args.repeats):
                offset=(rep+case)%len(args.methods)
                for method in args.methods[offset:]+args.methods[:offset]:
                    nderiv=0
                    def linearize(F,X,U):
                        nonlocal nderiv
                        nderiv+=len(U)
                        if deriv=="central":
                            return numerical(F,X,U)
                        a,b=zip(*(quad_jacobian(x,u,prob[0].dt) for x,u in zip(X,U)))
                        return list(a),list(b)
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(ddp,"linearize_trajectory",linearize))
                        if method=="HOP":
                            solver=ddp.solve_hop
                        else:
                            name,rule=method.split("_")
                            fn={"LFT":lft_search,"QR":qr_search,"covariance":covariance_search}[name]
                            stack.enter_context(patch.object(qb,"search",fn))
                            solver=partial(qb.solve_prefix,stopping=rule)
                        start=process_time()
                        try:
                            raw=qb.run_one(solver,prob,15)
                        except (ArithmeticError,ValueError,AssertionError,np.linalg.LinAlgError) as ex:
                            raw={"error":repr(ex)}
                        cpu=process_time()-start
                    print(json.dumps(dict(case=case if args.random_starts else "tutorial",x0=prob[1].tolist(),
                                          method=method,derivative=deriv,rep=rep,
                                          stage_derivatives=nderiv,cpu_including_replay=cpu,**raw)),flush=True)

if __name__=="__main__":
    main()

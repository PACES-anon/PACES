"""Check all 141 terminal and free-endpoint values on initial and final local models.

The reference uses independent backward affine Riccati recursion with a linear
term and a scalar. It makes no use of the tested forward factorizations.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def reference(x0, stages, terminal):
    s = stages[-1]
    n = len(x0)
    if terminal:
        P, p, v = s.C.T @ s.C, -s.C.T @ s.d, 0.5 * (s.d @ s.d)
    else:
        P, p, v = np.zeros((n,n)), np.zeros(n), 0.0
    for s in reversed(stages):
        pa = P @ s.a
        g = pa + p
        xu = s.B.T @ P @ s.A
        ru = s.B.T @ g
        hess = s.Lr.T @ s.Lr + s.B.T @ P @ s.B
        solved = np.linalg.solve(hess, np.column_stack((ru, xu)))
        v += p @ s.a + 0.5 * (s.a @ pa + s.y @ s.y - ru @ solved[:,0])
        p = -s.H.T @ s.y + s.A.T @ g - xu.T @ solved[:,0]
        P = s.H.T @ s.H + s.A.T @ P @ s.A - xu.T @ solved[:,1:]
        P = .5 * (P+P.T)
    return float(v+p@x0+.5*x0@P@x0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop",required=True,type=Path)
    parser.add_argument("--reproduction",required=True,type=Path)
    args=parser.parse_args()
    sys.path[:0]=[str(args.hop.resolve()),str(args.reproduction.resolve())]
    from ddp import solve_hop
    from systems import make_quadrotor
    from utils import _wrap,rollout
    from prefix_lqr import Stage,search
    from affine_lft import lft_search,covariance_search
    from quadrotor_derivatives import quad_jacobian

    prob=make_quadrotor()
    F,x0,g,ur,Q,R,alpha,w,N,lo,hi,wrap=prob
    u0=np.tile(ur,(N,1))
    origin=np.zeros(len(x0))
    H,Lr,C=np.linalg.cholesky(Q).T,np.linalg.cholesky(R).T,np.sqrt(alpha)*np.eye(len(x0))
    # End nominal is obtained by the original upstream finite-difference solve.
    end=solve_hop(*prob[:-1],max_iter=15,wrap_idx=wrap)
    for tag,X,U in [("hover",rollout(F,x0,u0),u0),("post_solve",end["X"],end["U"])]:
        stages=[]
        for k in range(hi):
            A,B=quad_jacobian(X[k],U[k],F.dt)
            offset=F(X[k],U[k])-X[k+1]-B@(U[k]-ur)
            stages.append(Stage(A,B,offset,H,-H@_wrap(X[k]-g,wrap),
                               C,-C@_wrap(X[k+1]-g,wrap),Lr))
        true_j=np.array([reference(origin,stages[:k],True)+w*k for k in range(lo,hi+1)])
        true_b=np.array([reference(origin,stages[:k],False) for k in range(lo,hi+1)])
        ref_t=lo+int(np.argmin(true_j))
        inc=np.minimum.accumulate(true_j)
        next_lb=true_b+(np.arange(lo,hi+1)+1)*w
        qs=np.flatnonzero(next_lb>inc+1e-10)
        ref_k=lo+int(qs[0]) if len(qs) else hi
        for name,fn in [("affine_LFT",lft_search),("covariance",covariance_search)]:
            trace=[]
            fn(origin,stages,lo,w,"off",trace)
            run=fn(origin,stages,lo,w,"prefix")
            ts,js,bs=np.array(trace).T
            qr=search(origin,stages,lo,w,"prefix")
            assert list(ts)==list(range(lo,hi+1))
            row={"nominal":tag,"method":name,"horizons_checked":len(ts),
                 "max_abs_terminal_value_gap":float(np.max(np.abs(js-true_j))),
                 "max_abs_free_value_gap":float(np.max(np.abs(bs-true_b))),
                 "max_relative_terminal_gap":float(np.max(np.abs(js-true_j)/np.maximum(1,np.abs(true_j)))),
                 "max_relative_free_gap":float(np.max(np.abs(bs-true_b)/np.maximum(1,np.abs(true_b)))),
                 "oracle_horizon":ref_t,"oracle_K":ref_k,"method_horizon":run.horizon,
                 "method_K":run.scanned,"qr_horizon":qr.horizon,"qr_K":qr.scanned}
            print(json.dumps(row),flush=True)
            assert run.horizon==qr.horizon==ref_t and run.scanned==qr.scanned==ref_k
            assert np.allclose(js,true_j,rtol=1e-7,atol=1e-7)
            assert np.allclose(bs,true_b,rtol=1e-7,atol=1e-7)


if __name__=="__main__":
    main()

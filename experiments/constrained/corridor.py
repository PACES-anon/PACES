"""Constrained horizon benchmark; requires numpy, scipy, clarabel 0.11.1."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import clarabel
import numpy as np
import scipy.sparse as sp

DT = 0.1
A = np.block([[np.eye(2), DT*np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
B = np.vstack((DT**2 / 2 * np.eye(2), DT*np.eye(2)))
Q, R, QF = map(np.diag, ([.08, .16, .05, .05], [.20, .25], [10., 10., 1., 1.]))
TMIN, TMAX = 15, 70
MARGIN = 2e-7


def initial(seed):
    rng = np.random.default_rng(seed)
    return rng.uniform([-2.6, -.05, 0., -.025], [-2.3, .10, .15, .025])


def physical_bounds(t, limit):
    low = np.full((t, 4), -np.inf)
    high = np.full((t, 4), np.inf)
    low[:, 2:], high[:, 2:] = -1.2, 1.2
    high[:12, 0] = -1.50
    low[12:28, 1] = .35
    low[28:, 0] = -1.05
    docking = np.array([.045, .045, .07, .07])
    low[-1] = np.maximum(low[-1], -docking)
    high[-1] = np.minimum(high[-1], docking)
    return np.r_[low.ravel(), np.full(2*t, -limit)], np.r_[high.ravel(), np.full(2*t, limit)]


@lru_cache(maxsize=None)
def matrices(t, limit):
    n, m = 4, 2
    eq_x = sp.eye(t*n,format='csc') - sp.kron(sp.diags(np.ones(t-1), -1), A,format='csc')
    eq_u = sp.kron(sp.eye(t), -B, format='csc')
    eq = sp.hstack((eq_x,eq_u),format='csc')
    low, high = physical_bounds(t,limit)
    # Keep both terminal and corridor rows even when their interval is empty.
    I = sp.eye(t*(n+m),format='csr')
    has_upper, has_lower = np.isfinite(high), np.isfinite(low)
    G = sp.vstack((eq, I[has_upper], -I[has_lower]),format='csc')
    rhs_ineq = np.r_[high[has_upper], -low[has_lower]]
    p_diag = np.r_[np.tile(np.diag(Q), t-1), np.diag(QF), np.tile(np.diag(R),t)]
    return sp.diags(p_diag,format='csc'), G, rhs_ineq, low, high


def qp(x0,t,limit,margin,keep_path=False):
    P,G,b,lo,hi=matrices(t,limit)
    eq_rhs = np.r_[A@x0,np.zeros(4*(t-1))]
    cones = [clarabel.ZeroConeT(4*t),clarabel.NonnegativeConeT(len(b))]
    opt = clarabel.DefaultSettings()
    opt.verbose=False
    opt.max_threads=1
    opt.tol_gap_abs=1e-9
    opt.tol_gap_rel=1e-9
    opt.tol_feas=1e-9
    solver=clarabel.DefaultSolver(P,np.zeros(P.shape[0]),G,np.r_[eq_rhs,b-margin],cones,opt)
    sol=solver.solve()
    status=str(sol.status)
    if status=='PrimalInfeasible':
        return dict(status=status,cost=np.inf,violation=np.nan),None
    if status not in ('Solved','AlmostSolved'):
        raise RuntimeError(f'unresolved QP status {status}, T={t}')
    controls=np.asarray(sol.x[4*t:]).reshape(t,2)
    states=np.empty((t+1,4)); states[0]=x0
    for k in range(t):
        states[k+1]=A@states[k]+B@controls[k]
    all_values=np.r_[states[1:].ravel(),controls.ravel()]
    violation=float(max(0.,(lo-all_values).max(),(all_values-hi).max()))
    if violation > (0. if margin else 5e-7):
        raise RuntimeError(f'constraint violation {violation}, T={t}, margin={margin}')
    cost=.5*(np.sum((states[:-1]@Q)*states[:-1])+np.sum((controls@R)*controls)+states[-1]@QF@states[-1])
    path=(states,controls) if keep_path else None
    return dict(status=status,cost=float(cost),violation=violation),path


def relaxed_curves(x0):
    # Stationary, homogeneous regulator: appending a stage uses the same Riccati map.
    p_free=np.zeros_like(Q); p_term=QF.copy()
    free=[0.]; terminal=[float(x0@QF@x0/2)]
    def rstep(p):
        g=B.T@p@A
        out=Q+A.T@p@A-g.T@np.linalg.solve(R+B.T@p@B,g)
        return (out+out.T)/2
    for _ in range(TMAX):
        p_free,p_term=rstep(p_free),rstep(p_term)
        free.append(float(x0@p_free@x0/2))
        terminal.append(float(x0@p_term@x0/2))
    return np.array(free),np.array(terminal)


def policy(oracle,free,terminal,w,mode):
    best=np.inf; horizon=None; calls=0; skipped=0
    for t in range(TMIN,TMAX+1):
        if mode in ('individual','both') and terminal[t]+w*t > best+1e-8:
            skipped+=1
        else:
            v=oracle(t)+w*t
            calls+=1
            if v<best:
                best,horizon=v,t
        if mode in ('time','tail','both'):
            lower=(t+1)*w + (0 if mode=='time' else free[t])
            if lower>best+1e-8:
                break
    return dict(T=horizon,J=best,QPs=calls,last_stage=t,individual_skips=skipped)


def save(path, rows):
    with path.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'data')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    catalogue=[]; results=[]; live=[]; paths=[]
    for seed in range(9100,9108):
        x0=initial(seed); free,terminal=relaxed_curves(x0)
        for limit in (.65,1.25):
            full={}; feasible={}; optpaths={}
            for t in range(TMIN,TMAX+1):
                original,_=qp(x0,t,limit,0.)
                inner,path=qp(x0,t,limit,MARGIN,keep_path=seed==9100)
                full[t]=original['cost']; feasible[t]=inner['cost']; optpaths[t]=path
                catalogue.append(dict(seed=seed,limit=limit,t=t,reference=full[t],feasible=feasible[t],
                                      outer_status=original['status'],inner_status=inner['status'],
                                      original_violation=original['violation'],incumbent_violation=inner['violation'],
                                      relaxed_terminal=terminal[t],free=free[t]))
                if np.isfinite(full[t]) and terminal[t]>full[t]+1e-7:
                    raise AssertionError('relaxed terminal value exceeds constrained reference')
            for w in (.01,.10):
                ref=policy(full.__getitem__,free,terminal,w,'full')
                for mode in ('full','time','tail','individual','both'):
                    result=policy(feasible.__getitem__,free,terminal,w,mode)
                    results.append(dict(seed=seed,limit=limit,w=w,policy=mode,**result,
                                        ref_T=ref['T'],ref_J=ref['J']))
                    if seed==9100 and mode in ('full','both'):
                        start=perf_counter()
                        check=policy(lambda t: qp(x0,t,limit,MARGIN)[0]['cost'],free,terminal,w,mode)
                        seconds=perf_counter()-start
                        if (result['T'],result['QPs'])!=(check['T'],check['QPs']):
                            raise AssertionError('live decisions differ')
                        live.append(dict(limit=limit,w=w,mode=mode,seconds=seconds,**check))
                if seed==9100 and result['T'] is not None:
                    states,controls=optpaths[result['T']]
                    for k,x in enumerate(states):
                        paths.append(dict(limit=limit,w=w,t=k,x=x[0],y=x[1],vx=x[2],vy=x[3],
                                          ax=controls[k,0] if k<len(controls) else np.nan,
                                          ay=controls[k,1] if k<len(controls) else np.nan))
    for name,rows in [('qp_catalogue',catalogue),('policies',results),('live',live),('paths',paths)]:
        save(args.out/(name+'.csv'),rows)


if __name__=='__main__':
    main()

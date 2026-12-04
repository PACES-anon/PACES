"""Paired v1/v2 end-to-end timing and independent outer-pass audits."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/"solver_performance"))
from benchmark import COMMIT, THREADS, attempt, get_fixtures, write_csv
METHODS = ("v1", "v2")


def hashes(hop):
    linked = [ROOT/"experiments/bounded_quad/data/runs.jsonl",
              ROOT/"experiments/deadline_docking/data/sensitivity/instant.jsonl.gz",
              HERE/"PROTOCOL.md", HERE/"run.py", HERE/"summary.py"]
    seen = set()
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if path:
            path = Path(path).resolve()
            if path.suffix == ".py" and (path.is_relative_to(ROOT) or path.is_relative_to(hop)):
                seen.add(path)
    for path in (ROOT/"reproduction").glob("*.py"):
        seen.add(path)  # Includes local imports made lazily inside either solver.
    for name in ("ddp.py","lqr.py","utils.py","systems.py"):
        seen.add(hop/name)
    sources = {}
    for p in sorted(seen|set(linked)):
        key = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "HOP/"+str(p.relative_to(hop))
        sources[key]=hashlib.sha256(p.read_bytes()).hexdigest()
    return sources


def check_local(f, X, U, result):
    """Evaluate a full fixed-nominal reference grid without derivative caching."""
    from prefix_lqr import Stage, search
    from utils import _wrap, as_terminal_weight
    x, goal, ref, Q, R, qt, price, n, lo, hi = f.args
    H=np.linalg.cholesky(Q).T
    C=np.linalg.cholesky(as_terminal_weight(qt,len(x))).T
    L=np.linalg.cholesky(R).T
    e=np.array([_wrap(z-goal,f.wrap) for z in X])
    # Scalar per-stage calls ensure this audit rebuilds exactly the original local linearization.
    stages=[]
    for k in range(hi):
        aa,bb=f.jac(f.model,X[k:k+2],U[k:k+1])
        A,B=aa[0],bb[0]
        a=f.model(X[k],U[k])-X[k+1]-B@(U[k]-ref)
        stages.append(Stage(A,B,a,H,-H@e[k],C,-C@e[k+1],L))
    zero=np.zeros(len(x))
    full=search(zero,stages,lo,price,stopping="off")
    prefix=search(zero,stages,lo,price,stopping="prefix")
    k=int(result.scanned)
    margin=1e-11*max(1.,abs(result.cost),abs(result.future_lower_bound))
    # If the computed K changes, also reconstruct the lower bound at that exact stage.
    at_k=prefix if k==prefix.scanned else search(zero,stages[:k],lo,price,stopping="off")
    delta_J=abs(result.cost-full.cost)
    delta_lb=abs(result.future_lower_bound-at_k.future_lower_bound)
    return dict(T=int(result.horizon),K=k,J=float(result.cost),LB=float(result.future_lower_bound),
                T_reference_full=full.horizon,K_reference_prefix=prefix.scanned,J_reference_full=full.cost,
                LB_reference_at_K=at_k.future_lower_bound,abs_J_difference=delta_J,abs_LB_difference=delta_lb,
                strict_margin_met=bool(k==hi or result.future_lower_bound>result.cost+margin),
                matched_optimum=(result.horizon==full.horizon),matched_termination=(k==prefix.scanned),
                numerically_valid=bool(delta_J<=1e-8*max(1.,abs(full.cost)) and
                                       delta_lb<=1e-8*max(1.,abs(at_k.future_lower_bound))))


def offline(fixtures, ddp, qb, v2):
    import forward_prefix
    import prefix_fast
    logs, locals_ = [], []
    for f in fixtures:
        v1rows=[]
        base_select=prefix_fast.search
        base_forward=forward_prefix.forward_prefix
        base_backward=ddp.iLQR_backward_pass
        def select(*args,**kwargs):
            result=base_select(*args,**kwargs)
            v1rows.append(dict(group=f.group,case=f.key,method="v1",outer=len(v1rows)+1,
                               T=int(result.horizon),K=int(result.scanned),accepted=False,backward_ok=False))
            return result
        def backward(*args,**kwargs):
            ret=base_backward(*args,**kwargs)
            v1rows[-1]["backward_ok"]=bool(ret[2])
            return ret
        def forward(*args,**kwargs):
            ret=base_forward(*args,**kwargs)
            v1rows[-1]["accepted"]=bool(ret[3])
            return ret
        with patch.object(ddp,"linearize_trajectory",f.jac),patch.object(prefix_fast,"search",select), \
             patch.object(forward_prefix,"forward_prefix",forward),patch.object(ddp,"iLQR_backward_pass",backward):
            try:
                qb.solve_prefix_fast(f.model,*f.args,max_iter=f.passes-1,wrap_idx=f.wrap,stopping="prefix")
            except Exception as exc:
                v1rows.append(dict(group=f.group,case=f.key,method="v1",outer=len(v1rows)+1,error=repr(exc)))
        logs.extend(v1rows)
        v2rows=[]
        def audit_pass(X,U,result,accepted):
            ix=dict(group=f.group,case=f.key,method="v2",outer=len(v2rows)+1)
            v2rows.append(dict(**ix,T=int(result.horizon),K=int(result.scanned),accepted=bool(accepted)))
            try:
                locals_.append(dict(**ix,**check_local(f,X,U,result)))
            except Exception as exc:
                locals_.append(dict(**ix,error=repr(exc)))
        with patch.object(ddp,"linearize_trajectory",f.jac):
            try:
                v2.solve_prefix_v2(f.model,*f.args,max_iter=f.passes-1,wrap_idx=f.wrap,
                                   stopping="prefix",audit_pass=audit_pass)
            except Exception as exc:
                v2rows.append(dict(group=f.group,case=f.key,method="v2",outer=len(v2rows)+1,error=repr(exc)))
        logs.extend(v2rows)
    return logs,locals_


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--phase",choices=("time","audit","all"),default="all")
    args=parser.parse_args()
    dest=args.out
    if args.phase!="audit" and dest.exists():
        parser.error("Timing requires a fresh destination.")
    if sys.flags.optimize or any(os.environ.get(k)!="1" for k in THREADS):
        parser.error("Keep assertions enabled and request single-thread BLAS/OMP before Python starts.")
    hop=args.hop.resolve()
    rev=subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip()
    if rev!=COMMIT:
        parser.error("Mismatched upstream HOP revision")
    sys.path[:0]=[str(hop),str(ROOT/"reproduction"),str(HERE.parent/"bounded_quad"),str(HERE.parent/"closed_loop")]
    import ddp
    import bounded_quad
    import docking_mpc
    from summarize import physical
    import quadrotor_benchmark as qb
    import prefix_v2 as v2
    from summary import summarize
    flight,docking=get_fixtures(ddp,bounded_quad,docking_mpc)
    methods={"v1":qb.solve_prefix_fast,"v2":v2.solve_prefix_v2}
    if args.phase!="audit":
        dest.mkdir(parents=True)
        meta=dict(HOP=rev,platform=platform.platform(),cpu=platform.machine(),numpy=np.__version__,scipy=scipy.__version__,
                  python=platform.python_version(),threads={v:os.environ[v] for v in THREADS},sha256=hashes(hop),
                  utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),load_start=os.getloadavg(),
                  load_after_round={},warmup={})
        start=time.perf_counter()
        def save():
            (dest/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
        save()
        with gzip.open(dest/"attempts.jsonl.gz","wt",compresslevel=3) as out:
            for fixtures in (flight,docking):
                g=fixtures[0].group
                for name in METHODS:
                    w=attempt(fixtures[0],methods[name],name,-1,-1,ddp,bounded_quad,physical)
                    meta["warmup"][g+"_"+name]=w.get("solver_error") or w.get("validation_error")
                for rep in range(3):
                    for i,f in enumerate(fixtures):
                        order=METHODS if (i+rep)%2==0 else METHODS[::-1]
                        for slot,name in enumerate(order):
                            raw_result=[None]
                            def keep_result(*args,**kwargs):
                                raw_result[0]=methods[name](*args,**kwargs)
                                return raw_result[0]
                            row=attempt(f,keep_result,name,rep,slot,ddp,bounded_quad,physical)
                            if raw_result[0] is not None:
                                for k in ("jacobian_evaluations","jacobian_cache_hits","passes_skipped"):
                                    if k in raw_result[0]:
                                        row[k]=int(raw_result[0][k])
                            if "U" in row:
                                du=np.asarray(row["U"])-f.args[2]
                                row["input_effort"]=.5*float(np.sum((du@f.args[4])*du))
                            out.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
                    out.flush()
                    meta["load_after_round"][f"{g}_{rep}"]=os.getloadavg()
                    save()
                    print(f"Timed {g} round {rep+1}/3.",flush=True)
        meta["timing_elapsed_seconds"]=time.perf_counter()-start
        ending=hashes(hop)
        meta["sources_unchanged"]=all(ending.get(k)==v for k,v in meta["sha256"].items())
        meta["sha256_after_lazy_import"]=ending
        save()
        print("Timed paired runs complete.",flush=True)
    if args.phase!="time":
        logs,local=offline(flight+docking,ddp,qb,v2)
        write_csv(dest/"outer_history.csv",logs)
        write_csv(dest/"local_v2.csv",local)
        summarize(dest)


if __name__=="__main__":
    main()

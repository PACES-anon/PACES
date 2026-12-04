"""Reconstruct every queue decision and plant trajectory, then summarize seed-level results."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"closed_loop"))
from docking_mpc import exogenous

DT_NS=100_000_000
METHODS=("HOP","QR_full","QR_time","QR_prefix","Fixed12","Fixed30")
XG, WG=np.polynomial.legendre.leggauss(4)
XG=np.array((XG+1)/2)
WG=np.array(WG/2)


def wrapped(x):
    a=np.asarray(x).copy()
    a[...,2]=(a[...,2]+np.pi)%(2*np.pi)-np.pi
    return a


def replay_step(x,u,h,disturbed,slip):
    r=1.5*math.tanh(u[1]/1.5)*(1.08 if disturbed else 1.)
    a=2*math.tanh(u[0]/2)*(.9 if disturbed else 1.)
    d=.23 if disturbed else .10
    # Independent, four-node Gauss-Legendre quadrature for planar displacement.
    t=h*XG
    v=x[3]*np.exp(-d*t)+a/d*(-np.expm1(-d*t))
    sn=np.sin(x[2]+r*t)
    cs=np.cos(x[2]+r*t)
    dx=h*np.dot(WG,v*cs-slip*sn)
    dy=h*np.dot(WG,v*sn+slip*cs)
    return np.array([x[0]+dx,x[1]+dy,x[2]+r*h,x[3]*math.exp(-d*h)-a/d*math.expm1(-d*h)])


def audit(row,cap):
    plans=row["plans"]
    n=row["cycles"]
    disturbed=row["condition"]=="disturbed"
    x0,slips,noise=exogenous(row["seed"])
    if not disturbed: slips[:]=0.
    assert np.array_equal(x0,row["x0"]) and np.array_equal(slips[:2*n],row["slip_trace"])
    errors=dict(state=0.,score=0.,observation=0.)
    x=x0.copy()
    ticks=[x0.copy()]
    endprev=0
    installations=[]
    status=Counter()
    for i,p in enumerate(plans):
        release=i*2*DT_NS
        assert p["release_ns"]==release and p["cycle"]==i
        status[p["status"]]+=1
        assert np.array_equal(p["actual"],row["states"][2*i])
        obs=np.asarray(row["states"][2*i])+(noise[i] if disturbed else 0.)
        errors["observation"]=max(errors["observation"],np.max(np.abs(obs-p["observation"])))
        if release<endprev:
            assert p["status"]=="busy" and p["busy_until_ns"]==endprev
            continue
        lat=0 if row["instant"] else p["wall_ns"]
        assert p["effective_latency_ns"]==lat and isinstance(p["wall_ns"],int) and p["cpu_ns"]>=0
        endprev=release+lat
        if p["error"] is not None:
            assert p["status"]=="error"
        else:
            assert len(p["planned_commands"])==p["T"] and 3<=p["T"]<=cap
            if lat>row["deadline_ms"]*1_000_000:
                assert p["status"]=="late"
            else:
                assert p["status"]=="accepted" and p["installed_ns"]==endprev
                installations.append((endprev,i,p))
    assert sum(status.values())==n
    for field,kind in zip(("accepted","misses","busy_skips","failures"),("accepted","late","busy","error")):
        assert row[field]==status[kind]
    # Construct all event boundaries independently from the plans alone.
    cuts=sorted(set([k*DT_NS for k in range(2*n+1)] + [t for t,_,_ in installations if t<=2*n*DT_NS]))
    segs=row["segments"]
    assert len(segs)==len(cuts)-1
    durations=Counter()
    input_cost=0.
    for i,s in enumerate(segs):
        begin, end=cuts[i:i+2]
        assert begin==s["start_ns"] and end==s["end_ns"] and begin//DT_NS==s["tick"]
        tick=begin//DT_NS
        issued=[item for item in installations if item[0]<=begin]
        u=[0.,0.]
        if issued:
            _,cycle,p=issued[-1]
            idx=tick-2*cycle
            assert s["source_cycle"]==cycle and s["input_index"]==idx and idx>=0
            if idx<p["T"]:
                src="plan"
                u=p["planned_commands"][idx]
            else:
                src="exhausted_zero"
        else:
            src="initial_zero"
            assert s["source_cycle"] is None and s["input_index"] is None
        assert s["source"]==src and s["u"]==u
        ds=(end-begin)*1e-9
        durations[src]+=ds
        x=replay_step(x,u,ds,disturbed,slips[tick])
        errors["state"]=max(errors["state"],np.max(np.abs(x-s["end_state"])))
        if end%DT_NS==0:
            ticks.append(x.copy())
        input_cost+=.5*(.08*u[0]**2+.06*u[1]**2)*(end-begin)/DT_NS
    errors["state"]=max(errors["state"],np.max(np.abs(np.array(ticks)-row["states"])))
    for key,kind in (("zero_initial_s","initial_zero"),("zero_exhausted_s","exhausted_zero")):
        assert abs(durations[kind]-row[key])<1e-10
    e=wrapped(ticks)
    sc=.5*np.sum(e[:-1]**2*np.array([3.,3.,.6,.4]))
    tc=.5*np.dot(e[-1]**2,[45.,45.,10.,8.])
    time_cost=.035*2*n
    score=sc+input_cost+tc+time_cost
    for field,val in (("true_cost",score),("state_cost",sc),("command_cost",input_cost),("terminal_cost",tc),("time_cost",time_cost)):
        errors["score"]=max(errors["score"],abs(row[field]-val))
    pos,yaw,vel=np.linalg.norm(x[:2]),abs(e[-1,2]),abs(x[3])
    assert np.allclose([pos,yaw,vel],[row["pos_error"],row["yaw_error"],row["speed_error"]],atol=1e-11,rtol=0)
    assert bool(pos<=.12 and yaw<=.15 and vel<=.15 and status["error"]==0)==row["success"]
    assert errors["state"]<1e-10 and errors["score"]<1e-8 and errors["observation"]<1e-13
    return errors


def summarize(rows):
    walls=[p["wall_ms"] for r in rows for p in r["plans"] if p["status"]!="busy"]
    cpus=[p["cpu_ms"] for r in rows for p in r["plans"] if p["status"]!="busy"]
    rel=sum(r["cycles"] for r in rows)
    s=dict(seeds=len(rows),releases=rel,successes=sum(r["success"] for r in rows),
           **{key:sum(r[key] for r in rows) for key in ("accepted","misses","busy_skips","failures")})
    s.update(miss_rate=s["misses"]/rel,undelivered_rate=1-s["accepted"]/rel,
             mean_cost=np.mean([r["true_cost"] for r in rows]),median_cost=np.median([r["true_cost"] for r in rows]),
             mean_pos_error=np.mean([r["pos_error"] for r in rows]),
             mean_yaw_error=np.mean([r["yaw_error"] for r in rows]),mean_speed_error=np.mean([r["speed_error"] for r in rows]),
             wall_p50_ms=np.median(walls),wall_p95_ms=np.percentile(walls,95),wall_max_ms=max(walls),
             cpu_p50_ms=np.median(cpus),cpu_p95_ms=np.percentile(cpus,95),
             mean_zero_initial_s=np.mean([r["zero_initial_s"] for r in rows]),
             mean_zero_exhausted_s=np.mean([r["zero_exhausted_s"] for r in rows]),
             calls_per_attempt=np.mean([p["calls"] for r in rows for p in r["plans"] if p["status"]!="busy"]))
    return s


def paired(rows,ref,indices):
    rows,ref=[sorted(rs,key=lambda r:r["seed"]) for rs in (rows,ref)]
    assert [r["seed"] for r in rows]==[r["seed"] for r in ref]
    res={}
    for label,f in [("cost",lambda r:r["true_cost"]),("undelivered",lambda r:r["cycles"]-r["accepted"]),("success",lambda r:int(r["success"]))]:
        diff=np.array([f(r)-f(q) for r,q in zip(rows,ref)])
        pert=diff[indices].mean(axis=1)
        lo,hi=np.percentile(pert,[2.5,97.5])
        res.update({f"mean_delta_{label}":np.mean(diff),f"lo_{label}":lo,f"hi_{label}":hi})
    res.update(success_candidate_only=sum(r["success"] and not q["success"] for r,q in zip(rows,ref)),
               success_reference_only=sum(q["success"] and not r["success"] for r,q in zip(rows,ref)))
    return res


def write(path,rows):
    with path.open("w",newline="") as f:
        dest=csv.DictWriter(f,fieldnames=rows[0].keys())
        dest.writeheader()
        dest.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--cap",type=int,choices=(40,160),default=40)
    args=parser.parse_args()
    groups=defaultdict(list)
    maximum=Counter()
    condd=("nominal","disturbed") if args.cap==40 else ("disturbed",)
    indep=Counter()
    for name in ("episodes","instant"):
        seen=set()
        with gzip.open(args.data/f"{name}.jsonl.gz","rt") as f:
            for line in f:
                r=json.loads(line)
                assert r["cycles"]==24 and r["seed"] in range(100,112)
                assert (name=="instant")==r["instant"]
                k=(r["condition"],r["deadline_ms"],r["method"])
                kseed=k+(r["seed"],)
                assert kseed not in seen
                seen.add(kseed)
                errs=audit(r,args.cap)
                for field,v in errs.items(): maximum[field]=max(maximum[field],v)
                indep["segments"]+=len(r["segments"])
                indep["episodes"]+=1
                indep["scheduled_releases"]+=r["cycles"]
                groups[(name,)+k].append(r)
        exp_methods=("HOP","QR_full","QR_prefix") if name=="instant" or args.cap==160 else METHODS
        exp_budgets=(200,) if name=="instant" else (50,100,200)
        assert seen=={(c,b,m,s) for c in condd for b in exp_budgets for m in exp_methods for s in range(100,112)}
        print(f"Verified {name}: {len(seen)} complete episodes.",flush=True)
    rows=[]
    comparisons=[]
    instant_pairs=[]
    samples=np.random.default_rng(20261109).integers(0,12,size=(10000,12))
    for k,grp in sorted(groups.items()):
        name,cond,budget,method=k
        prefix=dict(campaign=name,condition=cond,deadline_ms=budget,method=method)
        rows.append(dict(**prefix,**summarize(grp)))
        for reference in ("HOP","QR_full"):
            if reference!=method:
                comparisons.append(dict(**prefix,reference=reference,**paired(grp,groups[(name,cond,budget,reference)],samples)))
        if name=="episodes" and method in ("HOP","QR_full","QR_prefix"):
            comparisons.append(dict(**prefix,reference=f"{method}_instant",**paired(grp,groups[("instant",cond,200,method)],samples)))
        if name=="instant" and method!="QR_full":
            for r,q in zip(sorted(grp,key=lambda r:r["seed"]),sorted(groups[(name,cond,budget,"QR_full")],key=lambda r:r["seed"])):
                pa=r["plans"]
                pb=q["plans"]
                horizons_equal=all(a["T"]==b["T"] and a["accepted_horizons"]==b["accepted_horizons"] for a,b in zip(pa,pb))
                maxu=max(np.max(np.abs(np.asarray(a["u"])-b["u"])) for a,b in zip(r["segments"],q["segments"]))
                instant_pairs.append(dict(seed=r["seed"],condition=cond,method=method,reference="QR_full",
                    horizons_equal=horizons_equal,max_executed_input_diff=maxu,
                    max_state_diff=np.max(np.abs(np.asarray(r["states"])-q["states"])),
                    abs_cost_difference=abs(r["true_cost"]-q["true_cost"]),same_success=r["success"]==q["success"]))
    write(args.data/"summary.csv",[r for r in rows if r["campaign"]=="episodes"])
    write(args.data/"summary_instant.csv",[r for r in rows if r["campaign"]=="instant"])
    write(args.data/"paired.csv",comparisons)
    write(args.data/"instant_equivalence.csv",instant_pairs)
    (args.data/"verification.json").write_text(json.dumps(dict(counts=dict(indep),max_replay_error=dict(maximum)),indent=2)+"\n")


if __name__=="__main__":
    main()

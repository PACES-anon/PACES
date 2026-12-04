"""Check motor dispatch against exhaustive scanning, then summarize all request times."""
from collections import Counter
import gzip
import json
from pathlib import Path

from experiments.persson_ldl import problem
from experiments.persson_ldl.verify import write_csv
from . import api,bench,cohort

np=bench.np


def load(data):
    meta=json.loads((data/"manifest.json").read_text())
    items=cohort.inputs()
    repeat=meta["repeat"]
    if (meta["archive_sha256"]!=bench.previous.prior.file_digest(data/bench.RAW)
        or meta["sources"]!=bench.sources() or meta["settings"]!=api.SETTINGS
        or meta["inputs"]!=[bench.previous.prior.model_input(i,v) for i,v in enumerate(items)]
        or meta["modes"]!=(["window","fast"] if repeat else list(cohort.METHODS))):
        raise ValueError("Source, archive, settings, model or states differ")
    with gzip.open(data/bench.RAW,"rt") as fp:
        rows=list(map(json.loads,fp))
    if [(r["index"],r["mode"],r["repeat"]) for r in rows]!=cohort.schedule(repeat):
        raise ValueError("Missing paired requests or changed schedule")
    return meta,items,rows


def physical(item,row):
    maximum=0.
    for prefix in ("","search_"):
        queue=np.asarray(row[prefix+"queue"])
        controls=np.asarray(row[prefix+"controls"])
        if any(bench.previous.array_digest(row[prefix+name])!=row[prefix+name+"_sha256"]
               for name in ("queue","controls")):
            raise ValueError("Control digest mismatch")
        value, regenerated=problem.recover(item,row["T"],controls)
        if not np.allclose(regenerated,queue,rtol=0.,atol=1e-10):
            raise ValueError("Control vector does not recover archived motor queue")
        maximum=max(maximum,abs(value-row[prefix+"J"]),
                    abs(problem.validate_queue(item,row["T"],queue)-value))
    if maximum>1e-8*max(1.,abs(row["J"])):
        raise ValueError("Cost replay failed")
    return maximum


def check(item,row,ref):
    valid=row["status"]==ref["status"]==1 and row["failed_candidates"]==ref["failed_candidates"]==0
    result=dict(index=row["index"],mode=row["mode"],repeat=row["repeat"],complete=valid,
                same_horizon=False,canonical_exact=False,canonical_cost_error=None,
                canonical_motor_delta_n=None,raw_motor_delta_n=None,raw_cost_error=None,
                physical_replay_error=None,bounds_checked=0,illegal_exclusions=0,
                max_bound_excess=0.,max_candidate_relative_delta=None)
    if not valid:
        return result
    h=row["T"]
    case=item.case
    domain=set(range(case.first,case.cap+1))
    full={int(t):v for t,v in ref["candidates"].items()}
    visited={int(t):v for t,v in row["candidates"].items()}
    if set(full)!=domain or any(v is None for v in full.values()) or not visited or set(visited)-domain:
        raise ValueError("Partial exhaustive native curve")
    if (row["qps"]!=row["search_qps"]+row["final_qps"] or row["search_qps"]<len(visited)
            or row["search_qps"]!=len(row["native_horizons"]) or
            row["search_qps"]>len(visited) and not row["fallback"]):
        raise ValueError("Candidate accounting mismatch")
    if (not (0<row["search_ns"]<=row["elapsed_ns"]<=row["wall_ns"]) or
            min(row["certificate_ns"],row["native_ns"],row["native_iterations"])<0):
        raise ValueError("Invalid elapsed time or work")
    minimum=min(visited.items(),key=lambda p:(p[1],p[0]))
    if minimum[0]!=h or (not row["fallback"] and row["search_J"]!=minimum[1]):
        raise ValueError("Wrong minimum of visited costs")
    same=h==ref["T"]
    result["physical_replay_error"]=physical(item,row)
    result["same_horizon"]=same
    result["canonical_exact"]=(same and row["J"]==ref["J"] and all(
        row[name+"_sha256"]==ref[name+"_sha256"] for name in ("controls","queue")))
    result["canonical_cost_error"]=abs(row["J"]-ref["J"])
    result["raw_cost_error"]=abs(row["search_J"]-ref["search_J"])
    if same:
        for tag,label in (("","canonical_motor_delta_n"),("search_","raw_motor_delta_n")):
            result[label]=float(np.max(np.abs(np.asarray(row[tag+"queue"])-ref[tag+"queue"])))
    result["max_candidate_relative_delta"]=max(abs(v-full[t])/max(1.,abs(full[t])) for t,v in visited.items())

    guard=bench.previous.prior.GUARD
    illegal=0
    checks=0
    excess=0.
    def audit_floor(bound,reference):
        nonlocal checks,excess
        if bound is not None:
            checks+=1
            excess=max(excess,bound-reference)
            if bound>reference+1e-8*max(1.,abs(reference)):
                raise ValueError(f"Invalid lower bound for input {row['index']}")
    if row["mode"] in ("fast","ordering"):
        floors = {int(t):v for t,v in row["lower"].items()}
        if floors.keys()!=domain:
            raise ValueError("Incomplete individual lower bounds")
        for t,value in floors.items():
            audit_floor(value,full[t])
            if t not in visited and (value is None or value<=row["search_J"]+guard*max(1.,abs(row["search_J"]))):
                illegal+=1
    elif row["mode"]=="window":
        head={int(t):v for t,v in row["head_floors"].items()}
        if head.keys()!=domain:
            raise ValueError("Incomplete head certificate")
        for t,value in head.items():
            audit_floor(value,full[t])
            if t<row["head_first"] and (value is None or value<=row["head_upper"]+guard*max(1.,abs(row["head_upper"]))):
                illegal+=1
        for t,value in row["suffix"].items():
            audit_floor(value,min(v for k,v in full.items() if k>int(t)))
        end=max(visited)
        if set(visited)!=set(range(row["head_first"],end+1)):
            raise ValueError("Wrong native candidate order")
        if end<case.cap:
            stop=row["suffix"][str(end)]
            illegal+=int(stop is None or stop<=row["search_J"]+guard*max(1.,abs(row["search_J"])))
    elif set(visited)!=domain:
        raise ValueError("Incomplete full search")
    result.update(bounds_checked=checks,max_bound_excess=excess,illegal_exclusions=illegal)
    return result


def statistics(meta,rows,checks):
    methods=meta["modes"]
    index={(r["index"],r["mode"],r["repeat"]):r for r in rows}
    count=len(meta["inputs"])
    reps=2 if meta["repeat"] else 4
    aggregates,orders,pairs=[],[],[]
    draws=np.random.default_rng(20261115).integers(0,count//2,(10000,count//2))
    resample=np.stack([2*draws,2*draws+1],axis=-1).reshape(10000,count)
    by_policy={}
    for m in methods:
        groups=[[index[i,m,n] for n in range(1,reps+1)] for i in range(count)]
        timed=[r for group in groups for r in group]
        elapsed=np.array([[r["wall_ns"]*1e-6 for r in group] for group in groups])
        med=np.median(elapsed,axis=1)
        by_policy[m]=(elapsed,med)
        p95=float(np.percentile(med,95))
        pooled=float(np.percentile(elapsed,95))
        quarter=np.percentile(elapsed,95,axis=0)
        successful=all(r["canonical_exact"] and r["complete"] and not r["illegal_exclusions"] for r in checks if r["mode"]==m)
        output=dict(mode=m,inputs=count,repeats=reps,requests=len(timed),
                    successes=sum(r["status"]==1 and not r["failed_candidates"] for r in timed),
                    fallback_requests=sum(r.get("fallback",False) for r in timed),
                    search_qps=sum(g[0].get("search_qps",0) for g in groups),
                    dispatch_qps=sum(g[0].get("qps",0) for g in groups),
                    total_iterations=sum(g[0].get("native_iterations",0) for g in groups),
                    witness_horizons=sum(g[0].get("witness_horizons",0) for g in groups),
                    p50_ms=float(np.median(med)),p95_ms=p95,pooled_p95_ms=pooled,
                    worst_order_p95_ms=float(max(quarter)),
                    within_50ms=sum(r["status"]==1 and r["failed_candidates"]==0 and r["wall_ns"]<=50_000_000 for r in timed),
                    within_100ms=sum(r["status"]==1 and r["failed_candidates"]==0 and r["wall_ns"]<=100_000_000 for r in timed),
                    target_met=bool(p95<50 and pooled<50 and np.all(quarter<50) and successful))
        for key in ("search_ns","certificate_ns","native_ns"):
            values=np.array([[r.get(key,np.nan)*1e-6 for r in group] for group in groups])
            per_input=np.nanmedian(values,axis=1)
            output["median_"+key[:-3]+"_ms"]=float(np.nanmedian(per_input))
            output["p95_"+key[:-3]+"_ms"]=float(np.nanpercentile(per_input,95))
        aggregates.append(output)
        for order,p in enumerate(quarter,1):
            orders.append(dict(mode=m,order=order,requests=count,p95_ms=float(p),
                               on_time=sum(g[order-1]["wall_ns"]<=50_000_000 and g[order-1]["status"]==1 for g in groups)))
    for m in methods:
        if m=="fast":
            continue
        a,am=by_policy[m]; b,bm=by_policy["fast"]
        diff=np.percentile(am,95)-np.percentile(bm,95)
        boot=np.percentile(am[resample],95,axis=1)-np.percentile(bm[resample],95,axis=1)
        low,high=np.percentile(boot,[2.5,97.5])
        pairs.append(dict(baseline=m,mode="fast",p95_saving_ms=diff,
                          p95_saving_pct=100*diff/np.percentile(am,95),
                          median_paired_saving_ms=float(np.median(am-bm)),
                          faster_all_orders=sum(np.all(a>b,axis=1)),faster_orders=int(np.sum(
                              np.percentile(b,95,axis=0)<np.percentile(a,95,axis=0))),
                          sensitivity_low_ms=low,sensitivity_high_ms=high))
    return aggregates,orders,pairs


def verify(data,out,primary=None):
    meta,items,rows=load(data)
    refs={r["index"]:r for r in rows if r["mode"]=="full" and r["repeat"]==1}
    primary_rows=None
    if meta["repeat"]:
        if primary is None:
            raise ValueError("Repeat requires associated complete primary archive")
        full,other,primary_rows=load(primary)
        if full["archive_sha256"]!=meta["primary_archive_sha256"] or full["inputs"]!=meta["inputs"]:
            raise ValueError("Incorrect primary archive")
        refs={r["index"]:r for r in primary_rows if r["mode"]=="full" and r["repeat"]==1}
    if len(refs)!=len(items):
        raise ValueError("Missing exhaustive input")
    checks=[check(items[r["index"]],r,refs[r["index"]]) for r in rows]
    if primary_rows is not None:
        prior={(r["index"],r["mode"]):r for r in primary_rows if r["repeat"]==1}
        for r,c in zip(rows,checks,strict=True):
            cmp=prior[r["index"],r["mode"]]
            c["primary_method_exact"]=(r["status"]==1 and r["T"]==cmp["T"] and r["J"]==cmp["J"] and r["queue_sha256"]==cmp["queue_sha256"])
    out.mkdir(parents=True,exist_ok=True)
    aggregate,orders,pairs=statistics(meta,rows,checks)
    for filename,records in (("requests_audit",checks),("summary",aggregate),("by_order",orders),("paired",pairs)):
        write_csv(out/(filename+".csv"),records)
    report=dict(requests=len(rows),inputs=len(items),complete=sum(r["complete"] for r in checks),
                matching_horizon=sum(r["same_horizon"] for r in checks),exact_canonical=sum(r["canonical_exact"] for r in checks),
                bounds_checked=sum(r["bounds_checked"] for r in checks),illegal_exclusions=sum(r["illegal_exclusions"] for r in checks),
                max_bound_excess=max(r["max_bound_excess"] for r in checks),
                max_raw_motor_error_n=max((r["raw_motor_delta_n"] for r in checks if r["raw_motor_delta_n"] is not None),default=None),
                max_raw_cost_delta=max((r["raw_cost_error"] for r in checks if r["raw_cost_error"] is not None),default=None),
                max_physical_replay_error=max((r["physical_replay_error"] for r in checks if r["physical_replay_error"] is not None),default=None),
                target_met=next(r["target_met"] for r in aggregate if r["mode"]=="fast"),
                archive_sha256=meta["archive_sha256"])
    (out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report))
    if report["exact_canonical"]!=len(rows) or report["illegal_exclusions"]:
        raise ArithmeticError("Decision or canonical dispatch agreement failed")


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("data","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--primary",type=Path)
    args=cli.parse_args()
    verify(args.data,args.out,args.primary)

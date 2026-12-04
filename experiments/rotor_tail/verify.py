"""Audit certified head and suffix exclusions, native histories and canonical motor dispatch."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

from experiments.persson_ldl import bench as prior, problem
from experiments.persson_ldl.verify import write_csv
from . import bench, cohort

np = prior.np
HEAD_MODES = ("window_old","window","restart_full")
SUFFIX_MODES = ("previous","tightened","window_old","window")
PAIRINGS = (("full","previous"),("full","tightened"),("full","restart_full"),
            ("full","window_old"),("full","window"),("previous","tightened"),
            ("previous","window_old"),("previous","window"),("window_old","window"),
            ("restart_full","window"),("tightened","window"))


def load(data):
    meta=json.loads((data/"manifest.json").read_text())
    items=cohort.inputs()
    if (meta["sources"]!=bench.sources() or meta["archive_sha256"]!=prior.file_digest(data/bench.RAW)
            or meta["inputs"]!=[prior.model_input(i,x) for i,x in enumerate(items)]
            or meta["methods"]!=list(cohort.METHODS) or meta["settings"]!=prior.SETTINGS["rotor"]
            or meta["guard"]!=prior.GUARD or meta["repetitions"]!=4):
        raise ValueError("Study inputs, archive, source or method settings changed")
    with gzip.open(data/bench.RAW,"rt") as f:
        rows=list(map(json.loads,f))
    if [(r["index"],r["mode"],r["repeat"]) for r in rows]!=cohort.schedule(len(items)):
        raise ValueError("Incomplete or reordered paired schedule")
    return items,rows,meta


def maxdiff(a,b):
    return float(np.max(np.abs(np.asarray(a)-b)))


def check_queues(item,r):
    solved=[c for c in r["candidates"] if c["J"] is not None]
    if r["failed_candidates"]!=len(r["candidates"])-len(solved):
        raise ValueError("Failure count differs from trace")
    if not solved:
        if r["J"] is not None or r["queue"] is not None:
            raise ValueError("All native candidates unresolved")
        return None,None
    win=min(solved,key=lambda c:(c["J"],c["T"]))
    if (win["T"],win["J"])!=(r["T"],r["J"]):
        raise ValueError("Incorrect minimum among visited candidates")
    controls=np.asarray(r["controls"])
    if bench.array_digest(controls)!=win["control_sha256"] or bench.array_digest(r["queue"])!=r["queue_sha256"]:
        raise ValueError("Winning control or motor queue digest mismatch")
    cost,queue=problem.recover(item,r["T"],controls)
    raw_error=abs(problem.validate_queue(item,r["T"],r["queue"])-r["J"])
    if not np.array_equal(queue,r["queue"]) or not math.isclose(cost,r["J"],rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError("Original queue differs from winning raw controls")
    dispatch=r["canonical"]
    if r["dispatch_total_ns"]!=r["wall_ns"]+dispatch["wall_ns"] or dispatch["wall_ns"]<=0 or dispatch["T"]!=r["T"]:
        raise ValueError("Canonical dispatch time or horizon mismatch")
    if dispatch["status"]!=1 or dispatch["error"] is not None:
        return raw_error,None
    dc,dq=problem.recover(item,r["T"],dispatch["controls"])
    canon_error=abs(problem.validate_queue(item,r["T"],dispatch["queue"])-dispatch["J"])
    if not np.array_equal(dq,dispatch["queue"]) or not math.isclose(dc,dispatch["J"],rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError("Canonical queue differs from its fresh winning solve")
    for err in (raw_error,canon_error):
        if err>prior.COST_RTOL*max(1.,abs(cost)):
            raise ValueError("Physical replay changed the objective")
    return raw_error,canon_error


def check_head(item,row,ref,expected):
    case=item.case
    if expected is None:
        if row["head_first"]!=case.first or row["head_floors"] or row["anchor_controls"] is not None:
            raise ValueError("Unexpected head exclusion")
        return 0,0.
    first,upper=row["head_first"],row["head_upper"]
    anchor_cost,_=problem.recover(item,case.cap,row["anchor_controls"])
    if (not math.isfinite(upper) or upper<anchor_cost-1e-12*max(1.,abs(upper))
            or not math.isclose(upper,expected.upper,rel_tol=1e-10,abs_tol=1e-10)
            or not np.allclose(row["anchor_controls"],expected.anchor_controls,rtol=0.,atol=1e-10)
            or first!=expected.first):
        raise ValueError("Head computation did not reproduce its feasible anchor")
    costs={c["T"]:c["J"] for c in ref["candidates"]}
    floors=row["head_floors"]
    if set(map(int,floors))!=set(range(case.first,case.cap+1)):
        raise ValueError("Incomplete horizon-floor domain")
    rejected=0
    excess=0.
    for h in range(case.first,case.cap+1):
        floor=floors[str(h)]
        check=prior.finite(expected.floors[h])
        if (check is None)!=(floor is None) or (check is not None and not math.isclose(check,floor,abs_tol=1e-8,rel_tol=1e-10)):
            raise ValueError("Archived head floor differed on replay")
        if floor is not None and costs[h] is not None:
            excess=max(excess,floor-costs[h])
            if floor > costs[h]+prior.COST_RTOL*max(1.,abs(costs[h])):
                raise ValueError("Motor head bound above exhaustive feasible cost")
        if h<first:
            if floor is None or not floor>upper+prior.GUARD*max(1.,abs(upper)):
                raise ValueError("Leading candidate excluded without strict head bound")
            rejected+=1
    return rejected,excess


def check_sweep(item,r,ref,tape,head):
    case,mode=item.case,r["mode"]
    first=r["head_first"] if mode in ("window","window_old") else case.first
    visited=r["candidates"]
    hs=[v["T"] for v in visited]
    if not hs or hs!=list(range(first,hs[-1]+1)) or hs[-1]>case.cap or len(hs)!=r["qps"]:
        raise ValueError("Invalid sweep interval")
    components=[r[k] for k in ("setup_ns","native_solve_ns","teardown_ns","certificate_ns","recovery_ns","bookkeeping_ns")]
    if min(components)<0 or sum(components)!=r["wall_ns"] or r["wall_ns"]<=0:
        raise ValueError("Inconsistent request timing")
    if mode in ("full","restart_full") and (hs[-1]!=case.cap or r["suffix_bounds"]):
        raise ValueError("Truncated exhaustive sweep")
    starts={first}
    if mode=="restart_full":
        starts.add(r["head_first"])
    if [v["recursive_updates"] for v in visited]!=[int(h not in starts) for h in hs]:
        raise ValueError("Unexpected native decomposition or update")
    if r["failed_candidates"] and hs[-1]!=case.cap:
        raise ValueError("An unresolved candidate permitted suffix stopping")
    cert_mode={"window":"tightened","window_old":"previous"}.get(mode,mode)
    certificate=bench.make_certificate(item,cert_mode) if mode in SUFFIX_MODES else None
    if list(map(int,r["suffix_bounds"]))!=([h for h in hs if h<case.cap] if certificate is not None else []):
        raise ValueError("Missing chronological bound")
    costs={v["T"]:v["J"] for v in ref["candidates"]}
    incumbent=math.inf
    failed=checks=individual_checks=0
    max_excess=individual_excess=0.
    for c in visited:
        t=c["T"]
        if c["status"]!=1 or c["error"] is not None:
            failed+=1
            if c["J"] is not None:
                raise ValueError("Failed solve has a candidate cost")
        else:
            if not math.isfinite(c["J"]) or any(c[k] is None for k in ("primal_residual","dual_residual")):
                raise ValueError("Missing native solve diagnostics")
            incumbent=min(incumbent,c["J"])
        if certificate is None or t==case.cap:
            continue
        raw=tape.get(t)
        uses_raw=cert_mode=="tightened"
        if uses_raw and not failed and (raw is None or bench.array_digest(raw)!=c["control_sha256"]):
            raise ValueError("Adaptive proof inputs differ from retained native trajectory")
        bound=r["suffix_bounds"][str(t)]
        fresh=None if failed else bench.read_bound(certificate,cert_mode,t,raw,c["J"],incumbent)
        if (fresh is None)!=(bound is None) or (fresh is not None and not math.isclose(fresh,bound,abs_tol=1e-8,rel_tol=1e-10)):
            raise ValueError("Adaptive certificate differs on replay")
        if cert_mode=="tightened" and not failed:
            for h in range(t+1,case.cap+1):
                bound_h=certificate.individual(h)
                if math.isfinite(bound_h) and costs[h] is not None:
                    individual_checks+=1
                    individual_excess=max(individual_excess,bound_h-costs[h])
                    if bound_h>costs[h]+prior.COST_RTOL*max(1.,abs(costs[h])):
                        raise ValueError("Transferred motor floor exceeds an exhaustive feasible cost")
        later=[v for h,v in costs.items() if h>t]
        if bound is not None and all(v is not None for v in later):
            exact=min(later)
            checks+=1
            max_excess=max(max_excess,bound-exact)
            if bound>exact+prior.COST_RTOL*max(1.,abs(exact)):
                raise ValueError("Suffix bound exceeded the least later feasible cost")
        can_stop = not failed and bound is not None and bound>incumbent+prior.GUARD*max(1.,abs(incumbent))
        if can_stop!=(t==hs[-1] and t<case.cap):
            raise ValueError("Archived stopping decision was not reproduced")
    head_excluded,head_excess=check_head(item,r,ref,head)
    return dict(head_excluded=head_excluded,suffix_checks=checks,individual_checks=individual_checks,
                max_head_excess=head_excess,max_suffix_excess=max_excess,max_individual_excess=individual_excess)


def compare(r,ref):
    exact={c["T"]:c for c in ref["candidates"]}
    complete=not r["failed_candidates"] and not ref["failed_candidates"] and r["T"] is not None
    same_t=r["T"]==ref["T"] and r["T"] is not None
    raw=maxdiff(r["controls"],ref["controls"]) if same_t else None
    queue=maxdiff(r["queue"],ref["queue"]) if same_t else None
    cost=abs(r["J"]-ref["J"]) if r["J"] is not None and ref["J"] is not None else None
    common=[(c,exact[c["T"]]) for c in r["candidates"] if c["T"] in exact]
    common_error=max((abs(c["J"]-f["J"])/max(1.,abs(f["J"])) for c,f in common
                      if c["J"] is not None and f["J"] is not None),default=None)
    physical_ok=(complete and same_t and cost<=prior.COST_RTOL*max(1.,abs(ref["J"]))
                 and raw<=prior.QUEUE_ATOL and queue<=prior.QUEUE_ATOL)
    a,b=r["canonical"],ref["canonical"]
    canonical_ok=(same_t and a["J"] is not None and b["J"] is not None)
    canon_q=maxdiff(a["queue"],b["queue"]) if canonical_ok else None
    canon_u=maxdiff(a["controls"],b["controls"]) if canonical_ok else None
    canon_j=abs(a["J"]-b["J"]) if canonical_ok else None
    return dict(complete_pair=complete,matches_horizon=same_t,physical_agreement=bool(physical_ok),
                exact_cost=cost==0.,objective_delta=cost,raw_control_delta=raw,queue_delta=queue,
                exact_raw_control=raw==0.,exact_queue=queue==0.,common_candidate_rel_delta=common_error,
                common_control_hashes_match=all(a["control_sha256"]==b["control_sha256"] for a,b in common),
                common_native_match=all((a["iterations"],a["status"],a["error"])==(b["iterations"],b["status"],b["error"]) for a,b in common),
                canonical_cost_delta=canon_j,canonical_raw_delta=canon_u,canonical_queue_delta=canon_q,
                canonical_bitwise=canonical_ok and canon_q==0. and canon_u==0. and canon_j==0.)


def compare_times(rows, index):
    summary,orders,pairs=[],[],[]
    count=len(rows)//(4*len(cohort.METHODS))
    draws=np.random.default_rng(20261113).integers(0,count//2,(10000,count//2))
    samples=np.stack([2*draws,2*draws+1],axis=-1).reshape(len(draws),count)
    for price in ("all",.05,.2):
        ids=list(range(count)) if price=="all" else list(range(int(price==.2),count,2))
        times={}
        for mode in cohort.METHODS:
            groups=[[index[i,mode,n] for n in range(1,5)] for i in ids]
            primary=[g[0] for g in groups]
            raw=np.array([[r["wall_ns"]*1e-6 for r in g] for g in groups])
            dispatch=np.array([[r["dispatch_total_ns"]*1e-6 for r in g] for g in groups])
            times[mode]=raw,dispatch
            m=np.median(raw,axis=1)
            m_dispatch=np.median(dispatch,axis=1)
            qps=sum(r["qps"] for r in primary)
            row=dict(price=price,mode=mode,inputs=len(ids),qps=qps,
                     iterations=sum(sum(c["iterations"] for c in r["candidates"]) for r in primary),
                     retained_horizons_mean=qps/len(ids),early_stops=sum(r["candidates"][-1]["T"]<60 for r in primary),
                     head_skipped=sum(r["candidates"][0]["T"]-6 for r in primary),
                     suffix_skipped=sum(60-r["candidates"][-1]["T"] for r in primary),
                     first_factors=sum(sum(c["recursive_updates"]==0 for c in r["candidates"]) for r in primary),
                     p50_ms=float(np.median(m)),p95_ms=float(np.percentile(m,95)),pooled_p95_ms=float(np.percentile(raw,95)),
                     dispatch_qps=sum(r["canonical"]["T"] is not None for r in primary),
                     dispatch_iterations=sum(r["canonical"]["iterations"] for r in primary),
                     p50_dispatch_ms=float(np.median(m_dispatch)),p95_dispatch_ms=float(np.percentile(m_dispatch,95)))
            for name in ("setup","native_solve","teardown","certificate","recovery","bookkeeping"):
                med=np.median([[r[name+"_ns"]*1e-6 for r in g] for g in groups],axis=1)
                row["median_"+name+"_ms"]=float(np.median(med))
                row["p95_"+name+"_ms"]=float(np.percentile(med,95))
            summary.append(row)
            for n in range(4):
                orders.append(dict(price=price,mode=mode,repeat=n+1,p50_ms=float(np.median(raw[:,n])),
                                   p95_ms=float(np.percentile(raw[:,n],95)),
                                   p95_dispatch_ms=float(np.percentile(dispatch[:,n],95))))
        for old,new in PAIRINGS:
            for metric in ("ordinary","canonical"):
                k=int(metric=="canonical")
                a,b=times[old][k],times[new][k]
                m0,m1=np.median(a,axis=1),np.median(b,axis=1)
                p0,p1=float(np.percentile(m0,95)),float(np.percentile(m1,95))
                ordered=np.percentile(a,95,axis=0)-np.percentile(b,95,axis=0)
                if price=="all":
                    select=samples
                else:
                    select=draws
                delta=np.percentile(m0[select],95,axis=1)-np.percentile(m1[select],95,axis=1)
                lo,hi=np.percentile(delta,[2.5,97.5])
                pairs.append(dict(price=price,baseline=old,mode=new,metric=metric,inputs=len(ids),
                             baseline_p95_ms=p0,p95_ms=p1,p95_saving_ms=p0-p1,p95_saving_pct=100*(p0-p1)/p0,
                             paired_median_saving_ms=float(np.median(m0-m1)),orders_lower=int(sum(ordered>0)),
                             sensitivity_low_ms=float(lo),sensitivity_high_ms=float(hi),
                             timing_criterion_met=bool(np.all(ordered>0) and lo>0)))
    return summary,orders,pairs


def verify(data,out):
    from . import bounds, window
    items,rows,meta=load(data)
    problem.prepare(items)
    bounds.prepare(items)
    window.prepare(items)
    index={(r["index"],r["mode"],r["repeat"]):r for r in rows}
    tapes={}
    for i in range(len(items)):
        for mode in ("full","restart_full"):
            r=index[i,mode,1]
            tape={}
            for c,controls in zip(r["candidates"],r["candidate_controls"],strict=True):
                if controls is None and c["J"] is None:
                    continue
                a=np.asarray(controls,dtype="<f8")
                if a.shape!=(c["T"],4) or bench.array_digest(a)!=c["control_sha256"]:
                    raise ValueError("Incomplete trace of native motor increments")
                tape[c["T"]]=a
            tapes[i,mode]=tape
    heads={}
    audits=[]
    failures=[]
    for r in rows:
        i,mode,n=r["index"],r["mode"],r["repeat"]
        item=items[i]
        matching="restart_full" if mode=="window" else "full"
        ref=index[i,matching,n]
        original=index[i,"full",n]
        if mode in HEAD_MODES and (i,mode) not in heads:
            heads[i,mode]=(window.begin(item,mode="old") if mode=="window_old" else window.begin(item))
        raw_err,canon_err=check_queues(item,r)
        proof=check_sweep(item,r,ref,tapes[i,matching],heads.get((i,mode)))
        for comparator in dict.fromkeys((matching,"full")):
            comp=compare(r,index[i,comparator,n])
            matched_history=(mode in ("full","previous","tightened","window") and comparator==matching)
            if matched_history and (not comp["physical_agreement"] or not comp["common_control_hashes_match"]
                                    or not comp["common_native_match"] or comp["common_candidate_rel_delta"] is None
                                    or comp["common_candidate_rel_delta"]>prior.COST_RTOL):
                failures.append((i,mode,n,"matched_history"))
            if not comp["canonical_bitwise"] or not comp["matches_horizon"]:
                failures.append((i,mode,n,"horizon_or_dispatch"))
            audits.append(dict(index=i,label=r["label"],mode=mode,repeat=n,baseline=comparator,
                        matched_history=matched_history,raw_replay_error=raw_err,canonical_replay_error=canon_err,
                        **comp,**proof))
    out.mkdir(exist_ok=True,parents=True)
    summary,orders,pairs=compare_times(rows,index)
    for name,values in (("summary",summary),("by_order",orders),("paired",pairs),("requests_audit",audits)):
        write_csv(out/(name+".csv"),values)
    original=[r for r in audits if r["baseline"]=="full"]
    matched=[r for r in audits if r["matched_history"] and r["mode"]!="full"]
    result=dict(inputs=len(items),requests=len(rows),accurate_candidates=all(
        c["status"]==1 and c["error"] is None for r in rows for c in r["candidates"]),
        same_horizons_as_original=sum(r["matches_horizon"] for r in original),
        original_canonical_exact=sum(r["canonical_bitwise"] for r in original),
        matched_history_screens=len(matched),matched_history_exact=sum(
            r["exact_cost"] and r["exact_raw_control"] and r["exact_queue"] for r in matched),
        max_raw_vs_original=max((r["raw_control_delta"] for r in original if r["raw_control_delta"] is not None),default=None),
        max_queue_vs_original=max((r["queue_delta"] for r in original if r["queue_delta"] is not None),default=None),
        max_cost_vs_original=max((r["objective_delta"] for r in original if r["objective_delta"] is not None),default=None),
        verified_suffixes=sum(r["suffix_checks"] for r in original),
        verified_individual_bounds=sum(r["individual_checks"] for r in original),
        max_suffix_excess=max(r["max_suffix_excess"] for r in original),
        max_individual_excess=max(r["max_individual_excess"] for r in original),
        max_head_excess=max(r["max_head_excess"] for r in original),
        max_raw_replay_error=max((r["raw_replay_error"] for r in original if r["raw_replay_error"] is not None),default=None),
        max_dispatch_replay_error=max((r["canonical_replay_error"] for r in original if r["canonical_replay_error"] is not None),default=None),
        failed_checks=len(failures),archive_sha256=meta["archive_sha256"])
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
    if failures or not result["accurate_candidates"]:
        raise ArithmeticError(f"Prespecified checks failed; see {out/'requests_audit.csv'}")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    verify(a.data,a.out)

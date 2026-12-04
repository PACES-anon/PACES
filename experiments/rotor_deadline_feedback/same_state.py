"""Audit the full horizon choice at every recorded optimized-control observation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path

from experiments.persson_ldl import bench as baseline, problem
from experiments.persson_ldl.native import Sweep
from experiments.persson_ldl.verify import write_csv
from experiments.multistep_reach import flight
from experiments.rotor_feedback.run import relative
from experiments.rotor_tail.bench import dispatch_winner

np = baseline.np


@lru_cache(maxsize=1)
def template():
    case = replace(flight.cases()[0],price=.05)
    return case, problem.model_key(case)


def exhaustive(pair):
    key,x = pair
    base, model_hash = template()
    case = replace(base,x0=np.asarray(x,dtype=float))
    item = problem.Input("rotor",key,"feedback",case,model_hash)
    costs, failures = {}, {}
    winner, best, native_queue = None, np.inf, None
    try:
        with Sweep(case,**baseline.SETTINGS["rotor"]) as solver:
            for h in range(case.first,case.cap+1):
                solved = solver.solve(h)
                if solved["status"] != 1:
                    failures[h] = int(solved["status"])
                    continue
                try:
                    value,queue = problem.recover(item,h,solved["controls"])
                except (ValueError, ArithmeticError) as exc:
                    failures[h] = str(exc)
                    continue
                costs[h] = value
                if value < best:
                    best,winner,native_queue = value,h,queue.tolist()
    except (RuntimeError, ArithmeticError, ValueError) as exc:
        # An unsuccessful recursive update invalidates the remaining native workspace.
        for h in range(case.first,case.cap+1):
            if h not in costs and h not in failures:
                failures[h]=f"Unresolved recursive sweep: {exc}"
    try:
        final = dispatch_winner(item,winner)
    except (RuntimeError, ArithmeticError, ValueError) as exc:
        final = dict(J=None,queue=None,status=str(exc))
    return dict(key=key,x0=x,T=winner,J=None if winner is None else best,queue=native_queue,
                canonical_J=final["J"],canonical_queue=final["queue"],canonical_status=final["status"],
                candidate_costs=costs,candidate_failures=failures)


def diff_queue(a,b):
    if a is None or b is None:
        return None
    u, v = np.asarray(a), np.asarray(b)
    if u.shape != v.shape:
        return None
    return float(np.max(np.abs(u-v)))


def audit(data, out, jobs=1, expected=None):
    if jobs<1:
        raise ValueError("Worker count must be positive")
    raw = data/"episodes.jsonl.gz"
    manifest = json.loads((data/"manifest.json").read_text())
    digest = baseline.file_digest(raw)
    if digest != manifest["archive_sha256"]:
        raise ValueError("Feedback archive differs from the measured manifest")
    records,inputs = [], {}
    skipped_busy = 0
    with gzip.open(raw,"rt") as stream:
        for episode in map(json.loads,stream):
            if episode["mode"] != "fast":
                continue
            for plan in episode["plans"]:
                if plan["status"]=="busy":
                    skipped_busy += 1
                    continue
                x=relative(np.asarray(plan["state"],dtype=float))
                key=hashlib.sha256(np.ascontiguousarray(x,dtype="<f8").tobytes()).hexdigest()
                if key not in inputs:
                    inputs[key]=x.tolist()
                labels={k:episode[k] for k in ("phase","cohort","family","start","budget_ms")}
                records.append((key,labels,plan))
    if not inputs:
        raise ValueError("No attempted optimized-controller observations")
    if jobs==1:
        curves=list(map(exhaustive,inputs.items()))
    else:
        with ProcessPoolExecutor(max_workers=jobs,mp_context=multiprocessing.get_context("spawn")) as pool:
            curves=list(pool.map(exhaustive,inputs.items(),chunksize=2))
    by_key={c["key"]:c for c in curves}
    lines=[]
    for key,labels,p in records:
        c=by_key[key]
        ref_ok=not c["candidate_failures"] and c["canonical_status"]==1 and c["canonical_queue"] is not None
        value=p.get("J")
        canon_err = None if value is None or c["canonical_J"] is None else abs(value-c["canonical_J"])
        raw_err = None if value is None or c["J"] is None else abs(value-c["J"])
        dc=diff_queue(p.get("queue"),c["canonical_queue"])
        dr=diff_queue(p.get("queue"),c["queue"])
        same_t=p.get("T") is not None and p["T"]==c["T"]
        if not ref_ok:
            status="reference_incomplete"
        elif p["status"]=="error" or value is None:
            status="planner_error"
        elif not (same_t and dc is not None and dc<=baseline.QUEUE_ATOL and
                  canon_err<=baseline.COST_RTOL*max(1.,abs(c["canonical_J"]))):
            status="different"
        else:
            status="matched"
        lines.append(labels | dict(cycle=p["cycle"],release_status=p["status"],state_key=key,
                     outcome=status,selected_T=p.get("T"),exhaustive_T=c["T"],same_T=same_t,
                     raw_cost_delta=raw_err,raw_queue_delta_n=dr,canonical_cost_delta=canon_err,
                     canonical_queue_delta_n=dc,canonical_exact=same_t and dc==0. and canon_err==0.))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"same_state.csv",lines)
    with (out/"same_state_curves.jsonl.gz").open("wb") as f, gzip.GzipFile(
            fileobj=f,mode="wb",filename="",mtime=0,compresslevel=6) as archive:
        for c in curves:
            archive.write((json.dumps(c,allow_nan=False,separators=(",",":"))+"\n").encode())
    stats=dict(archive_sha256=digest,compared_releases=len(lines),skipped_busy=skipped_busy,
               distinct_inputs=len(curves),candidate_attempts=sum(len(c["candidate_costs"])+len(c["candidate_failures"]) for c in curves),
               unresolved_candidates=sum(len(c["candidate_failures"]) for c in curves),
               outcomes=dict(Counter(r["outcome"] for r in lines)),
               matching_horizons=sum(r["same_T"] for r in lines),canonical_exact=sum(r["canonical_exact"] for r in lines))
    for name in ("raw_cost_delta","raw_queue_delta_n","canonical_cost_delta","canonical_queue_delta_n"):
        stats["max_"+name]=max((r[name] for r in lines if r[name] is not None),default=None)
    (out/"same_state_audit.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats),flush=True)
    if expected is not None:
        published=json.loads((expected/"same_state_audit.json").read_text())
        fields=("archive_sha256","compared_releases","skipped_busy","distinct_inputs","candidate_attempts",
                "unresolved_candidates","outcomes","matching_horizons")
        if any(stats[field]!=published[field] for field in fields):
            raise ValueError("Published full-scan agreement or completeness counts changed")
    if stats["outcomes"].get("different",0):
        raise ArithmeticError("A completed full-scan comparison disagreed with the optimized return")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--expected",type=Path,help="Require published input, completion and agreement counts")
    args=cli.parse_args()
    audit(args.data,args.out,args.jobs,args.expected)

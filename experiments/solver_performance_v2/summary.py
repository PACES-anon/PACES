"""Audit archived v1/v2 timing pairs and actual versus omitted outer passes."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"solver_performance"))
from benchmark import write_csv

METHODS=("v1","v2")


def q(v,p):
    return float(np.percentile(v,p))


def compare_pair(a,b,ha,hb,schedule):
    if not all("U" in r for r in (a,b)):
        return {"ok":False,"error":"Missing solver/validation result"}
    if not all({"T","K","accepted"}<=r.keys() and r["T"]!="" for r in ha+hb):
        return {"ok":False,"error":"Offline pass record is incomplete"}
    na=len(a["attempted"]); nb=len(b["attempted"])
    accepted_a=[p["accepted"]=="True" for p in ha]
    accepted_b=[p["accepted"]=="True" for p in hb]
    histories=True
    for rs,record,flags in ((ha,a,accepted_a),(hb,b,accepted_b)):
        histories &= ([int(r["T"]) for r in rs]==record["attempted"] and
                      [int(r["K"]) for r in rs]==record["scanned"] and
                      [int(r["T"]) for r,acc in zip(rs,flags) if acc]==record["accepted"])
    shared=(na==schedule and 0<nb<=na and a["attempted"][:nb]==b["attempted"]
            and a["scanned"][:nb]==b["scanned"] and accepted_a[:nb]==accepted_b)
    suffix_ok=True
    if nb<na:
        suffix_ok=(bool(hb) and not accepted_b[-1] and not any(accepted_a[nb:]) and
                   all(t==b["attempted"][-1] for t in a["attempted"][nb:]) and
                   all(k==b["scanned"][-1] for k in a["scanned"][nb:])) if nb else False
    same_T=a["T"]==b["T"]
    out=dict(T_equal=same_T,accepted_horizons_equal=a["accepted"]==b["accepted"],
             attempted_histories_identical=a["attempted"]==b["attempted"],
             scanned_histories_identical=a["scanned"]==b["scanned"],offline_history_matches_timed=histories,
             shared_T_K_and_accepts_match=shared,omitted_v1_suffix_verified=suffix_ok,
             skipped_outer_passes=na-nb,
             raw_states_identical=(a["X"]==b["X"]),raw_controls_identical=(a["U"]==b["U"]),
             abs_input_effort_difference=abs(a["input_effort"]-b["input_effort"]),
             abs_cost_difference=abs(a["cost"]-b["cost"]),
             max_replay_error=max(a["replay_state_error"],b["replay_state_error"]),
             bounds_ok=bool(a["within_actuator_bounds"] and b["within_actuator_bounds"]))
    for z in ("X","U"):
        out["max_abs_"+z]=float(np.max(abs(np.asarray(a[z])-b[z]))) if same_T else None
    out["within_numeric_tolerance"]=(same_T and max(out["max_abs_X"],out["max_abs_U"],out["max_replay_error"])<=1e-8
        and out["abs_cost_difference"]<=1e-8*max(1.,abs(a["cost"]))
        and out["abs_input_effort_difference"]<=1e-8*max(1.,abs(a["input_effort"])))
    out["counts_consistent"]=(a["stages"]==sum(a["scanned"]) and
        b["stages"]==b.get("jacobian_evaluations") and
        sum(b["scanned"])-b["stages"]==b.get("jacobian_cache_hits") and
        schedule-len(b["scanned"])==b.get("passes_skipped"))
    out["ok"]=all((out["T_equal"],out["accepted_horizons_equal"],histories,shared,suffix_ok,
                   out["within_numeric_tolerance"],out["bounds_ok"],out["counts_consistent"]))
    return out


def summarize(source,dest=None):
    dest=source if dest is None else dest
    dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(source/"attempts.jsonl.gz","rt") as f:
        trials=list(map(json.loads,f))
    index={(r["group"],r["case"],r["method"],r["rep"]):r for r in trials}
    assert len(index)==len(trials)==336
    by_outer=defaultdict(list)
    with (source/"outer_history.csv").open() as f:
        for r in csv.DictReader(f):
            by_outer[r["group"],r["case"],r["method"]].append(r)
    with (source/"local_v2.csv").open() as f:
        local=list(csv.DictReader(f))
    pairs=[]; per_input=[]; summary={}
    for g,n,schedule in (("flight",8,16),("docking",48,2)):
        keys=list(dict.fromkeys(r["case"] for r in trials if r["group"]==g))
        assert len(keys)==n
        for idx,key in enumerate(keys):
            per=dict(group=g,case=key)
            for m in METHODS:
                group=[index[g,key,m,i] for i in range(3)]
                assert all(r["slot"]==(idx+r["rep"]+(m=="v2"))%2 for r in group)
                for kind in ("wall","cpu"):
                    per[f"{m}_{kind}_ms"]=float(np.median([a[f"{kind}_ns"] for a in group]))/1e6
                counters={"dynamics_calls":lambda r:r["calls"],"jacobian_pairs":lambda r:r["stages"],
                          "scanned_stages":lambda r:sum(r["scanned"]),"outer_passes":lambda r:len(r["scanned"])}
                for field,fn in counters.items():
                    counts=[fn(a) for a in group if "U" in a]
                    per[m+"_"+field]=int(np.median(counts)) if counts else None
                per[m+"_errors"]=sum("U" not in r for r in group)
            for kind in ("wall","cpu"):
                per[f"paired_{kind}_speedup"]=per[f"v1_{kind}_ms"]/per[f"v2_{kind}_ms"]
            for rep in range(3):
                results=compare_pair(index[g,key,"v1",rep],index[g,key,"v2",rep],
                    by_outer[g,key,"v1"],by_outer[g,key,"v2"],schedule)
                pairs.append(dict(group=g,case=key,rep=rep,**results))
            per_input.append(per)
        rs=[r for r in per_input if r["group"]==g]
        ps=[r for r in pairs if r["group"]==g]
        loc=[r for r in local if r["group"]==g]
        ratios=[r["paired_wall_speedup"] for r in rs]
        counts=lambda name:sum(bool(p.get(name)) for p in ps)
        local_ok=lambda r: all(r.get(k)=="True" for k in ("strict_margin_met","matched_optimum","matched_termination","numerically_valid"))
        data=dict(inputs=n,timed_attempts=6*n,matched_pairs=3*n,faster_input_medians=sum(v>1 for v in ratios),
            wall_ratio_median=q(ratios,50),wall_ratio_min=min(ratios),wall_ratio_max=max(ratios),
            cpu_ratio_median=q([r["paired_cpu_speedup"] for r in rs],50),
            passed_pairs=counts("ok"),shared_history_matches=counts("shared_T_K_and_accepts_match"),
            accepted_history_matches=counts("accepted_horizons_equal"),raw_T_histories_identical=counts("attempted_histories_identical"),
            raw_K_histories_identical=counts("scanned_histories_identical"),omitted_suffix_verified=counts("omitted_v1_suffix_verified"),
            bitwise_value_equal_states=counts("raw_states_identical"),bitwise_value_equal_controls=counts("raw_controls_identical"),
            pairs_within_tolerance=counts("within_numeric_tolerance"),finite_bounds_ok=counts("bounds_ok"),
            local_models_checked=len(loc),local_models_matching_all_checks=sum(local_ok(r) for r in loc))
        for k in ("max_abs_X","max_abs_U","max_replay_error","abs_cost_difference","abs_input_effort_difference"):
            data[k]=max((r[k] for r in ps if r.get(k) is not None),default=None)
        for k in ("abs_J_difference","abs_LB_difference"):
            data[k]=max((float(r[k]) for r in loc if r.get(k)),default=None)
        for m in METHODS:
            data[f"{m}_errors"]=sum(r[m+"_errors"] for r in rs)
            for kind in ("wall","cpu"):
                ms=[r[f"{m}_{kind}_ms"] for r in rs]
                data[f"{m}_{kind}_median_ms"]=q(ms,50)
                data[f"{m}_{kind}_p95_ms"]=q(ms,95)
            for field in ("dynamics_calls","jacobian_pairs","scanned_stages","outer_passes"):
                vals=[r[m+"_"+field] for r in rs]
                data[f"{m}_{field}_once"]=sum(vals) if None not in vals else None
        data["all_executed_v2_models_audited"]=(len(loc)==data["v2_outer_passes_once"])
        summary[g]=data
    write_csv(dest/"per_input.csv",per_input)
    write_csv(dest/"paired_checks.csv",pairs)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path)
    opts=p.parse_args()
    summarize(opts.data,opts.out)

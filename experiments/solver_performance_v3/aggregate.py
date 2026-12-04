"""Build case and paired numerical summaries from the frozen timing and local-audit files."""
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
METHODS=("v2","v3")
LOCAL_CHECKS=("strict_margin_met","matched_optimum","matched_termination","numerically_valid")


def compare(a,b,ha,hb,schedule):
    if any("U" not in r for r in (a,b)):
        return dict(verified=False,reason="solver or validation error")
    offline=True
    counters=True
    flags=[]
    for r,h in ((a,ha),(b,hb)):
        valid=all(p.get("T") and p.get("K") and p.get("accepted") for p in h)
        if not valid:
            return dict(verified=False,reason="offline local model capture error")
        accepted=[p["accepted"]=="True" for p in h]
        flags.append(accepted)
        offline &= (r["attempted"]==[int(p["T"]) for p in h] and r["scanned"]==[int(p["K"]) for p in h]
                    and r["accepted"]==[int(p["T"]) for p,act in zip(h,accepted) if act])
        c=r["counters"]
        consistency={"jacobian_evaluations":r["stages"],"jacobian_cache_hits":sum(r["scanned"])-r["stages"],
                     "passes_skipped":schedule-len(r["attempted"])}
        counters &= (0<=r["stages"]<=sum(r["scanned"]) and all(c[k]==v for k,v in consistency.items() if k in c))
        dispatch=r["native_dispatch"]
        if r["method"]=="v3":
            counters &= (sum(dispatch.values())==len(h) and
                         dispatch["native"]==sum(int(p["native_calls"]) for p in h) and
                         dispatch["scipy"]==sum(int(p["native_fallbacks"]) for p in h))
        else:
            counters &= sum(dispatch.values())==0
    same_t=a["T"]==b["T"]
    pd=dict(final_T_equal=same_t,attempted_equal=a["attempted"]==b["attempted"],scanned_equal=a["scanned"]==b["scanned"],
            acceptance_flags_equal=flags[0]==flags[1],accepted_horizons_equal=a["accepted"]==b["accepted"],
            both_offline_histories_match_timed=offline,counters_consistent=counters,
            bounds_ok=bool(a["within_actuator_bounds"] and b["within_actuator_bounds"]),
            exact_X=a["X"]==b["X"],exact_U=a["U"]==b["U"],abs_cost_error=abs(a["cost"]-b["cost"]),
            abs_input_effort_error=abs(a["input_effort"]-b["input_effort"]),
            max_state_replay_error=max(a["replay_state_error"],b["replay_state_error"]))
    for field in ("X","U"):
        pd["max_abs_"+field]=float(np.max(abs(np.asarray(a[field])-b[field]))) if same_t else None
    pd["within_tolerance"]=bool(same_t and max(pd["max_abs_X"],pd["max_abs_U"],pd["max_state_replay_error"])<=1e-8
        and pd["abs_cost_error"]<=1e-8*max(1.,abs(a["cost"]))
        and pd["abs_input_effort_error"]<=1e-8*max(1.,abs(a["input_effort"])))
    pd["verified"]=all(pd[k] for k in ("final_T_equal","attempted_equal","scanned_equal","acceptance_flags_equal",
        "accepted_horizons_equal","both_offline_histories_match_timed","counters_consistent","bounds_ok","within_tolerance"))
    return pd


def summarize(source,dest=None):
    dest=source if dest is None else dest
    dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(source/"attempts.jsonl.gz","rt") as f:
        trials=list(map(json.loads,f))
    index={(r["group"],r["case"],r["method"],r["rep"]):r for r in trials}
    assert len(index)==len(trials)==336
    with (source/"local_audit.csv").open() as f:
        loc=list(csv.DictReader(f))
    bycase=defaultdict(list)
    for r in loc:
        bycase[r["group"],r["case"],r["method"]].append(r)
    cases=[]; pairs=[]; report={}
    for g,n,passes in (("flight",8,16),("docking",48,2)):
        ids=list(dict.fromkeys(r["case"] for r in trials if r["group"]==g))
        assert len(ids)==n
        for i,k in enumerate(ids):
            s=dict(group=g,case=k)
            for m in METHODS:
                runs=[index[g,k,m,j] for j in range(3)]
                assert all(r["slot"]==(i+r["rep"]+(m=="v3"))%2 for r in runs)
                s[m+"_failed_attempts"]=sum("U" not in r for r in runs)
                for kind in ("wall","cpu"):
                    s[f"{m}_{kind}_ms"]=float(np.median([r[kind+"_ns"] for r in runs]))/1e6
                stats={"calls":lambda r:r["calls"],"jacobians":lambda r:r["stages"],
                       "scans":lambda r:sum(r["scanned"]),"passes":lambda r:len(r["scanned"])}
                for field,fn in stats.items():
                    vals=[fn(r) for r in runs if "U" in r]
                    s[m+"_"+field]=int(np.median(vals)) if vals else None
            for kind in ("wall","cpu"):
                s[f"paired_{kind}_speedup"]=s[f"v2_{kind}_ms"]/s[f"v3_{kind}_ms"]
            cases.append(s)
            for j in range(3):
                p=compare(index[g,k,"v2",j],index[g,k,"v3",j],bycase[g,k,"v2"],bycase[g,k,"v3"],passes)
                pairs.append(dict(group=g,case=k,rep=j,**p))
        gr=[s for s in cases if s["group"]==g]
        pr=[s for s in pairs if s["group"]==g]
        ratios=[s["paired_wall_speedup"] for s in gr]
        group=dict(inputs=n,timed_attempts=n*6,matched_pairs=n*3,faster_input_medians=sum(v>1 for v in ratios),
                   slower_input_medians=sum(v<1 for v in ratios),wall_ratio_median=float(np.median(ratios)),
                   wall_ratio_range=[min(ratios),max(ratios)],cpu_ratio_median=float(np.median([s["paired_cpu_speedup"] for s in gr])))
        for k in ("verified","bounds_ok","within_tolerance","attempted_equal","scanned_equal","acceptance_flags_equal",
                  "accepted_horizons_equal","final_T_equal","both_offline_histories_match_timed","exact_X","exact_U","counters_consistent"):
            group[k+"_pairs"]=sum(bool(r.get(k)) for r in pr)
        for k in ("abs_cost_error","abs_input_effort_error","max_abs_X","max_abs_U","max_state_replay_error"):
            group[k]=max((r[k] for r in pr if r.get(k) is not None),default=None)
        for m in METHODS:
            local=[s for s in loc if (s["group"],s["method"])==(g,m)]
            group[m+"_local_models"]=len(local)
            timed=[r for r in trials if (r["group"],r["method"])==(g,m)]
            for k in ("native","scipy"):
                group[f"{m}_timed_{k}_dispatches"]=sum(r["native_dispatch"][k] for r in timed)
            if m=="v3":
                group["v3_audited_native_fallbacks"]=sum(int(r["native_fallbacks"]) for r in local if r.get("native_fallbacks"))
            group[m+"_local_checks_passed"]=sum(all(r.get(k)=="True" for k in LOCAL_CHECKS) for r in local)
            for k in ("abs_J_difference","abs_LB_difference"):
                group[m+"_"+k]=max((float(r[k]) for r in local if r.get(k)),default=None)
            for kind in ("wall","cpu"):
                vals=[s[f"{m}_{kind}_ms"] for s in gr]
                group[f"{m}_{kind}_median_ms"]=float(np.median(vals))
                group[f"{m}_{kind}_p95_ms"]=float(np.percentile(vals,95))
            for field in ("passes","jacobians","scans","calls","failed_attempts"):
                vals=[s[m+"_"+field] for s in gr]
                group[m+"_"+field]=sum(vals) if None not in vals else None
            group[m+"_all_passes_audited"]=group[m+"_passes"]==len(local)
        report[g]=group
    write_csv(dest/"per_input.csv",cases)
    write_csv(dest/"paired_checks.csv",pairs)
    (dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    summarize(a.data,a.out)

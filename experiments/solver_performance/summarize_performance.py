"""Summarize archived full-solve timing, actuator checks and matched trajectories."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def percentile(values, q):
    return float(np.percentile(values,q)) if len(values) else None


def summarize_files(raw, dest=None):
    from benchmark import write_csv
    dest=raw if dest is None else dest
    dest.mkdir(parents=True,exist_ok=True)
    with gzip.open(raw/"attempts.jsonl.gz","rt") as fp:
        attempts=[json.loads(line) for line in fp]
    index={(r["group"],r["case"],r["method"],r["rep"]):r for r in attempts}
    assert len(index)==len(attempts)==336
    local=list(csv.DictReader((raw/"local_audit.csv").open()))
    paired_runs=[]
    cases=[]
    reports={}
    for group,nc in (("flight",8),("docking",48)):
        case_ids=list(dict.fromkeys(r["case"] for r in attempts if r["group"]==group))
        assert len(case_ids)==nc
        n_passes=16 if group=="flight" else 2
        local_checks=[r for r in local if r["group"]==group]
        for i,key in enumerate(case_ids):
            totals={}
            for m in ("reference","fast"):
                runs=[index[group,key,m,k] for k in range(3)]
                assert all(r["slot"]==((i+r["rep"]+(m=="fast"))%2) for r in runs)
                for wr,field in (("wall","wall_ns"),("cpu","cpu_ns")):
                    totals[m+"_"+wr+"_ms"]=float(np.median([r[field]/1e6 for r in runs]))
                totals[m+"_calls"]=float(np.median([r["calls"] for r in runs]))
                totals[m+"_stages"]=float(np.median([r["stages"] for r in runs]))
            ok=True
            for k in range(3):
                ref=index[group,key,"reference",k]
                opt=index[group,key,"fast",k]
                pd=dict(group=group,case=key,rep=k)
                if not all("U" in r for r in (ref,opt)):
                    pd.update(verified=False,error="; ".join(str(r.get("solver_error") or r.get("validation_error") or "") for r in (ref,opt)))
                else:
                    checks={k:(ref[k]==opt[k]) for k in ("T","attempted","accepted","scanned","stages")}
                    pd.update({k+"_equal":v for k,v in checks.items()})
                    pd["counts_match_scans"]=all(len(r["scanned"])==n_passes and r["stages"]==sum(r["scanned"]) for r in (ref,opt))
                    aligned=ref["T"]==opt["T"]
                    for field in ("X","U"):
                        pd["max_abs_"+field]=float(np.max(np.abs(np.asarray(ref[field])-opt[field]))) if aligned else None
                    pd["abs_cost_delta"]=abs(ref["cost"]-opt["cost"])
                    pd["max_replay_error"]=max(r["replay_state_error"] for r in (ref,opt))
                    pd["bounds_ok"]=all(r["within_actuator_bounds"] for r in (ref,opt))
                    pd["verified"]=bool(all(checks.values()) and pd["counts_match_scans"] and pd["bounds_ok"]
                        and max(pd["max_abs_X"],pd["max_abs_U"],pd["max_replay_error"])<=1e-8
                        and pd["abs_cost_delta"]<=1e-8*max(1.,abs(ref["cost"])))
                ok &= pd["verified"]
                paired_runs.append(pd)
            cases.append(dict(group=group,case=key,verified=ok,**totals,
                              paired_wall_speedup=totals["reference_wall_ms"]/totals["fast_wall_ms"],
                              paired_cpu_speedup=totals["reference_cpu_ms"]/totals["fast_cpu_ms"]))
        selected=[r for r in cases if r["group"]==group]
        evals=[r for r in paired_runs if r["group"]==group]
        # All attempted timings are retained in the raw file; performance ratios for
        # numerical work are interpreted with the adjacent correctness and failure totals.
        speeds=[r["paired_wall_speedup"] for r in selected]
        row=dict(inputs=nc,timed_attempts=6*nc,pair_repetitions=3*nc,
                 mismatching_pairs=sum(not p["verified"] for p in evals),faster_inputs=sum(v>1 for v in speeds),
                 paired_wall_speedup_median=percentile(speeds,50),paired_wall_speedup_min=min(speeds),
                 paired_wall_speedup_max=max(speeds),paired_cpu_speedup_median=percentile([r["paired_cpu_speedup"] for r in selected],50),
                 expected_local_models=nc*n_passes,local_models_checked=len(local_checks),
                 local_models_passed=sum(r["verified"]=="True" for r in local_checks))
        for field in ("max_abs_X","max_abs_U","abs_cost_delta","max_replay_error"):
            vals=[p[field] for p in evals if p.get(field) is not None]
            row[field]=max(vals, default=None)
        for m in ("reference","fast"):
            mat=[r for r in attempts if r["group"]==group and r["method"]==m]
            row[m+"_solver_errors"]=sum("solver_error" in z for z in mat)
            row[m+"_validation_errors"]=sum("validation_error" in z for z in mat)
            for kind in ("wall","cpu"):
                vals=[r[f"{m}_{kind}_ms"] for r in selected]
                row[f"{m}_{kind}_case_median_ms"]=percentile(vals,50)
                row[f"{m}_{kind}_case_p95_ms"]=percentile(vals,95)
            row[m+"_calls_once"]=sum(int(r[m+"_calls"]) for r in selected)
            row[m+"_stages_once"]=sum(int(r[m+"_stages"]) for r in selected)
        reports[group]=row
    write_csv(dest/"per_input.csv",cases)
    write_csv(dest/"paired_checks.csv",paired_runs)
    (dest/"summary.json").write_text(json.dumps(reports,indent=2,allow_nan=False)+"\n")
    return reports


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",required=True,type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    summarize_files(args.data,args.out)

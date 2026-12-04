"""Rebuild tables from timed episodes, independent physical replay and same-state cross-solves."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from run import BUDGET_NS, FAMILIES, MODES, PERIOD_NS, RELEASES, SEEDS, digest, order, scenario


def write(path, rows):
    with path.open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def averages(rows):
    plans=[p for row in rows for p in row["plans"]]
    statuses=Counter(p["status"] for p in plans)
    valid=[p for p in plans if "T" in p]
    walls=[p["wall_ns"]/1e6 for p in plans if "wall_ns" in p]
    delivered=[(p["installed_tick"]*row["tick_ns"]-p["cycle"]*PERIOD_NS)/1e6
               for row in rows for p in row["plans"] if p["status"]=="on_time"]
    cells=dict(starts=len(rows),requests=len(plans),valid_solves=len(valid),
               on_time=statuses["on_time"],late=statuses["late"],busy=statuses["busy"],
               errors=statuses["error"],successes=sum(int(row["success"]) for row in rows),
               jacobians=sum(p["jacobians"] for p in valid),stages=sum(sum(p["scanned"]) for p in valid),
               passes=sum(len(p["scanned"]) for p in valid))
    for key,values in (("wall_ms",walls),("installation_ms",delivered)):
        for metric,fn in (("mean",np.mean),("p50",np.median),("p95",lambda x:np.percentile(x,95)),("max",max)):
            cells[metric+"_"+key]=float(fn(values)) if values else None
    for key in ("position_m","heading_rad","speed_mps","yaw_rate_radps"):
        vals=[r["ending"][key] for r in rows]
        cells["mean_"+key]=float(np.mean(vals))
        cells["median_"+key]=float(np.median(vals))
        cells["max_"+key]=max(vals)
    return cells


def summarize(data,out):
    if not __debug__:
        raise ValueError("Use Python with assertions enabled")
    out.mkdir(exist_ok=True,parents=True)
    table,paired,per_seed,matches=[],[],[],[]
    meta_previous=None
    audit={}
    for batch in (1,2):
        raw=data/f"batch{batch}.jsonl.gz"
        matched=data/f"matched{batch}.csv.gz"
        meta=json.loads((data/f"batch{batch}.meta.json").read_text())
        verify=json.loads((data/f"replay{batch}.json").read_text())
        assert verify["raw_sha"]==meta["raw_sha"]==digest(raw)
        assert verify["matched_sha"]==digest(matched) and meta["complete"] and meta["batch"]==batch
        if meta_previous:
            assert all(meta[k]==meta_previous[k] for k in ("sources","assets","cap","mujoco","physics_tick_ns","model_manifest"))
        meta_previous=meta
        with gzip.open(raw,"rt") as stream:
            rows=list(map(json.loads,stream))
        with gzip.open(matched,"rt") as stream:
            audits=list(csv.DictReader(stream))
        assert [(r["seed"],r["mode"]) for r in rows]==[(s,m) for s in SEEDS for m in order(s,batch)]
        assert len(rows)==verify["episodes"] and len(audits)==verify["queries"]==len(rows)*RELEASES
        assert len({(r["source"],r["seed"],r["cycle"]) for r in audits})==len(audits)
        groups=defaultdict(list)
        per={}
        for row in rows:
            seed=row["seed"]
            assert (row["family"],row["start"])==scenario(seed)
            assert len(row["plans"])==RELEASES
            row["tick_ns"]=meta["physics_tick_ns"]
            for p in row["plans"]:
                if "T" in p:
                    assert sum(p["scanned"])==p["jacobians"]+p["hits"]
                    assert len(p["attempts"])==len(p["scanned"])
                    if row["mode"]=="full":
                        assert all(k==meta["cap"] for k in p["scanned"])
            per[seed,row["mode"]]=row
            for family in (row["family"],"all"):
                groups[family,row["mode"]].append(row)
        for seed in SEEDS:
            a,b=(per[seed,m] for m in MODES)
            assert a["start"]==b["start"] and a["plans"][0]["observation"]==b["plans"][0]["observation"]
            r=dict(batch=batch,seed=seed,family=a["family"])
            for m,row in zip(MODES,(a,b)):
                r[m+"_success"]=int(row["success"])
                for k,v in row["ending"].items():
                    r[m+"_"+k]=v
            per_seed.append(r)
        for family in ("all",*FAMILIES):
            group_stats=[]
            for m in MODES:
                group=groups[family,m]
                stats=averages(group)
                group_stats.append(stats)
                table.append(dict(batch=batch,family=family,mode=m,**stats))
            aa,bb=group_stats
            p=dict(batch=batch,family=family,
                   online_jacobian_reduction=1-bb["jacobians"]/aa["jacobians"],
                   online_stage_reduction=1-bb["stages"]/aa["stages"],
                   wall_p95_ratio=aa["p95_wall_ms"]/bb["p95_wall_ms"],
                   paired_online_horizons=0,online_equal_T=0,online_different_T=0,
                   prefix_only_success=0,full_only_success=0)
            for a,b in zip(*(groups[family,m] for m in MODES)):
                assert a["seed"]==b["seed"]
                p["prefix_only_success"]+=int(b["success"] and not a["success"])
                p["full_only_success"]+=int(a["success"] and not b["success"])
                for pa,pb in zip(a["plans"],b["plans"]):
                    if "T" in pa and "T" in pb:
                        p["paired_online_horizons"]+=1
                        p["online_equal_T"]+=int(pa["T"]==pb["T"])
                        p["online_different_T"]+=int(pa["T"]!=pb["T"])
            paired.append(p)
            subset=[r for r in audits if family=="all" or r["family"]==family]
            m=dict(batch=batch,family=family,observations=len(subset))
            for key in ("both_valid","horizon_equal","attempts_equal","accepted_equal","commands_within_tolerance",
                        "full_jacobians","prefix_jacobians","full_stages","prefix_stages"):
                m[key]=sum(int(r[key] or 0) for r in subset)
            for key in ("max_raw_difference","max_wheel_difference"):
                m[key]=max((float(r[key]) for r in subset if r[key]),default=None)
            m["matched_jacobian_reduction"]=1-m["prefix_jacobians"]/m["full_jacobians"]
            m["matched_stage_reduction"]=1-m["prefix_stages"]/m["full_stages"]
            matches.append(m)
        audit[str(batch)]={k:verify[k] for k in ("episodes","queries","max_physics_error")}
    write(out/"summary.csv",table)
    write(out/"paired.csv",paired)
    write(out/"per_seed.csv",per_seed)
    write(out/"same_observation.csv",matches)
    (out/"verification.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.data,args.out)

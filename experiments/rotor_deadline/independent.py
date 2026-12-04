"""Exhaustively check dormant and visited motor QPs using an independent sparse transcription."""
import argparse
import gzip
import json
from pathlib import Path

from experiments.multistep_reach.common import HorizonQPs
from experiments.persson_ldl.independent import solve_curve,load_reference,write_table
from . import bench,cohort,verify

import clarabel
import numpy as np


def generate(out):
    items=cohort.inputs()
    models={}
    refs=[]
    for i,item in enumerate(items):
        if item.key not in models:
            models[item.key]=HorizonQPs(item.case)
        solution=solve_curve(item,models[item.key])
        if solution["failures"] or solution["almost_solved"]:
            raise ArithmeticError(f"Independent candidate not accurately solved on {item.label}")
        refs.append(bench.previous.prior.model_input(i,item)|solution)
    out.mkdir(parents=True,exist_ok=True)
    path=out/"reference.jsonl.gz"
    with path.open("wb") as fp, gzip.GzipFile(fileobj=fp,filename="",mtime=0,mode="wb") as gz:
        for r in refs:
            gz.write((json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode())
    stats=dict(inputs=len(refs),candidate_costs=sum(len(r["costs"]) for r in refs),missing_candidates=0,
               almost_solved=0,max_winner_replay_error=max(r["recomputed_winner_cost_error"] for r in refs),
               clarabel=clarabel.__version__,reference_sha256=bench.previous.prior.file_digest(path))
    (out/"reference.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats))


def check_reference(published,regenerated,out):
    ref,fresh=load_reference(published),load_reference(regenerated)
    rows=[]
    for i,(item,a,b) in enumerate(zip(cohort.inputs(),ref,fresh,strict=True)):
        model=bench.previous.prior.model_input(i,item)
        if any(a[k]!=v or b[k]!=v for k,v in model.items()) or a["costs"].keys()!=b["costs"].keys():
            raise ValueError("Reference model, horizon domain or physical state changed")
        delta=max(abs(v-b["costs"][t])/max(1.,abs(v)) for t,v in a["costs"].items())
        same=a["T"]==b["T"]
        queue=float(np.max(np.abs(np.asarray(a["queue"])-b["queue"]))) if same else None
        rows.append(dict(index=i,label=item.label,same_T=same,max_cost_rel=delta,max_motor_delta_n=queue,
                         passed=same and queue<=1e-6 and delta<=1e-8))
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/"reference_comparison.csv",rows)
    if not all(r["passed"] for r in rows):
        raise ArithmeticError("Regenerated reference differs from published values")


def compare(data,reference,out):
    meta,items,records=verify.load(data)
    refs=load_reference(reference)
    if len(refs)!=len(items) or any(any(r[k]!=v for k,v in model.items())
                                    for r,model in zip(refs,meta["inputs"],strict=True)):
        raise ValueError("Reference differs from native test inputs")
    pairs=[]
    for r in records:
        i=r["index"]
        ref=refs[i]
        costs=ref["costs"]
        bound_checks=0
        bound_excess=0.
        invalid=0
        if r["status"]==1:
            for field in ("lower","head_floors","suffix"):
                for t,floor in r[field].items():
                    if floor is None:
                        continue
                    val=(min(v for h,v in costs.items() if int(h)>int(t)) if field=="suffix" else costs[t])
                    bound_checks+=1
                    bound_excess=max(bound_excess,floor-val)
                    invalid+=int(floor>val+1e-8*max(1.,abs(val)))
        same=r["T"]==ref["T"]
        def queue_delta(field):
            return (float(np.max(np.abs(np.asarray(r[field])-ref["queue"])))
                    if same and r.get(field) is not None else None)
        values=[abs(v-costs[t])/max(1.,abs(costs[t])) for t,v in r.get("candidates",{}).items() if v is not None]
        pairs.append(dict(index=i,label=r["label"],mode=r["mode"],repeat=r["repeat"],same_horizon=same,
                          cost_delta=abs(r["J"]-ref["J"]) if r["J"] is not None else None,
                          max_canonical_motor_delta_n=queue_delta("queue"),max_search_motor_delta_n=queue_delta("search_queue"),
                          max_visited_relative_cost_delta=max(values,default=None),
                          bounds_checked=bound_checks,invalid_bounds=invalid,max_bound_excess=bound_excess,
                          runner_up_margin=ref["runner_up_gap"]))
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/"independent_requests.csv",pairs)
    grouped=[]
    for mode in meta["modes"]:
        group=[r for r in pairs if r["mode"]==mode]
        def maximum(key):
            return max((r[key] for r in group if r[key] is not None),default=None)
        grouped.append(dict(mode=mode,requests=len(group),matching_horizons=sum(r["same_horizon"] for r in group),
                            max_cost_delta=maximum("cost_delta"), max_canonical_motor_delta_n=maximum("max_canonical_motor_delta_n"),
                            max_search_motor_delta_n=maximum("max_search_motor_delta_n"),
                            max_visited_relative_cost_delta=maximum("max_visited_relative_cost_delta"),
                            bounds_checked=sum(r["bounds_checked"] for r in group),
                            invalid_bounds=sum(r["invalid_bounds"] for r in group),max_bound_excess=maximum("max_bound_excess")))
    write_table(out/"independent_summary.csv",grouped)
    print(json.dumps(grouped))
    if any(r["matching_horizons"]!=r["requests"] or r["invalid_bounds"] for r in grouped):
        raise ArithmeticError("Independent horizon or lower bound disagreement")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cmds=cli.add_subparsers(dest="action",required=True)
    cmds.add_parser("generate").add_argument("--out",type=Path,required=True)
    for name,fields in (("compare",("data","reference","out")),("check-reference",("published","regenerated","out"))):
        p=cmds.add_parser(name)
        for field in fields:
            p.add_argument("--"+field,type=Path,required=True)
    args=cli.parse_args()
    if args.action=="generate":
        generate(args.out)
    elif args.action=="check-reference":
        check_reference(args.published,args.regenerated,args.out)
    else:
        compare(args.data,args.reference,args.out)

"""Independent exhaustive physical costs and a check of every archived hard-rotor floor."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import clarabel
import numpy as np
from experiments.multistep_reach.common import HorizonQPs
from experiments.persson_ldl import bench as prior, problem
from experiments.persson_ldl.independent import load_reference, solve_curve, write_table
from . import cohort


def generate(out):
    """Solve the original dynamics transcription at every horizon, independently of native factors."""
    out.mkdir(parents=True,exist_ok=True)
    items = cohort.inputs()
    templates = {}
    rows = []
    for i,item in enumerate(items):
        if item.key not in templates:
            templates[item.key] = HorizonQPs(item.case)
        solution = solve_curve(item, templates[item.key])
        if solution["failures"] or solution["almost_solved"]:
            raise ArithmeticError(f"Independent sweep incomplete on {item.label}")
        rows.append(prior.model_input(i,item) | solution)
    path = out/"reference.jsonl.gz"
    with path.open("wb") as fp, gzip.GzipFile(fileobj=fp,filename="",mode="wb",mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode())
    stats = dict(inputs=len(rows),candidate_costs=sum(len(r["costs"]) for r in rows),
                 missing_candidates=0,almost_solved=0,
                 max_winner_replay_error=max(r["recomputed_winner_cost_error"] for r in rows),
                 clarabel=clarabel.__version__,reference_sha256=prior.file_digest(path))
    (out/"reference.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats))


def check_reference(published, regenerated, out):
    source = load_reference(published)
    fresh = load_reference(regenerated)
    items = cohort.inputs()
    if len(source)!=len(items) or len(fresh)!=len(items):
        raise ValueError("Different independent cohorts")
    results = []
    for i,(a,b,item) in enumerate(zip(source,fresh,items,strict=True)):
        if any(a[k]!=v or b[k]!=v for k,v in prior.model_input(i,item).items()):
            raise ValueError("Different model or start")
        if set(a["costs"])!={str(h) for h in range(item.case.first,item.case.cap+1)} or a["costs"].keys()!=b["costs"].keys():
            raise ValueError("Missing cost")
        cost = max(abs(a["costs"][h]-b["costs"][h])/max(1.,abs(a["costs"][h])) for h in a["costs"])
        if a["T"]!=b["T"]:
            raise ValueError("Regenerated independent horizon changed")
        queue = float(np.max(np.abs(np.asarray(a["queue"])-b["queue"])))
        if cost>1e-8 or queue>1e-6:
            raise ArithmeticError("Regenerated objective or queue outside tolerance")
        results.append(dict(index=i,label=item.label,horizon=a["T"],max_relative_cost_error=cost,
                            max_queue_component_error_n=queue))
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/"reference_comparison.csv",results)


def individual_floors(data, refs):
    """Use independent exhaustive values in a replay of the dynamic per-horizon cuts."""
    from . import bench, bounds, verify, window

    items, traces, _ = verify.load(data)
    problem.prepare(items)
    bounds.prepare(items)
    window.prepare(items)
    first = {(r["index"],r["mode"]):r for r in traces if r["repeat"]==1}
    records = []
    for i,item in enumerate(items):
        costs = refs[i]["costs"]
        curve = {"candidates":[{"T":int(h),"J":j} for h,j in costs.items()]}
        for mode, history in (("tightened","full"),("window","restart_full")):
            trace = first[i,mode]
            native = first[i,history]
            tape = {}
            for c,raw in zip(native["candidates"],native["candidate_controls"],strict=True):
                if raw is not None:
                    controls = np.asarray(raw,dtype="<f8")
                    if bench.array_digest(controls)!=c["control_sha256"]:
                        raise ValueError("Modified controls in native history")
                    tape[c["T"]] = controls
            head = window.begin(item) if mode=="window" else None
            proof = verify.check_sweep(item,trace,curve,tape,head)
            records.append(dict(index=i,label=item.label,mode=mode,**proof))
    return records


def compare(data,reference,out):
    refs = load_reference(reference)
    p = data/"requests.jsonl.gz"
    manifest = json.loads((data/"manifest.json").read_text())
    if prior.file_digest(p)!=manifest["archive_sha256"]:
        raise ValueError("Native archive digest mismatch")
    items = cohort.inputs()
    rows = []
    grouped = defaultdict(list)
    with gzip.open(p,"rt") as fp:
        for r in map(json.loads,fp):
            i = r["index"]
            item, oracle = items[i],refs[i]
            if (manifest["inputs"][i] != prior.model_input(i,item)
                    or any(oracle[k]!=v for k,v in prior.model_input(i,item).items())):
                raise ValueError("Independent solve used another input")
            costs = {int(k):v for k,v in oracle["costs"].items()}
            t = r["T"]
            match = t==oracle["T"]
            queue_delta = (float(np.max(np.abs(np.asarray(r["queue"])-oracle["queue"])))
                           if match else None)
            cost_delta = abs(r["J"] - oracle["J"]) if t is not None else None
            dispatch = r["canonical"]
            dispatch_delta = None
            if match and dispatch["queue"] is not None:
                dispatch_delta = float(np.max(np.abs(np.asarray(dispatch["queue"])-oracle["queue"])))
            candidate_deltas = [abs(c["J"]-costs[c["T"]])/max(1.,abs(costs[c["T"]]))
                                for c in r["candidates"] if c["J"] is not None]
            head = r.get("head_floors",{})
            suffix = r.get("suffix_bounds",{})
            head_excess = max([0.] + [float(bound)-costs[int(h)] for h,bound in head.items() if bound is not None])
            suffix_excess = max([0.] + [float(bound)-min(v for h,v in costs.items() if h>int(k))
                                    for k,bound in suffix.items() if bound is not None])
            rows.append(dict(index=i,label=item.label,mode=r["mode"],repeat=r["repeat"],native_T=t,
                        independent_T=oracle["T"],match_T=match,max_queue_component_error_n=queue_delta,
                        canonical_motor_error_n=dispatch_delta,abs_cost_error=cost_delta,max_relative_candidate_cost_error=max(candidate_deltas,default=None),
                        independent_runner_up_gap=oracle["runner_up_gap"],head_floors=len(head),
                        suffix_floors=len(suffix),max_head_excess=head_excess,max_suffix_excess=suffix_excess,
                        unresolved_candidates=r["failed_candidates"]))
            grouped[r["mode"]].append(rows[-1])
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/"independent_requests.csv",rows)
    summary = []
    for mode in cohort.METHODS:
        group = grouped[mode]
        def maximum(field):
            return max((r[field] for r in group if r[field] is not None),default=None)
        if len(group)!=len(items)*4:
            raise ValueError(f"Missing {mode} requests")
        summary.append(dict(mode=mode,requests=len(group),matched_horizons=sum(x["match_T"] for x in group),
            unresolved_requests=sum(x["unresolved_candidates"]>0 for x in group),
            maximum_objective_error=maximum("abs_cost_error"),
            maximum_motor_queue_error_n=maximum("max_queue_component_error_n"),
            maximum_canonical_motor_error_n=maximum("canonical_motor_error_n"),
            maximum_relative_candidate_error=maximum("max_relative_candidate_cost_error"),
            head_floors=sum(r["head_floors"] for r in group),suffix_floors=sum(r["suffix_floors"] for r in group),
            maximum_head_excess=maximum("max_head_excess"),maximum_suffix_excess=maximum("max_suffix_excess")))
    write_table(out/"independent_summary.csv",summary)
    write_table(out/"independent_floors.csv",individual_floors(data,refs))
    print(json.dumps(summary))
    if any(max(r["maximum_head_excess"],r["maximum_suffix_excess"])>1e-7 for r in summary):
        raise ArithmeticError("A bound exceeds an independent feasible cost")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    actions.add_parser("generate").add_argument("--out",type=Path,required=True)
    check = actions.add_parser("check-reference")
    for name in ("published","regenerated","out"):
        check.add_argument("--"+name,type=Path,required=True)
    comp = actions.add_parser("compare")
    for name in ("data","reference","out"):
        comp.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.action=="generate":
        generate(args.out)
    elif args.action=="check-reference":
        check_reference(args.published,args.regenerated,args.out)
    else:
        compare(args.data,args.reference,args.out)

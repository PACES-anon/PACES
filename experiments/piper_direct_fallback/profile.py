"""Attribute service time on the registered no-gain inputs of the 0.125 gate."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from experiments.piper_gate.frozen import ARCHIVE, registered_inputs
from experiments.piper_motion_tail import second
from experiments.piper_motion_tail.profile import Clock
from experiments.piper_no_gain import planner as prior
from experiments.piper_no_gain.profile import partition, us
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.frozen import fingerprint, inputs_from, read_lines, write_lines
from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.run import ROOT, digest, save_json


HISTORY = ROOT / "experiments/piper_no_gain/data/frozen"
SOURCES = (Path(__file__).relative_to(ROOT), "experiments/piper_no_gain/planner.py",
           "experiments/piper_motion_tail/second.py", "experiments/piper_motion_tail/kernel.c",
           "experiments/piper_motion_tail/profile.py", "experiments/piper_transfer/planner.py",
           "experiments/piper_transfer/screening.py", "experiments/piper_gate/frozen.py")
METHODS = ("full", "gated")
SWEEPS = 8


def full(inputs):
    return screening.solve("full", inputs)


def pairs(rows):
    lookup = {(r["sweep"], r["release"]):r for r in rows if r["method"] == "full"}
    other = [r for r in rows if r["method"] != "full"]
    if (len(lookup) != len(other) or len(other) * 2 != len(rows)
            or set(lookup) != {(r["sweep"], r["release"]) for r in other}):
        raise ValueError("Unpaired no-gain observations")
    for row in other:
        matched = lookup[row["sweep"], row["release"]]
        if matched["digest"] != row["digest"] or matched["solved"] != 9 or row["solved"] != 9:
            raise ValueError("Different horizon, objective, torque queue or candidate count")
    return lookup, other


def history(locked):
    manifest = json.loads((HISTORY/"sha256.json").read_text())
    if any(digest(HISTORY/n) != h for n,h in manifest.items()):
        raise ValueError("Prior experiment changed")
    rows = [r for r in read_lines(HISTORY/"calls.jsonl.gz")
            if r["release"] in locked and r["method"] in ("full", "optimized")]
    baseline, gated = pairs(rows)
    ranked = sorted(gated, key=lambda r:r["wall_ns"])
    band = ranked[int(.93*len(ranked)):int(.97*len(ranked))]
    i = (len(ranked)-1)*.95
    full_p95 = us([r["wall_ns"] for r in baseline.values()], 95)
    counterfactual = us([baseline[r["sweep"],r["release"]]["wall_ns"] if r["gate_open"] else r["wall_ns"]
                         for r in gated], 95)
    return dict(prior_manifest_sha256=digest(HISTORY/"sha256.json"),
                gap_us=us([r["wall_ns"] for r in gated],95)-full_p95,
                opened_releases=sorted({r["release"] for r in gated if r["gate_open"]}),
                by_path={name:partition([r for r in gated if r["gate_open"]==opened],baseline)
                         for name,opened in (("bypass",False),("open",True))},
                gate_open_in_rank_band=sum(r["gate_open"] for r in band), rank_band_observations=len(band),
                bracketing=[{k:r[k] for k in ("sweep","release","gate_open","wall_ns")}
                            for r in ranked[int(i):int(i)+2]],
                paired_replacement_gap_us=counterfactual-full_p95)


def collect(folder,cpu):
    start_env = resources(cpu)
    build = second.require_native()
    kernel = second._load()[0]
    records, locked = registered_inputs()
    inputs = {i:inputs_from(records[i]) for i in locked}
    solvers = {"full":full, "gated":prior.solve}
    reference = {i:full(x)[0] for i,x in inputs.items()}
    bypass = [i for i,x in inputs.items() if prior.solve(x)[1]["gate_open"] is False]
    clock = Clock()
    stages = [(planner,"scan","full_scan"),(screening,"_prepare","prepare_open")]
    detailed = [(kernel,"effort","effort"),(second,"_load","cached_kernel"),
                (planner,"_array","input_array_checks"),(planner,"_prediction","prediction"),
                (planner,"frozen_dynamics","dynamics"),(planner,"_solve_horizon","candidate_qps"),
                (screening,"_proposal","dual_proposal")]
    rows = []
    for mode in ("boundaries","detail"):
        with ExitStack() as stack:
            for module,name,label in stages + (detailed if mode=="detail" else []):
                stack.enter_context(patch.object(module,name,clock.wrap(getattr(module,name),label)))
            for sweep in range(SWEEPS):
                order = locked if sweep%4 in (0,3) else locked[::-1]
                for i in order:
                    for method in (METHODS if (i+sweep)%2==0 else METHODS[::-1]):
                        clock.start()
                        start = perf_counter_ns()
                        plan, meta = solvers[method](inputs[i])
                        returned = perf_counter_ns()
                        check_queue(plan, inputs[i])
                        queue = plan.commands.copy()
                        end = perf_counter_ns()
                        clock.times["return_validation_copy"] = end - returned
                        clock.times["other_solver"] = returned - start - sum(
                            v for k,v in clock.times.items() if k != "return_validation_copy")
                        rows.append(dict(mode=mode,method=method,sweep=sweep,release=i,wall_ns=end-start,
                                         exclusive_ns=clock.times,counts=clock.calls,solved=len(plan.candidates),
                                         certificate_ns=meta["certificate_ns"],gate_ns=meta.get("gate_ns",0),
                                         gate_open=meta.get("gate_open",False),
                                         digest=fingerprint(plan.horizon,plan.objective,queue)))

    # A precomputed inert return isolates wrapper/dispatch. No timing is presented as real solve latency.
    micro = []
    batch = 32
    for sweep in range(SWEEPS):
        for i in (bypass if sweep%2==0 else bypass[::-1]):
            with patch.object(planner,"scan",lambda **kwargs:reference[i]):
                for method in (METHODS if (i+sweep)%2==0 else METHODS[::-1]):
                    solve = solvers[method]
                    x = inputs[i]
                    start = perf_counter_ns()
                    for _ in range(batch):
                        plan, meta = solve(x)
                    elapsed = perf_counter_ns()-start
                    if plan is not reference[i] or meta.get("gate_open",False):
                        raise ValueError("Dispatch microbenchmark left the registered fallback")
                    micro.append(dict(method=method,sweep=sweep,release=i,batch=batch,wall_ns=elapsed))
    end_env = resources(cpu)
    folder.mkdir(parents=True,exist_ok=False)
    write_lines(folder/"clocks.jsonl.gz",rows)
    write_lines(folder/"dispatch_batches.jsonl.gz",micro)
    save_json(folder/"protocol.json",dict(start=start_env,end=end_env,build=build,archive_sha256=digest(ARCHIVE),
              locked=locked,bypass=bypass,sources={str(f):digest(ROOT/f) for f in SOURCES},sweeps=SWEEPS,batch=batch,
              timing="For each mode and release, equal counts in both method positions. Boundaries probes "
                     "wrap scan and open-path model preparation. Detail additionally wraps effort, cached "
                     "kernel lookup, input checks, dynamics, prediction, each QP and dual proposal. Exclusive "
                     "spans include probe overhead. Separate direct-dispatch batches replace scan with the "
                     "same precomputed return for both entry points and exclude queue checks and copies."))
    save_json(folder/"sha256.json",{n:digest(folder/n) for n in ("protocol.json","clocks.jsonl.gz","dispatch_batches.jsonl.gz")})


def report(folder):
    for n,h in json.loads((folder/"sha256.json").read_text()).items():
        if digest(folder/n)!=h:
            raise ValueError("Diagnostic archive changed")
    _,locked=registered_inputs()
    proto=json.loads((folder/"protocol.json").read_text())
    if proto["locked"]!=locked or proto["archive_sha256"]!=digest(ARCHIVE):
        raise ValueError("Frozen population changed")
    rows=read_lines(folder/"clocks.jsonl.gz")
    results={}
    for mode in ("boundaries","detail"):
        selected=[r for r in rows if r["mode"]==mode]
        baseline,gated=pairs(selected)
        if set(baseline)!={(s,i) for i in locked for s in range(SWEEPS)}:
            raise ValueError("Incomplete paired sweeps")
        for r in selected:
            if sum(r["exclusive_ns"].values())!=r["wall_ns"]:
                raise ValueError("Exclusive clocks do not reconstruct elapsed time")
        results[mode]={}
        for key,opened in (("bypass",False),("open",True)):
            group=[r for r in gated if r["gate_open"]==opened]
            full_rows=[baseline[r["sweep"],r["release"]] for r in group]
            stages=sorted({k for r in group+full_rows for k in r["exclusive_ns"]})
            stats=partition(group,baseline)
            stats["stages"]={}
            for k in stages:
                a=np.array([r["exclusive_ns"].get(k,0) for r in group])
                b=np.array([r["exclusive_ns"].get(k,0) for r in full_rows])
                stats["stages"][k]=dict(gated_median_us=us(a),full_median_us=us(b),paired_median_us=us(a-b),
                    gated_calls=sum(r["counts"].get(k,0) for r in group),
                    full_calls=sum(r["counts"].get(k,0) for r in full_rows))
            results[mode][key]=stats
    rows=read_lines(folder/"dispatch_batches.jsonl.gz")
    bypass=proto["bypass"]
    expected={(m,s,i) for m in METHODS for s in range(SWEEPS) for i in bypass}
    indexed={(r["method"],r["sweep"],r["release"]):r["wall_ns"]/r["batch"] for r in rows}
    if len(rows)!=len(expected) or indexed.keys()!=expected or any(r["batch"]!=proto["batch"] for r in rows):
        raise ValueError("Dispatch batches incomplete")
    diffs=[indexed["gated",s,i]-indexed["full",s,i] for s in range(SWEEPS) for i in bypass]
    return dict(prior=history(locked),probed=results,dispatch_stub=dict(batches_per_method=len(diffs),
                batch_size=proto["batch"],median_overhead_us=us(diffs),p95_overhead_us=us(diffs,95)),
                profile_manifest_sha256=digest(folder/"sha256.json"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    run=commands.add_parser("run")
    run.add_argument("--cpu",type=int,required=True)
    run.add_argument("--out",type=Path,required=True)
    audit=commands.add_parser("report")
    audit.add_argument("--data",type=Path,required=True)
    audit.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="run":
        collect(args.out,args.cpu)
    else:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        save_json(args.out,report(args.data))

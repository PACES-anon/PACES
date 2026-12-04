"""Measure only native preflight and effort calculation, with and without the first-row cutoff."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from experiments.piper_gate.frozen import ARCHIVE, registered_inputs
from experiments.piper_gate.interleaved import input_hash
from experiments.piper_motion_tail import second
from experiments.piper_no_gain.planner import THRESHOLD
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_screening.frozen import inputs_from, read_lines, write_lines
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import frontend


FIELDS = ("q", "dq", "mass", "bias", "damping", "q_ref", "dq_ref", "joint_limits", "torque_limits")
METHODS = ("validation", "all_rows", "first_row_cutoff")
ORDERS = tuple(permutations(METHODS))
SWEEPS, BATCH = 12, 64


def snapshot(validate, reference, inputs):
    """Check every entry point against the original endpoint expression outside timing."""
    results = []
    for i, x in enumerate(inputs):
        before = input_hash(x)
        dt, fields = x["dt"], [x[k] for k in FIELDS]
        pure = validate(False, dt, *fields, THRESHOLD)
        exact = validate(True, dt, *fields, np.inf)
        short = validate(True, dt, *fields, THRESHOLD)
        old = reference(x["mass"], x["q_ref"], x["dq_ref"], dt)
        if (pure is not True or exact != old or (short != exact and short != np.inf)
                or (0 <= short <= THRESHOLD) != (0 <= old <= THRESHOLD) or before != input_hash(x)):
            raise ValueError(f"Preflight, endpoint decision, or observation mismatch at release {i}")
        results.append(dict(release=i, input_sha256=before, full_ratio=exact.hex(),
                            cutoff_ratio=short.hex(), admit=0 <= old <= THRESHOLD))
    return results


def run(folder, cpu):
    start = resources(cpu)
    validate = frontend.load()[0].validate
    reference = second._load()[0].effort
    records, locked = registered_inputs()
    inputs = [inputs_from(r) for r in records]
    initial = snapshot(validate, reference, inputs)
    arguments = []
    for x in inputs:
        common = (x["dt"], *(x[k] for k in FIELDS))
        arguments.append(dict(validation=(False, *common, THRESHOLD),
                              all_rows=(True, *common, np.inf), first_row_cutoff=(True, *common, THRESHOLD)))
    rows = []
    for sweep in range(SWEEPS):
        order = range(len(inputs)) if sweep % 2 == 0 else reversed(range(len(inputs)))
        for i in order:
            for method in ORDERS[(i+sweep) % len(ORDERS)]:
                args = arguments[i][method]
                t = perf_counter_ns()
                for _ in range(BATCH):
                    validate(*args)
                elapsed = perf_counter_ns() - t
                rows.append(dict(sweep=sweep, release=i, method=method, batch_wall_ns=elapsed))
    final = snapshot(validate, reference, inputs)
    if final != initial:
        raise ValueError("Timing changed observations or gate decisions")
    end = resources(cpu)
    write_lines(folder/"batches.jsonl.gz",rows)
    save_json(folder/"checked_inputs.json",initial)
    save_json(folder/"protocol.json",dict(start=start,end=end,locked=locked,sweeps=SWEEPS,batch=BATCH,
             methods=METHODS,threshold=THRESHOLD,orders=ORDERS,archive_sha256=digest(ARCHIVE),
             source_sha256={str(f.relative_to(ROOT)):digest(f) for f in
                            [Path(__file__),frontend.SOURCE,Path(frontend.__file__),second.SOURCE]},
             build=frontend.require_native(), reference_build=second.require_native(),
             timing="All 400 frozen inputs. Each batch comprises 64 warmed calls of the same native "
                    "validate function and arity on one observation. Common Python loop and call overhead "
                    "included. No QP, certificate, control queue, result checking or input hashing in timer. "
                    "All three method positions balanced per release across 12 sweeps. Each input digest "
                    "and gate result independently checked before and after all batches."))
    save_json(folder/"sha256.json",{f:digest(folder/f) for f in ("batches.jsonl.gz","checked_inputs.json","protocol.json")})


def report(folder):
    for f,h in json.loads((folder/"sha256.json").read_text()).items():
        if digest(folder/f)!=h:
            raise ValueError("Frontend-probe archive changed")
    records,locked=registered_inputs()
    protocol=json.loads((folder/"protocol.json").read_text())
    if (protocol["archive_sha256"]!=digest(ARCHIVE) or protocol["locked"]!=locked or protocol["sweeps"]!=SWEEPS
            or protocol["batch"]!=BATCH or protocol["threshold"]!=THRESHOLD or protocol["methods"]!=list(METHODS)):
        raise ValueError("Benchmark protocol differs from experiment")
    checked=json.loads((folder/"checked_inputs.json").read_text())
    if len(checked)!=len(records):
        raise ValueError("Missing input checks")
    for i,r in enumerate(checked):
        full,short=map(float.fromhex,(r["full_ratio"],r["cutoff_ratio"]))
        if (i!=r["release"] or input_hash(inputs_from(records[i]))!=r["input_sha256"]
                or (short!=full and short!=np.inf) or (0<=full<=THRESHOLD)!=r["admit"]
                or (0<=short<=THRESHOLD)!=r["admit"]):
            raise ValueError("Input identity or gate equivalence failed")
    rows=read_lines(folder/"batches.jsonl.gz")
    indexed={(r["method"],r["sweep"],r["release"]):r["batch_wall_ns"]/BATCH for r in rows}
    expected={(m,s,i) for m in METHODS for s in range(SWEEPS) for i in range(len(records))}
    if expected!=indexed.keys() or len(rows)!=len(expected):
        raise ValueError("Incomplete matched timing batches")
    groups={"all":range(len(records)), "registered_147":locked,
            "registered_direct":[i for i in locked if not checked[i]["admit"]],
            "registered_open":[i for i in locked if checked[i]["admit"]]}
    metrics={}
    for name,indices in groups.items():
        times={m:np.array([indexed[m,s,i] for s in range(SWEEPS) for i in indices]) for m in METHODS}
        differences={}
        for candidate,base in (("all_rows","validation"),("first_row_cutoff","validation"),("first_row_cutoff","all_rows")):
            delta=times[candidate]-times[base]
            differences[f"{candidate}_minus_{base}"]=dict(median_ns=float(np.median(delta)),
                interquartile_ns=np.percentile(delta,[25,75]).tolist())
        metrics[name]=dict(inputs=len(indices),batches_per_method=len(indices)*SWEEPS,
            first_row_rejections=sum(checked[i]["cutoff_ratio"]=="inf" and checked[i]["full_ratio"]!="inf" for i in indices),
            per_call_ns={m:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95))) for m,v in times.items()},
            paired_per_call_ns=differences)
    return dict(groups=metrics,total_native_calls=len(rows)*BATCH,inputs_with_matching_admission=len(checked),
                profile_manifest_sha256=digest(folder/"sha256.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    measure=commands.add_parser("run")
    measure.add_argument("--cpu",type=int)
    measure.add_argument("--out",type=Path,required=True)
    summary=commands.add_parser("report")
    summary.add_argument("--data",type=Path,required=True)
    summary.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="report":
        args.out.parent.mkdir(parents=True,exist_ok=True)
        save_json(args.out,report(args.data))
    else:
        if args.out.exists():
            parser.error("Choose a fresh output directory")
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            stage=Path(tmp)/"profile"
            stage.mkdir()
            run(stage,args.cpu)
            stage.rename(args.out)

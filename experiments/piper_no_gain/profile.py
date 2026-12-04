"""Account for native PACES overhead on the 147 registered nine-candidate motion requests."""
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
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.frozen import fingerprint, inputs_from, read_lines, write_lines
from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.run import ROOT, digest, save_json


HISTORY = ROOT / "experiments/piper_motion_tail/data/native_frozen"
SOURCES = ("experiments/piper_no_gain/profile.py", "experiments/piper_motion_tail/profile.py",
           "experiments/piper_motion_tail/second.py", "experiments/piper_motion_tail/kernel.c",
           "experiments/piper_transfer/planner.py", "experiments/piper_transfer/screening.py")
METHODS = ("full", "optimized")


def stages(kernel):
    return [(kernel, name, "native_" + name) for name in ("effort", "supported", "estimate", "prefix", "upper")] + [
        (screening, "_proposal", "dual_proposal"), (second, "_floor", "prefix_setup"),
        (planner, "_array", "input_validation"), (planner, "_prediction", "prediction"),
        (planner, "frozen_dynamics", "dynamics"), (planner, "_solve_horizon", "candidate_qp")]


def collect(out, cpu):
    environment = resources(cpu)
    build = second.require_native()
    kernel = second._load()[0]
    records, locked = registered_inputs()
    requests = {i: inputs_from(records[i]) for i in locked}
    full = lambda request: screening.solve("full", request)
    solvers = dict(full=full, optimized=second.solve_native)
    for solve in solvers.values():
        plan, _ = solve(requests[locked[0]])
        check_queue(plan, requests[locked[0]])
    clock = Clock()
    rows = []
    with ExitStack() as stack:
        for mod, name, stage in stages(kernel):
            stack.enter_context(patch.object(mod, name, clock.wrap(getattr(mod, name), stage)))
        for sweep in range(8):
            order = locked if sweep % 4 in (0, 3) else list(reversed(locked))
            for i in order:
                for method in (METHODS if (i+sweep) % 2 == 0 else METHODS[::-1]):
                    clock.start()
                    start = perf_counter_ns()
                    plan, meta = solvers[method](requests[i])
                    check_queue(plan, requests[i])
                    queue = plan.commands.copy()
                    elapsed = perf_counter_ns() - start
                    clock.times["unattributed"] = elapsed - sum(clock.times.values())
                    rows.append(dict(sweep=sweep, release=i, method=method, wall_ns=elapsed,
                            solved=len(plan.candidates), gate_open=bool(meta.get("gate_open", False)),
                            certificate_ns=meta["certificate_ns"], gate_ns=meta.get("gate_ns", 0),
                            counts=clock.calls, exclusive_ns=clock.times,
                            digest=fingerprint(plan.horizon,plan.objective,queue)))
                if rows[-2]["digest"] != rows[-1]["digest"] or any(r["solved"] != 9 for r in rows[-2:]):
                    raise RuntimeError("Different frozen decision or candidate count")
    end = resources(cpu)
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out/"clocks.jsonl.gz", rows)
    save_json(out/"protocol.json",dict(start=environment, end=end, build=build, locked=locked,
              archive_sha256=digest(ARCHIVE), sweeps=8, sources={f:digest(ROOT/f) for f in SOURCES},
              timing="Eight balanced forward/reverse sweeps, each method first four times per input. Exclusive nested wall clocks include probe overhead. The outer timer ends after torque validation and copy."))
    save_json(out/"sha256.json",{f:digest(out/f) for f in ("protocol.json","clocks.jsonl.gz")})


def us(values, p=50):
    return float(np.percentile(values,p)/1000)


def partition(selected, full):
    walls = [r["wall_ns"] for r in selected]
    comparisons = [full[r["sweep"], r["release"]] for r in selected]
    return dict(inputs=len({r["release"] for r in selected}),calls=len(selected),
                full_p95_us=us([r["wall_ns"] for r in comparisons],95),native_p95_us=us(walls,95),
                paired_median_delta_us=us([r["wall_ns"]-f["wall_ns"] for r,f in zip(selected,comparisons)]),
                median_gate_us=us([r["gate_ns"] for r in selected]),
                median_postgate_certificate_us=us([r["certificate_ns"]-r["gate_ns"] for r in selected]))


def historical(locked):
    manifest = json.loads((HISTORY/"sha256.json").read_text())
    if not all(digest(HISTORY/name) == h for name,h in manifest.items()):
        raise ValueError("Historical archive changed")
    rows = [r for r in read_lines(HISTORY/"calls.jsonl.gz") if r["release"] in locked and r["method"] in METHODS]
    full = {(r["sweep"],r["release"]):r for r in rows if r["method"]=="full"}
    native = [r for r in rows if r["method"]=="optimized"]
    if len(full) != 12*len(locked) or len(native)!=len(full):
        raise ValueError("Unexpected historical population")
    for r in native:
        f=full[r["sweep"],r["release"]]
        if r["digest"] != f["digest"] or r["solved"] != f["solved"] or f["solved"]!=9:
            raise ValueError("Archived paired calls differ")
    groups = {name:partition([r for r in native if r["gate_open"]==opened],full)
              for name,opened in (("opened",True),("bypassed",False))}
    ranks = {}
    for method in METHODS:
        sorted_rows = sorted([r for r in rows if r["method"]==method],key=lambda r:r["wall_ns"])
        n=len(sorted_rows)
        index=.95*(n-1)
        band = sorted_rows[int(.93*n):int(.97*n)]
        bracketing = [{k:r.get(k) for k in ("release","sweep","wall_ns","gate_open","certificate_ns")}
                      for r in sorted_rows[int(np.floor(index)):int(np.ceil(index))+1]]
        ranks[method]=dict(p95_us=us([r["wall_ns"] for r in sorted_rows],95), zero_based_fractional_index=index,
                           bracketing=bracketing,band_count=len(band),band_solved_nine=sum(r["solved"]==9 for r in band),
                           band_gate_open=sum(bool(r.get("gate_open")) for r in band),
                           band_paired_median_us=us([r["wall_ns"]-full[r["sweep"],r["release"]]["wall_ns"] for r in band]) if method=="optimized" else None)
    cut=us([full[r["sweep"],r["release"]]["wall_ns"] if r["gate_open"] else r["wall_ns"] for r in native],95)
    return dict(p95_rank_bands=ranks,groups=groups,opened_releases=sorted({r["release"] for r in native if r["gate_open"]}),
                marginal_gap_us=ranks["optimized"]["p95_us"]-ranks["full"]["p95_us"],
                retrospective_p95_with_open_calls_replaced_by_paired_scan_us=cut,
                substitution="Within each archived sweep, replace the eight opened requests by the time of that release's measured full scan. This descriptive substitution does not include a dispatch or an oracle for future requests.",
                manifest_sha256=digest(HISTORY/"sha256.json"))


def report(folder):
    for name,h in json.loads((folder/"sha256.json").read_text()).items():
        if digest(folder/name)!=h:
            raise ValueError("Profile archive changed")
    rows=read_lines(folder/"clocks.jsonl.gz")
    _,locked=registered_inputs()
    protocol=json.loads((folder/"protocol.json").read_text())
    if protocol["locked"]!=locked or protocol["archive_sha256"]!=digest(ARCHIVE):
        raise ValueError("Different locked inputs")
    indexed={(r["method"],r["sweep"],r["release"]):r for r in rows}
    if len(indexed)!=len(rows) or set(indexed)!={(m,s,i) for m in METHODS for s in range(8) for i in locked}:
        raise ValueError("Incomplete profile")
    full={(r["sweep"],r["release"]):r for r in rows if r["method"]=="full"}
    native=[r for r in rows if r["method"]=="optimized"]
    for r in rows:
        if r["digest"]!=full[r["sweep"],r["release"]]["digest"] or r["solved"]!=9 or sum(r["exclusive_ns"].values())!=r["wall_ns"]:
            raise ValueError("Decision, work or exclusive clock reconstruction mismatch")
    groups={}
    for name,opened in (("opened",True),("bypassed",False)):
        subset=[r for r in native if r["gate_open"]==opened]
        metrics=partition(subset,full)
        pairs=[full[r["sweep"],r["release"]] for r in subset]
        labels=sorted({k for r in subset+pairs for k in r["exclusive_ns"]})
        metrics["stages"]={k:dict(native_p50_us=us([r["exclusive_ns"].get(k,0) for r in subset]),
                                   paired_median_delta_us=us([r["exclusive_ns"].get(k,0)-f["exclusive_ns"].get(k,0) for r,f in zip(subset,pairs)]),
                                   calls=sum(r["counts"].get(k,0) for r in subset)) for k in labels}
        groups[name]=metrics
    return dict(historical=historical(locked),probed=groups,profile_manifest_sha256=digest(folder/"sha256.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmds=parser.add_subparsers(dest="mode",required=True)
    run=cmds.add_parser("run")
    run.add_argument("--cpu",type=int,required=True)
    run.add_argument("--out",type=Path,required=True)
    summarize=cmds.add_parser("report")
    summarize.add_argument("--data",type=Path,required=True)
    summarize.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.mode=="run":
        collect(args.out,args.cpu)
    else:
        save_json(args.out,report(args.data))

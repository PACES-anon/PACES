"""Paired replay of the registered 147 no-gain inputs inside complete frozen sweeps."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_gate import frozen as registered
from experiments.piper_motion_tail import confirm_native, frozen as previous, second
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_screening.frozen import inputs_from, read_lines, write_lines
from experiments.piper_transfer import screening
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import planner, selection


METHOD_MAP = {"full": "canonical full scan", "gated": "previous native gate", "optimized": "no-gain gate"}
SOURCE = Path(__file__).relative_to(ROOT).as_posix()
SEED = 20261119
DRAWS = 2000


def comparisons(calls, indices, rounds):
    selected = set(indices)
    sizes = {}
    times = {}
    dispatch = {}
    by_half = {}
    for method in METHOD_MAP:
        rows = [r for r in calls if r["method"] == method and r["release"] in selected]
        sweeps = [sorted((r for r in rows if r["sweep"] == j),key=lambda r:r["release"]) for j in range(rounds)]
        if any([r["release"] for r in sweep] != sorted(selected) for sweep in sweeps):
            raise ValueError("Unpaired release in a frozen sweep")
        sizes[method] = len(rows)
        times[method] = np.asarray([[r["wall_ns"] for r in sweep] for sweep in sweeps])/1e3
        for sweep in sweeps[1:]:
            if [(r["gate_open"],r["stop_before"]) for r in sweep if "gate_open" in r] != [
                    (r["gate_open"],r["stop_before"]) for r in sweeps[0] if "gate_open" in r]:
                raise ValueError("Scheduling changed across identical inputs")
        dispatch[method] = dict(open_per_sweep=sum(bool(r.get("gate_open")) for r in sweeps[0]),
                                bypass_per_sweep=sum(r.get("gate_open") is False for r in sweeps[0]),
                                wasted_opens_per_sweep=sum(bool(r.get("gate_open")) and r["stop_before"] is None
                                                          for r in sweeps[0]))
        by_half[method] = [float(np.percentile(v,95)) for v in np.array_split(times[method],2)]
    after = times["optimized"]
    draws = np.random.default_rng(SEED).integers(rounds,size=(DRAWS,rounds))
    out = {}
    for name in ("full","gated"):
        before = times[name]
        differences = np.asarray([np.percentile(after[ids],95)-np.percentile(before[ids],95) for ids in draws])
        per_round = np.percentile(after,95,axis=1)-np.percentile(before,95,axis=1)
        out[name] = dict(p95_delta_us=float(np.percentile(after,95)-np.percentile(before,95)),
                         ci95_us=np.percentile(differences,[2.5,97.5]).tolist(),
                         paired_call_median_delta_us=float(np.median(after-before)),
                         rounds_faster=int(np.sum(per_round<0)), per_round_delta_us=per_round.tolist())
    return dict(inputs=len(indices), paired_rounds=rounds, calls=sizes, dispatch=dispatch,
                p95_us_by_half=by_half, optimized_minus_comparator=out)


def summary(records, locked, calls, decisions, rounds):
    with confirm_native.frozen_orders(rounds):
        report = previous.summarize(records,locked,decisions,calls)
    if any(r.get("native_dispatch") is not True for r in calls if r["method"] != "full"):
        raise ValueError("Missing native-dispatch record in the registered benchmark")
    report["frozen_subgroups"] = {
        label:comparisons(calls,idx,rounds)
        for label,idx in (("registered_147",locked),("motion",[i for i,r in enumerate(records) if r["time_s"]<6]),
                          ("hold",[i for i,r in enumerate(records) if r["time_s"]>=6]))}
    return report


def provenance():
    names = set(registered.SOURCES) | {SOURCE, "experiments/piper_no_gain/planner.py", "experiments/piper_no_gain/selection.py",
             "experiments/piper_motion_tail/frozen.py", "experiments/piper_motion_tail/confirm_native.py",
             "experiments/piper_motion_tail/second.py", "experiments/piper_motion_tail/kernel.c",
             "experiments/piper_motion_tail/optimized.py"}
    return {name:digest(ROOT/name) for name in sorted(names)}


def run(folder, cpu, rounds):
    env = resources(cpu)
    build = second.require_native()
    confirm_native.check_build(build)
    confirm_native.numeric_mode()
    if selection.select(selection.DEVELOPMENT)["threshold"] != planner.THRESHOLD:
        raise ValueError("Gate threshold differs from the development-only selection")
    records, locked = registered.registered_inputs()
    requests = [inputs_from(r) for r in records]
    solvers = {"full":lambda x:screening.solve("full",x), "gated":second.solve_native, "optimized":planner.solve}
    calls, decisions = [], []
    for method,solver in solvers.items():
        registered.measure(method,requests[0],solver)
    with confirm_native.frozen_orders(rounds):
        for sweep, i, method in previous.schedule(len(records)):
            plan, row = registered.measure(method,requests[i],solvers[method])
            if method == "full" and sweep == 0:
                decisions.append(dict(release=i, horizon=plan.horizon, objective=plan.objective,
                                      commands=plan.commands.tolist(), scores=row["scores"]))
            calls.append(dict(**row,sweep=sweep,release=i))
    end_env = resources(cpu)
    confirm_native.numeric_mode()
    save_json(folder/"summary.json", summary(records,locked,calls,decisions,rounds))
    write_lines(folder/"calls.jsonl.gz",calls)
    write_lines(folder/"decisions.jsonl.gz",decisions)
    save_json(folder/"protocol.json", dict(methods=METHOD_MAP, rounds=rounds, cpu=cpu, start=env, end=end_env, build=build,
              archive_sha256=digest(registered.ARCHIVE), locked=locked, sources=provenance(),
              subgroup_source_sha256=digest(registered.ORIGINAL/"calls.jsonl.gz"),
              development_source_sha256=digest(selection.DEVELOPMENT),
              timing="Identical 400 frozen observations, one warm-up per method, all six method orders repeated, "
                     "alternating sweep directions. Timer covers dispatch, complete solution, validation and queue copy.",
              inference=dict(unit="paired complete sweeps on fixed releases", seed=SEED, draws=DRAWS,
                             quantity="optimized marginal P95 minus comparator marginal P95 in microseconds")))
    save_json(folder/"sha256.json",{name:digest(folder/name) for name in previous.FILES})


def verify(folder):
    if json.loads((folder/"sha256.json").read_text()) != {name:digest(folder/name) for name in previous.FILES}:
        raise ValueError("Frozen data checksum mismatch")
    proto = json.loads((folder/"protocol.json").read_text())
    confirm_native.check_build(proto["build"])
    records, locked = registered.registered_inputs()
    if (proto["locked"] != locked or proto["archive_sha256"] != digest(registered.ARCHIVE)
            or proto["methods"] != METHOD_MAP or proto["sources"] != provenance()
            or proto["subgroup_source_sha256"] != digest(registered.ORIGINAL/"calls.jsonl.gz")
            or proto["development_source_sha256"] != digest(selection.DEVELOPMENT)):
        raise ValueError("Frozen inputs, gate source or subgroup membership changed")
    rebuilt = summary(records,locked,read_lines(folder/"calls.jsonl.gz"),read_lines(folder/"decisions.jsonl.gz"),proto["rounds"])
    if rebuilt != json.loads((folder/"summary.json").read_text()):
        raise ValueError("Frozen summary differs from raw calls")
    print(f"Verified {rebuilt['calls']} calls and all pruned suffixes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    collect = modes.add_parser("run")
    collect.add_argument("--out",type=Path,required=True)
    collect.add_argument("--rounds",type=int,default=24)
    collect.add_argument("--cpu",type=int)
    modes.add_parser("verify").add_argument("--data",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.data)
        return
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/"frozen"
        stage.mkdir()
        run(stage,args.cpu,args.rounds)
        stage.rename(args.out)


if __name__ == "__main__":
    main()

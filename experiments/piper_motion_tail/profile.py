"""Diagnose the original gate on published frozen motion inputs; reconstruct historical tail ranks."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from experiments.piper_screening import gated
from experiments.piper_screening.benchmark_env import resources, check_queue
from experiments.piper_screening.frozen import DATA, fingerprint, inputs_from, read_lines, write_lines
from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.run import ROOT, digest, save_json


ARCHIVE = DATA / "replans.jsonl.gz"
STAGES = ((gated, "effort_ratio", "gate"), (screening, "_supported", "support"),
          (screening, "_lower_time", "time_floor"), (screening, "_prefix_floor", "floor_validation"),
          (screening, "_proposal", "dual_proposal"), (screening, "_upper", "upper"),
          (planner, "_array", "validate_inputs"), (planner, "_prediction", "prediction"),
          (planner, "frozen_dynamics", "dynamics"), (planner, "_solve_horizon", "candidate_qp"))
METHODS = ("full", "gated")
HISTORICAL = ROOT / "experiments/piper_hold_tail/data/paired/array"


class Clock:
    """Nested wall spans, assigning _proposal to its own bin inside _prefix_floor."""

    def start(self):
        self.times, self.calls = {}, {}
        self.children = [0]

    def wrap(self, fun, name):
        def measured(*args, **kwargs):
            self.children.append(0)
            begin = perf_counter_ns()
            try:
                return fun(*args, **kwargs)
            finally:
                elapsed = perf_counter_ns() - begin
                descendants = self.children.pop()
                self.children[-1] += elapsed
                self.times[name] = self.times.get(name, 0) + elapsed - descendants
                self.calls[name] = self.calls.get(name, 0) + 1
        return measured


def measure(inputs, method, clock):
    clock.start()
    begin = perf_counter_ns()
    plan, meta = gated.solve(inputs) if method == "gated" else screening.solve("full", inputs)
    check_queue(plan, inputs)
    commands = plan.commands.copy()
    wall = perf_counter_ns() - begin
    clock.times["remaining"] = wall - sum(clock.times.values())
    return dict(method=method, wall_ns=wall, certificate_ns=meta["certificate_ns"],
                gate_ns=meta.get("gate_ns", 0), gate_open=meta.get("gate_open", False),
                stop=meta["stop_before"], solved=len(plan.candidates), exclusive_ns=clock.times,
                counts=clock.calls, digest=fingerprint(plan.horizon, plan.objective, commands))


def run(out, cpu):
    env = resources(cpu)
    records = [r for r in read_lines(ARCHIVE) if r["time_s"] < 6.]
    if len(records) != 300:
        raise ValueError("Expected the 300 published motion releases")
    inputs = [inputs_from(r) for r in records]
    clock = Clock()
    for method in METHODS:
        measure(inputs[0], method, clock)
    rows = []
    with ExitStack() as patches:
        for module, function, label in STAGES:
            patches.enter_context(patch.object(module, function, clock.wrap(getattr(module, function), label)))
        for rnd in range(4):
            ordering = range(len(inputs)) if rnd in (0, 3) else reversed(range(len(inputs)))
            for i in ordering:
                methods = METHODS if (rnd+i)%2 == 0 else METHODS[::-1]
                for method in methods:
                    rows.append(dict(release=i, round=rnd, **measure(inputs[i], method, clock)))
                if rows[-2]["digest"] != rows[-1]["digest"]:
                    raise ValueError(f"Gated result differs on release {i}")
    out.mkdir(parents=True, exist_ok=False)
    write_lines(out/"clocks.jsonl.gz", rows)
    save_json(out/"protocol.json", dict(environment=env, end_environment=resources(cpu), inputs_sha256=digest(ARCHIVE),
              clock="Exclusive wrapper wall times including observer cost. Timer covers the frozen-input solve, queue validation and copy.",
              order="Four sweeps, two orders per release, equally often forward and backward. One untimed warm-up per method.",
              source={p:digest(ROOT/p) for p in ("experiments/piper_motion_tail/profile.py", "experiments/piper_transfer/planner.py",
              "experiments/piper_transfer/screening.py", "experiments/piper_screening/gated.py")}))
    save_json(out/"sha256.json", {name:digest(out/name) for name in ("protocol.json","clocks.jsonl.gz")})


def med(values):
    return float(np.median(values) / 1000)


def old_ranks(budget):
    by_method = {}
    for m in METHODS:
        entries = [r for f in sorted(HISTORICAL.glob(f"r*-{budget}-{m}/replans.jsonl.gz"))
                   for r in read_lines(f) if r["tick"] < 3000 and r["status"] != "busy"]
        if len(entries) != 3600:
            raise ValueError("Expected the prior twelve-round archive")
        entries.sort(key=lambda r:r["latency_ns"])
        band = entries[int(.93*len(entries)):int(.97*len(entries))]
        opened = [r for r in band if r.get("screening", {}).get("gate_open")]
        by_method[m] = dict(motion_p95_us=float(np.percentile([r["latency_ns"] for r in entries],95)/1000),
                            rank_band_n=len(band), rank_band_gate_open=len(opened),
                            candidates={str(n):sum(r["candidate_solves"] == n for r in band) for n in range(4,10)},
                            median_certificate_us=med([r["certificate_ns"] for r in band]),
                            open_after_gate_median_us=med([r["certificate_ns"]-r["screening"]["gate_ns"] for r in opened]) if opened else None,
                            open_gate_median_us=med([r["screening"]["gate_ns"] for r in opened]) if opened else None)
    return by_method


def report(folder):
    hashes = json.loads((folder/"sha256.json").read_text())
    if not all(digest(folder/k) == v for k,v in hashes.items()):
        raise ValueError("Profile manifest mismatch")
    rows = read_lines(folder/"clocks.jsonl.gz")
    indexed = {(r["round"],r["release"],r["method"]): r for r in rows}
    if len(rows) != len(indexed) or len(rows) != 4*300*2:
        raise ValueError("Incomplete frozen sweeps")
    groups = {}
    full = lambda g: indexed[g["round"],g["release"],"full"]
    for label in ("open_nine","open_saved","bypass","open","all"):
        sel = [r for r in rows if r["method"]=="gated" and (
            label=="all" or label=="bypass" and not r["gate_open"] or r["gate_open"] and (
            label=="open" or label=="open_nine" and r["solved"]==9 or label=="open_saved" and r["solved"]<9))]
        stages = {}
        for key in [s[-1] for s in STAGES]+["remaining"]:
            stages[key] = dict(gated_p50_us=med([r["exclusive_ns"].get(key,0) for r in sel]),
                               full_p50_us=med([full(r)["exclusive_ns"].get(key,0) for r in sel]),
                               paired_median_delta_us=med([r["exclusive_ns"].get(key,0)-full(r)["exclusive_ns"].get(key,0) for r in sel]),
                               gated_total_calls=sum(r["counts"].get(key,0) for r in sel))
        groups[label]=dict(calls=len(sel), inputs=len({r["release"] for r in sel}), stages=stages,
                           paired_median_wall_delta_us=med([r["wall_ns"]-full(r)["wall_ns"] for r in sel]),
                           median_certificate_us=med([r["certificate_ns"] for r in sel]))
    for r in rows:
        if sum(r["exclusive_ns"].values()) != r["wall_ns"] or r["digest"] != full(r)["digest"]:
            raise ValueError("Stage reconstruction or full-scan replay failed")
    return dict(frozen=groups, historical_p95_rank_bands={b:old_ranks(b) for b in (50,100)},
                rank_window="3600 motion requests per budget and method, sorted by service time, ranks [93%,97%). Different observations can occupy each marginal percentile.",
                profile_manifest_sha256=digest(folder/"sha256.json"), previous_layout_sha256=digest(HISTORICAL/"sha256.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    collect = cmds.add_parser("run")
    collect.add_argument("--cpu", type=int)
    collect.add_argument("--out", type=Path, required=True)
    summarize = cmds.add_parser("report")
    summarize.add_argument("--data", type=Path, required=True)
    summarize.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        run(args.out,args.cpu)
    else:
        save_json(args.out, report(args.data))

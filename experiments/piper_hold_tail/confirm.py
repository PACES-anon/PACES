"""Compare PiPER telemetry layouts in independent, release-interleaved interpreters."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_gate import delayed as paired, interleaved as previous
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.gated import solve as solve_gated
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json


STORAGE = ("legacy", "array")
SOURCES = (*paired.SOURCES, "experiments/piper_gate/interleaved.py", "experiments/piper_gate/delayed.py",
           "experiments/piper_hold_tail/confirm.py", "experiments/piper_hold_tail/optimized.py")


class ArrayController(previous.Controller):
    """Change the lifetime of the recorded physical samples; retain the same planning worker."""

    def __init__(self, method, budget, solve):
        from .optimized import ArrayTrace

        super().__init__(method, budget, solve)
        self.samples = ArrayTrace(loop.TICKS + 1, self.samples[0])

    def physical_arrays(self):
        return self.samples.as_arrays() | dict(tick=np.arange(loop.TICKS + 1), pre_step_bias=self.bias,
                                               source_release=self.sources, queue_row=self.rows)


def campaign(rounds):
    """Each budget has three layout-leading blocks per six rounds, in both directions."""
    if rounds <= 0 or rounds % len(paired.ORDERS):
        raise ValueError("Choose a positive multiple of six rounds")
    blocks = []
    for r in range(rounds):
        budgets = loop.BUDGETS_MS if r % 2 == 0 else loop.BUDGETS_MS[::-1]
        for b in budgets:
            layouts = STORAGE if (r + loop.BUDGETS_MS.index(b)) % 2 == 0 else STORAGE[::-1]
            blocks.extend(dict(round=r+1, budget_ms=b, storage=s) for s in layouts)
    return blocks


def schedule(storage, rounds):
    return [dict(round=b["round"], budget_ms=b["budget_ms"], method=m,
                 directory=f"r{b['round']:02d}-{b['budget_ms']}-{m}")
            for b in campaign(rounds) if b["storage"] == storage for m in paired.METHODS]


def advance_plants(controllers, round_id):
    # Only the three planner calls rotate. Each plant injects its own elapsed time.
    for tick in range(loop.TICKS):
        for ctrl in controllers.values():
            ctrl.accept_ready(tick)
        if tick % loop.STRIDE == 0:
            for method in previous.order(round_id, tick // loop.STRIDE):
                controllers[method].launch(tick)
        for ctrl in controllers.values():
            ctrl.step(tick)


def tails(log):
    """Associate each capacity miss with the outstanding request that prevented its launch."""
    launched = []
    events = []
    for record in log:
        if record["status"] == "busy":
            if not launched:
                raise ValueError("A busy release has no preceding launched request")
            owner = launched[-1]
            if record["tick"] * loop.TICK_NS >= owner["tick"] * loop.TICK_NS + owner["latency_ns"]:
                raise ValueError("Busy worker already finished its plan")
            events.append(dict(missed_tick=record["tick"], owner_tick=owner["tick"],
                               owner_latency_ns=owner["latency_ns"], owner_status=owner["status"],
                               owner_certificate_ns=owner["certificate_ns"],
                               owner_candidate_solves=owner["candidate_solves"]))
        else:
            launched.append(record)
    def maximum(records):
        if not records:
            return None
        slowest = max(records, key=lambda r:r["latency_ns"])
        return {k:slowest[k] for k in ("tick","latency_ns","status","certificate_ns","candidate_solves")}
    return dict(busy_events=events, longest_hold=maximum([r for r in launched if r["tick"] >= paired.MOVE_TICKS]),
                longest_motion=maximum([r for r in launched if r["tick"] < paired.MOVE_TICKS]))


def summarize(folder, entries):
    groups = paired.group_summary(folder, entries)
    for group in groups:
        selected = [e for e in entries if (e["budget_ms"],e["method"]) == (group["budget_ms"],group["method"])]
        results = []
        for e in selected:
            results.append(dict(round=e["round"], **tails(loop.load_log(folder/e["directory"]))))
        group["tail_by_round"] = results
        group["missed_releases"] = sum(len(r["busy_events"]) for r in results)
        for phase in ("motion","hold"):
            peaks = [dict(round=r["round"], **r[f"longest_{phase}"]) for r in results if r[f"longest_{phase}"]]
            group[f"slowest_{phase}"] = max(peaks, key=lambda r:r["latency_ns"]) if peaks else None
    return groups


def prepare(folder, storage, rounds, cpu):
    env = resources(cpu)
    entries = schedule(storage, rounds)
    meta = protocol()
    meta["source_sha256"].update({p:digest(ROOT/p) for p in SOURCES})
    meta.update(protocol_version=5, storage=storage, rounds=rounds, schedule=entries, environment=env,
                selection="Full scan, original PACES and the previously frozen gate.",
                timing="Original wall timer from observation through validated complete queue copy. "
                       "Ordinary GC enabled. No timing probes or manual collections. Each controller charges only its own measured delay.",
                execution="Three independent MuJoCo plants and workers on a common 2 ms simulated actuator clock. "
                          "Release order rotates by slot and round through all six method permutations. "
                          "Methods share the same layout of the recorded physical trajectory inside each interpreter.",
                storage_effect="Legacy retains a dictionary and Python lists for each physical sample. "
                               "Array copies the same samples into episode-sized numeric channels as they arrive.",
                archive="Full queues and measured timing for each launched request, hashes for each frozen query and physical channel.")
    save_json(folder/"protocol.json", meta)
    inputs = loop.freeze_input(loop.Plant(), 0, loop.STRIDE)
    for method in paired.METHODS:
        plan, _ = paired.solve_method(method, inputs, solve_gated)
        check_queue(plan, inputs)
    return entries


def measure_block(folder, storage, entries):
    cls = previous.Controller if storage == "legacy" else ArrayController
    first = entries[0]
    ctrls = {m:cls(m, first["budget_ms"], solve_gated) for m in paired.METHODS}
    advance_plants(ctrls, first["round"])
    for entry in entries:
        previous.store(folder/entry["directory"], ctrls[entry["method"]])


def finish(folder, cpu, entries):
    save_json(folder/"environment_end.json", resources(cpu))
    save_json(folder/"summary.json", summarize(folder, entries))
    files = ["protocol.json", "summary.json", "environment_end.json", *(e["directory"]+"/sha256.json" for e in entries)]
    save_json(folder/"sha256.json", {p:digest(folder/p) for p in files})


def run_one(folder, cpu, storage, rounds, coordinator=False):
    if not gc.isenabled():
        raise RuntimeError("Automatic GC must be enabled")
    entries = prepare(folder, storage, rounds, cpu)
    if coordinator:
        print("ready", flush=True)
    for j in range(0,len(entries),len(paired.METHODS)):
        block = entries[j:j+len(paired.METHODS)]
        label = f"{storage} round {block[0]['round']} budget {block[0]['budget_ms']}"
        if coordinator and sys.stdin.readline().strip() != label:
            raise RuntimeError("Coordinator scheduling request differs from this worker's registered block")
        measure_block(folder, storage, block)
        print(label, flush=True)
    if coordinator and sys.stdin.readline().strip() != "finalize":
        raise RuntimeError("Coordinator ended before campaign finalization")
    finish(folder, cpu, entries)


def receive(worker, expected):
    line = worker.stdout.readline().strip()
    if line != expected:
        raise RuntimeError(f"Worker failed or returned an unexpected block label: {line!r} (expected {expected!r})")


def run_pair(folder, cpu, rounds):
    blocks = campaign(rounds)
    save_json(folder/"protocol.json", dict(rounds=rounds, blocks=blocks, methods=paired.METHODS, cpu=cpu,
              grouping="Two independently initialized persistent Python interpreters on the same logical CPU. "
                       "The coordinator blocks until one entire three-plant episode block is stored, then wakes the other layout. "
                       "Both are warm before timing. Work runs sequentially. Budget and layout precedence alternate."))
    workers = {}
    with ExitStack() as stack:
        try:
            for storage in STORAGE:
                (folder/storage).mkdir()
                cmd = [sys.executable, "-B", "-m", "experiments.piper_hold_tail.confirm", "_worker",
                       "--storage", storage, "--out", str(folder/storage), "--rounds", str(rounds)]
                if cpu is not None:
                    cmd.extend(("--cpu",str(cpu)))
                worker = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
                workers[storage] = stack.enter_context(worker)
                receive(worker, "ready")
            for b in blocks:
                worker = workers[b["storage"]]
                label = f"{b['storage']} round {b['round']} budget {b['budget_ms']}"
                print(label, file=worker.stdin, flush=True)
                receive(worker, label)
                print(label, flush=True)
            for w in workers.values():
                print("finalize", file=w.stdin, flush=True)
                w.stdin.close()
                if w.wait() != 0:
                    raise RuntimeError("A layout worker failed during archive finalization")
        finally:
            for w in workers.values():
                if w.poll() is None:
                    w.terminate()
    manifests = ["protocol.json", *(f"{s}/sha256.json" for s in STORAGE)]
    save_json(folder/"sha256.json", {p:digest(folder/p) for p in manifests})


def verify_layout(folder, require_bitwise):
    loop.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    entries = schedule(meta["storage"], meta["rounds"])
    if meta["schedule"] != entries:
        raise ValueError("Layout episode schedule changed")
    audits = []
    for entry in entries:
        with TemporaryDirectory() as t:
            temp = Path(t)
            path = temp/entry["directory"]
            previous.expand(folder/entry["directory"], path)
            loop.verify_episode(path, entry)
            if entry["method"] == "gated":
                audit = paired.audit_gated(temp, entry, require_bitwise)
                if audit["hold_matching_solved_and_stop"] != audit["hold_requests"]:
                    raise ValueError("A gated hold differed from original PACES in work or stopping location")
                audits.append(audit)
    loop.compare_summary(json.loads((folder/"summary.json").read_text()), summarize(folder, entries), meta["storage"])
    sums = ("solved", "bitwise", "torques", "full_candidates", "gated_candidates", "hold_requests",
            "hold_matching_solved_and_stop", "hold_original_paces_candidates", "hold_gated_candidates")
    return dict(manifest_sha256=digest(folder/"sha256.json"), episodes=len(entries), physics_steps=len(entries)*loop.TICKS,
                gated_audit={k:sum(x[k] for x in audits) for k in sums} |
                    dict(max_objective_error=max(x["max_objective_error"] for x in audits),
                         max_torque_error_nm=max(x["max_torque_error_nm"] for x in audits)), episode_audits=audits)


def verify(folder, require_bitwise):
    loop.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    if "blocks" not in meta:
        return verify_layout(folder, require_bitwise)
    if meta["blocks"] != campaign(meta["rounds"]):
        raise ValueError("Unexpected layout crossover schedule")
    return dict(manifest_sha256=digest(folder/"sha256.json"), layouts={
        s:verify_layout(folder/s, require_bitwise) for s in STORAGE})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "run-pair", "_worker"):
        command = cmds.add_parser(name)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--cpu", type=int)
        command.add_argument("--rounds", type=int, default=6)
        if name != "run-pair":
            command.add_argument("--storage", choices=STORAGE, required=True)
    audit = cmds.add_parser("verify")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--out", type=Path)
    audit.add_argument("--require-bitwise", action="store_true")
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.data, args.require_bitwise)
        if args.out:
            save_json(args.out, report)
        print(json.dumps(report, indent=2))
        return
    if args.command == "_worker":
        run_one(args.out, args.cpu, args.storage, args.rounds, coordinator=True)
        return
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a fresh output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as t:
        stage = Path(t)/"campaign"
        stage.mkdir()
        if args.command == "run-pair":
            run_pair(stage, args.cpu, args.rounds)
        else:
            run_one(stage, args.cpu, args.storage, args.rounds)
        stage.rename(out)


if __name__ == "__main__":
    main()

"""Release-interleaved measured-delay confirmation on three independent PiPER plants."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer import planner
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json
from . import delayed as paired


def entries():
    return [dict(round=r+1, budget_ms=budget, method=m, directory=f"r{r+1:02d}-{budget}-{m}")
            for r in range(6) for budget in (loop.BUDGETS_MS if r % 2 == 0 else loop.BUDGETS_MS[::-1])
            for m in paired.METHODS]


def order(round_id, slot):
    return paired.ORDERS[(round_id-1+slot) % len(paired.ORDERS)]


def array_bytes(array):
    value = np.asarray(array)
    return np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<")).tobytes()


def input_hash(inputs):
    # The schema, field shapes, dtypes, and endianness are part of the identity.
    result = sha256()
    for k, v in sorted(inputs.items()):
        a = np.asarray(v)
        result.update(json.dumps([k, list(a.shape), a.dtype.kind, a.dtype.itemsize]).encode())
        result.update(array_bytes(a))
    return result.hexdigest()


def physical_hashes(physics):
    return {k: dict(shape=list(v.shape), dtype=v.dtype.name, sha256=sha256(array_bytes(v)).hexdigest())
            for k, v in physics.items()}


class Controller:
    """Independent queue and actuator clock for one method."""
    def __init__(self, method, budget, solve_gated):
        self.method = method
        self.budget = budget
        self.solve_gated = solve_gated
        self.plant = loop.Plant()
        self.pending = self.active = self.details = None
        self.records = []
        self.samples = [self.plant.sample()]
        self.bias = np.empty((loop.TICKS, planner.JOINTS))
        self.sources = np.full(loop.TICKS, -1, dtype=np.int32)
        self.rows = np.full(loop.TICKS, -1, dtype=np.int16)

    def solve(self, method, inputs, *, fixed_horizon):
        plan, self.details = paired.solve_method(method, inputs, self.solve_gated)
        return plan, self.details

    def accept_ready(self, tick):
        if self.pending is not None and self.pending["ready_tick"] <= tick:
            if self.pending["status"] == "installed":
                self.active = self.pending
            self.pending = None

    def launch(self, tick):
        if self.pending is not None:
            self.records.append(dict(tick=tick, status="busy"))
            return
        self.details = None
        self.pending = loop.measured_request(self.plant, tick, self.method, None, self.budget,
                                             self.solve, check_queue)
        if self.details is not None:
            self.pending["screening"] = {k:v for k,v in self.details.items()
                                         if k not in ("solved", "stop_before", "certificate_ns")}
        self.records.append(self.pending)
        self.accept_ready(tick)

    def step(self, tick):
        self.bias[tick] = self.plant.data.qfrc_bias[self.plant.dof_ids]
        command = self.bias[tick]
        if self.active is not None:
            row = (tick-self.active["tick"]) // loop.STRIDE
            if row < self.active["horizon"]:
                self.rows[tick] = row
                self.sources[tick] = self.active["tick"] // loop.STRIDE
                command = self.active["commands"][row]
        self.samples.append(self.plant.step(command))

    def physical_arrays(self):
        return arrays(self.samples, self.bias, self.sources, self.rows)


def arrays(samples, bias, sources, rows):
    physics = {k: np.asarray([s[k] for s in samples]) for k in samples[0]}
    return physics | dict(tick=np.arange(loop.TICKS+1), pre_step_bias=bias, source_release=sources, queue_row=rows)


def store(folder, ctrl):
    folder.mkdir()
    physics = ctrl.physical_arrays()
    summary = loop.episode_summary(ctrl.plant, ctrl.records, physics)
    save_json(folder/"summary.json", summary)
    save_json(folder/"physical_channels.json", physical_hashes(physics))
    with gzip.open(folder/"replans.jsonl.gz", "wt") as log:
        for record in ctrl.records:
            compact = record.copy()
            if compact["status"] != "busy":
                compact["input_sha256"] = input_hash(compact.pop("input"))
            log.write(json.dumps(compact, separators=(",",":"), default=loop.as_json, allow_nan=False)+"\n")
    names = ("summary.json", "physical_channels.json", "replans.jsonl.gz")
    save_json(folder/"sha256.json", {k:digest(folder/k) for k in names})


def triplet(budget, round_id, solve_gated):
    controllers = {m: Controller(m, budget, solve_gated) for m in paired.METHODS}
    for tick in range(loop.TICKS):
        for c in controllers.values():
            c.accept_ready(tick)
        if tick % loop.STRIDE == 0:
            for method in order(round_id, tick//loop.STRIDE):
                controllers[method].launch(tick)
        for c in controllers.values():
            c.step(tick)
    return controllers


def measure(folder, cpu):
    from experiments.piper_screening.gated import solve
    env = resources(cpu)
    schedule = entries()
    meta = protocol()
    src = "experiments/piper_gate/interleaved.py"
    meta["source_sha256"].update({p:digest(ROOT/p) for p in (*paired.SOURCES, src)})
    meta.update(protocol_version=4, selection="independent plants for full, original PACES and gated PACES",
        delivery="Measure observation through validated queue copy separately per controller and release. "
                 "Charge only that controller's own time to its simulated nonpreemptive worker. 2 ms delivery ticks.",
        ordering="At slot j (zero-based) in round r (one-based) execute ORDERS[(j+r-1) % 6]. "
                 "Within each round, execute the entire budget triplet before switching budget. "
                 "Alternate 50/100 and 100/50 ms across rounds. One warm-up per method before recording.",
        orders=paired.ORDERS, phase_definition="Release tick < 3000 is motion; all later releases belong to hold.",
        archive="Full returned queues, raw service times and diagnostics; SHA-256 of each frozen input and each "
                "original measured physical channel. Recover complete measured arrays by deterministic replay on the benchmark host.",
        environment=env, schedule=schedule)
    save_json(folder/"protocol.json", meta)
    warmup = loop.freeze_input(loop.Plant(), 0, loop.STRIDE)
    for method in paired.METHODS:
        plan, _ = paired.solve_method(method, warmup, solve)
        check_queue(plan, warmup)
    for j in range(0,len(schedule),3):
        group = schedule[j:j+3]
        controllers = triplet(group[0]["budget_ms"], group[0]["round"], solve)
        for entry in group:
            controller = controllers[entry["method"]]
            store(folder/entry["directory"], controller)
            ph = paired.phases(controller.records)
            print(f"{entry['directory']} P95 motion {ph['moving']['latency_ms']['p95']:.3f} "
                  f"hold {ph['hold']['latency_ms']['p95']:.3f} ms", flush=True)
        del controllers, controller
    save_json(folder/"environment_end.json", resources(cpu))
    save_json(folder/"summary.json", paired.group_summary(folder, schedule))
    names = ["protocol.json", "environment_end.json", "summary.json", *(e["directory"]+"/sha256.json" for e in schedule)]
    save_json(folder/"sha256.json", {k:digest(folder/k) for k in names})


def expand(source, dest):
    """Replay actual timed decisions and reject any input or physical-channel divergence."""
    loop.check_hashes(source)
    records = loop.load_log(source)
    plant = loop.Plant()
    events = {}
    for index, r in enumerate(records):
        if r["status"] == "installed":
            if r["ready_tick"] in events:
                raise ValueError("Duplicate install event")
            events[r["ready_tick"]] = index
    samples = [plant.sample()]
    bias = np.empty((loop.TICKS, planner.JOINTS))
    sources = np.full(loop.TICKS, -1, dtype=np.int32)
    rows = np.full(loop.TICKS, -1, dtype=np.int16)
    active = None
    for tick in range(loop.TICKS):
        if tick % loop.STRIDE == 0:
            r = records[tick//loop.STRIDE]
            if r["tick"] != tick:
                raise ValueError("Archive release order mismatch")
            if r["status"] != "busy":
                inputs = loop.freeze_input(plant, tick, loop.STRIDE)
                if r.pop("input_sha256") != input_hash(inputs):
                    raise ValueError(f"Frozen input fingerprint differs at {source.name}, tick {tick}. "
                                     "Use the benchmark CPU and numerical libraries for exact reconstruction.")
                r["input"] = inputs
        if tick in events:
            active = events[tick]
        bias[tick] = plant.data.qfrc_bias[plant.dof_ids]
        command = bias[tick]
        if active is not None:
            r = records[active]
            row = (tick-r["tick"]) // loop.STRIDE
            if row < r["horizon"]:
                sources[tick], rows[tick] = active, row
                command = r["commands"][row]
        samples.append(plant.step(command))
    physics = arrays(samples, bias, sources, rows)
    if physical_hashes(physics) != json.loads((source/"physical_channels.json").read_text()):
        raise ValueError(f"Measured physical channel fingerprints differ in {source.name}")
    stats = json.loads((source/"summary.json").read_text())
    loop.store_episode(dest, records, physics, stats)


def verify(folder, require_bitwise, expand_to=None):
    loop.check_hashes(folder)
    schedule = json.loads((folder/"protocol.json").read_text())["schedule"]
    if schedule != entries():
        raise ValueError("Unexpected release-interleaved campaign schedule")
    if expand_to is not None:
        expand_to.mkdir(parents=True, exist_ok=False)
    audits = []
    for entry in schedule:
        with TemporaryDirectory() as tmp:
            parent = Path(tmp) if expand_to is None else expand_to
            path = parent/entry["directory"]
            expand(folder/entry["directory"], path)
            loop.verify_episode(path, entry)
            if entry["method"] == "gated":
                audits.append(paired.audit_gated(parent, entry, require_bitwise))
    summary = paired.group_summary(folder, schedule)
    loop.compare_summary(json.loads((folder/"summary.json").read_text()), summary, "interleaved")
    sums = ("solved", "bitwise", "torques", "full_candidates", "gated_candidates", "hold_requests",
            "hold_matching_solved_and_stop", "hold_original_paces_candidates", "hold_gated_candidates")
    return dict(manifest_sha256=digest(folder/"sha256.json"), episodes=len(schedule), physics_steps=len(schedule)*loop.TICKS,
                gated_decision_audit={k:sum(x[k] for x in audits) for k in sums} |
                dict(max_objective_error=max(a["max_objective_error"] for a in audits),
                     max_torque_error_nm=max(a["max_torque_error_nm"] for a in audits)), gated_episodes=audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--cpu", type=int)
    replay = commands.add_parser("verify")
    replay.add_argument("--data", required=True, type=Path)
    replay.add_argument("--out", type=Path)
    replay.add_argument("--require-bitwise", action="store_true")
    replay.add_argument("--expand-to", type=Path, help="keep reconstructed complete inputs and physical arrays")
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.data, args.require_bitwise, args.expand_to)
        if args.out:
            save_json(args.out, report)
        print(json.dumps(report, indent=2))
        return
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/"campaign"
        stage.mkdir()
        measure(stage, args.cpu)
        stage.rename(args.out)


if __name__ == "__main__":
    main()

"""Counterbalanced Scout refinement trials with measured delivery and independent replay."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.scout_turn import closed_loop as prior
from experiments.scout_turn.guidance import Guidance

bench = prior.bench
np = prior.np
HERE = Path(__file__).resolve().parent
STARTS = HERE / "starts.json"
REFERENCE = prior.HERE / "heldout/protocol.json"
# Values enable the refined guidance and fast search, respectively.
ARMS = {"capture": (False, False), "guidance": (True, False),
        "search": (False, True), "both": (True, True)}
BUDGETS = (50, 100, 20)
BUDGET_ORDERS = ((50, 100, 20), (100, 20, 50), (20, 50, 100),
                 (20, 100, 50), (100, 50, 20), (50, 20, 100))


def orders(cohort):
    counts = Counter()
    for start in json.loads(STARTS.read_text())[cohort]:
        seed, family = start["seed"], start["family"]
        if (family, start["pose"]) != bench.old.scenario(seed):
            raise ValueError(f"Frozen starting pose changed for {seed}")
        rank = counts[family]
        counts[family] += 1
        side = int(family == "right")
        for b in BUDGET_ORDERS[(rank + 3 * side) % 6]:
            for arm in prior.ORDERS[(rank + side + BUDGETS.index(b)) % 4]:
                yield seed, b, tuple(ARMS)[arm]


def sources():
    previous = prior.sources()
    if json.loads(REFERENCE.read_text())["sources"] != previous:
        raise ValueError("Baseline sources differ from the published turning study")
    paths = (HERE / name for name in ("run.py", "guidance.py", "search.py", "duals.py", "dual_bank.npz", "protocol.md", "starts.json"))
    return previous | {str(p.relative_to(prior.ROOT)): bench.file_hash(p) for p in paths}


def make_guidance(mode):
    if ARMS[mode][0]:
        from .guidance import RefinedGuidance
        return RefinedGuidance()
    return Guidance(curved=False, capture=True)


def make_search(mode, template):
    if ARMS[mode][1]:
        from .search import FastPrepared
        return FastPrepared(template, bench.scout)
    return prior.ScreenPrepared(template, bench.scout)


def prepare(template):
    solvers, setup = {}, {}
    for mode in ARMS:
        start = perf_counter_ns()
        solver = make_search(mode, template)
        elapsed = (perf_counter_ns() - start) / 1e6
        record = prior.Recorder(solver, make_guidance(mode))
        warm_ms = []
        for obs in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            result = bench.measured_request(record, template, np.array(obs), "screen", state_fn=record.state)
            if "error" in result:
                raise RuntimeError(f"Warmup failed for {mode}: {result['error']}")
            warm_ms.append(result["wall_ns"] / 1e6)
        solvers[mode] = solver
        setup[mode] = {"setup_ms": elapsed, "warmup_ms": warm_ms}
    return solvers, setup


def audit_guidance(row):
    guidance = make_guidance(row["mode"])
    count = 0
    for plan in row["plans"]:
        if plan["status"] == "busy":
            if "requested_x0" in plan or "wall_ns" in plan:
                raise ValueError("A busy release was treated as a request")
            continue
        if type(plan.get("wall_ns")) is not int or plan["wall_ns"] <= 0:
            raise ValueError("A request lacks a positive elapsed time")
        try:
            state = guidance(np.asarray(plan["observation"]))
        except prior.REQUEST_ERRORS as exc:
            if (plan["status"] != "error" or plan.get("guidance_error") != repr(exc)
                    or plan.get("error") != repr(exc) or "requested_x0" in plan or "queue" in plan):
                raise ValueError("A rejected guidance input did not replay") from exc
            continue
        if ("guidance_error" in plan or guidance.phase != plan["phase"]
                or not np.allclose(state, plan["requested_x0"], rtol=0., atol=1e-12)):
            raise ValueError("Measured phase or actual QP input differs on replay")
        count += 1
    return count


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def summarize(rows, out, cohort, tick):
    expected = list(orders(cohort))
    if ([(r["seed"], r["budget_ms"], r["mode"]) for r in rows] != expected
            or any(r["cohort"] != cohort for r in rows)):
        raise ValueError("Incomplete, reordered, or mixed-cohort comparison")
    prior.recovery.write_csv(out / "per_episode.csv", [prior.screen.per_episode(r, tick) for r in rows])


def measure(model, out, cohort):
    import clarabel, mujoco, scipy
    out.mkdir(parents=True, exist_ok=True)
    raw = out / bench.RAW
    if raw.exists():
        raise FileExistsError(f"Choose a new timing directory; {raw} already exists")
    frozen = sources()
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    template = prior.make_template()
    if prior.model_key(template) != json.loads(REFERENCE.read_text())["frozen_qp_model_key"]:
        raise ValueError("Scout QP changed from the earlier study")
    solvers, setup = prepare(template)
    rows = []
    order = list(orders(cohort))
    load_start = os.getloadavg() if hasattr(os, "getloadavg") else None
    with gzip.open(raw, "xt", compresslevel=6) as archive:
        for seed, budget, mode in order:
            record = prior.Recorder(solvers[mode], make_guidance(mode))
            row = bench.episode(robot, record, template, seed, budget, "screen", state_fn=record.state)
            row.update(mode=mode, cohort=cohort)
            record.attach(row["plans"])
            for p, meta in zip(row["plans"], prior.screen.queue_metadata(row["plans"], tick), strict=True):
                p.update(meta)
            archive.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            archive.flush()
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/{len(order)} episodes", flush=True)
    load_end = os.getloadavg() if hasattr(os, "getloadavg") else None
    if sources() != frozen:
        raise RuntimeError("Measurement sources changed during the batch")
    save_json(out / "protocol.json", dict(cohort=cohort, starts=json.loads(STARTS.read_text())[cohort],
              factors=ARMS, budgets_ms=BUDGETS, setup_by_mode=setup, sources=frozen,
              frozen_qp_model_key=prior.model_key(template), model_manifest=robot.manifest,
              prior_protocol_sha256=bench.file_hash(REFERENCE), physics_tick_ns=tick,
              archive_sha256=bench.file_hash(raw), python=platform.python_version(),
              platform=platform.platform(), logical_cpu_count=os.cpu_count(),
              load_average_1_5_15min_start=load_start, load_average_1_5_15min_end=load_end,
              numpy=np.__version__, scipy=scipy.__version__,
              clarabel=clarabel.__version__, mujoco=mujoco.__version__))
    summarize(rows, out, cohort, tick)


def load_archive(data):
    manifest = json.loads((data / "protocol.json").read_text())
    raw = data / bench.RAW
    cohort = manifest["cohort"]
    starts = json.loads(STARTS.read_text())
    if (cohort not in starts or starts[cohort] != manifest["starts"]
            or manifest["factors"] != {k: list(v) for k, v in ARMS.items()}
            or manifest["budgets_ms"] != list(BUDGETS)
            or manifest["sources"] != sources() or manifest["archive_sha256"] != bench.file_hash(raw)
            or manifest["frozen_qp_model_key"] != prior.model_key(prior.make_template())
            or manifest["prior_protocol_sha256"] != bench.file_hash(REFERENCE)):
        raise ValueError("Archive, protocol or numerical implementation differs from measurement")
    with gzip.open(raw, "rt") as fp:
        return manifest, list(map(json.loads, fp))


def verify(model, data, out):
    manifest, rows = load_archive(data)
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    if robot.manifest != manifest["model_manifest"] or tick != manifest["physics_tick_ns"]:
        raise ValueError("Replay uses a different physical model or clock")
    out.mkdir(exist_ok=True, parents=True)
    summarize(rows, out, manifest["cohort"], tick)
    states = sum(audit_guidance(row) for row in rows)
    error = max(bench.verify_episode(robot, row) for row in rows)
    result = dict(episodes=len(rows), releases=sum(len(r["plans"]) for r in rows),
                  verified_guidance_inputs=states, maximum_physics_replay_error=error,
                  archive_sha256=manifest["archive_sha256"], frozen_qp_model_key=manifest["frozen_qp_model_key"])
    save_json(out / "verification.json", result)
    print(json.dumps(result))


def compare(data, out):
    manifest, rows = load_archive(data)
    out.mkdir(exist_ok=True, parents=True)
    summarize(rows, out, manifest["cohort"], manifest["physics_tick_ns"])
    template = prior.make_template()
    solvers = [make_search(m, template) for m in ("capture", "search")]
    records = []
    for r in rows:
        cycle = (r["seed"] + tuple(ARMS).index(r["mode"]) + BUDGETS.index(r["budget_ms"])) % bench.old.RELEASES
        p = r["plans"][cycle]
        result = {k: r[k] for k in ("seed", "family", "budget_ms", "mode")}
        result.update(cycle=cycle, release_status=p["status"], comparison="", T=None, J=None,
                      objective_delta=None, queue_delta=None, bitwise_objective_queue=None)
        records.append(result)
        if "queue" not in p:
            result["comparison"] = "no_archived_queue"
            continue
        case = replace(template, x0=np.asarray(p["requested_x0"]))
        try:
            outputs = [solver.plan(case, "screen", gate=bench.gate.enable) for solver in solvers]
        except prior.REQUEST_ERRORS:
            result["comparison"] = "solver_error"
            continue
        result.update(T=p["T"], J=p["J"])
        if any(v["T"] != p["T"] for v in outputs):
            result["comparison"] = "horizon_mismatch"
            continue
        objective = max(abs(float(v["J"]) - p["J"]) for v in outputs)
        queue = max(float(np.max(np.abs(v["queue"] - np.asarray(p["queue"])))) for v in outputs)
        result.update(objective_delta=objective, queue_delta=queue,
                      bitwise_objective_queue=(objective == 0. and queue == 0.))
        result["comparison"] = ("matched" if objective <= 1e-8 * max(1., abs(p["J"])) and queue <= 1e-8
                                else "numerical_mismatch")
    prior.recovery.write_csv(out / "same_state.csv", records)
    counts = Counter(r["comparison"] for r in records)
    summary = dict(archive_sha256=manifest["archive_sha256"], samples=len(records),
                   checked=len(records) - counts["no_archived_queue"],
                   statuses=dict(counts), exact_objective_and_queue=sum(r["bitwise_objective_queue"] is True for r in records),
                   max_abs_objective_delta=max((r["objective_delta"] for r in records if r["objective_delta"] is not None), default=None),
                   max_abs_queue_delta=max((r["queue_delta"] for r in records if r["queue_delta"] is not None), default=None))
    save_json(out / "same_state.json", summary)
    print(json.dumps(summary))
    if any(k not in ("matched", "no_archived_queue") for k in counts):
        raise ValueError("A prespecified same-input solver comparison failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure", "verify", "compare"))
    cli.add_argument("--model", type=Path, help="Prepared Scout contact model (measure and verify)")
    cli.add_argument("--data", type=Path, help="Input archive (verify and compare); defaults to output directory")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cohort", choices=("heldout", "diagnostic"))
    args = cli.parse_args()
    if args.action != "compare" and not args.model:
        cli.error("--model is required for measure and verify")
    if args.action == "measure":
        if args.data:
            cli.error("measure always creates a fresh archive")
        measure(args.model, args.out, args.cohort or "heldout")
    elif args.cohort:
        cli.error("the cohort is read from the input archive")
    elif args.action == "verify":
        verify(args.model, args.data or args.out, args.out)
    else:
        compare(args.data or args.out, args.out)

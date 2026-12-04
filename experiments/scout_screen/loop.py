"""Measure, summarize and replay the prespecified Scout screening study."""

import argparse
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter_ns

# Load the shared scheduler before the numerical libraries to restrict BLAS threads.
from experiments.adaptive_reach import closed_loop as bench
from experiments.adaptive_reach.diagnostics import TERMINAL_LIMITS
from experiments.multistep_reach import scout
from experiments.scout_recovery import loop as recovery
from experiments.scout_recovery.planner import RecoveryPrepared
import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = {"diagnostic": tuple(range(9900, 9908)), "fresh": tuple(range(10100, 10116))}
METHODS = ("recovery_adaptive", "recovery_full", "screen")
BRANCH = {"recovery_adaptive": "adaptive", "recovery_full": "full", "screen": "screen"}


def orders():
    for index, diagnostic in enumerate(COHORTS["diagnostic"]):
        starts = [("diagnostic", diagnostic)] + [
            ("fresh", seed) for seed in COHORTS["fresh"][2*index:2*index+2]]
        for local, (cohort, seed) in enumerate(starts):
            position = 3*index + local
            budgets = bench.BUDGETS if position % 2 == 0 else bench.BUDGETS[::-1]
            for budget in budgets:
                offset = (index + local + bench.BUDGETS.index(budget)) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    yield cohort, seed, budget, method


def hashes():
    files = (HERE/"planner.py", HERE/"dual.py", HERE/"protocol.md", HERE/"loop.py")
    return recovery.source_hashes() | {
        str(path.relative_to(HERE.parents[1])): bench.file_hash(path) for path in files}


def queue_metadata(plans, tick_ns):
    """Reconstruct installed queue provenance from physical clock ticks."""
    previous = None
    for plan in plans:
        now = plan["cycle"] * bench.old.PERIOD_NS
        age = now - previous["cycle"] * bench.old.PERIOD_NS if previous is not None else None
        installed = plan.get("installed_tick")
        yield {
            "release_tick": now // tick_ns,
            "previous_source_cycle": previous["cycle"] if previous is not None else None,
            "previous_age_ms": age / 1e6 if age is not None else None,
            "previous_queue_active": age is not None and age < previous["T"] * bench.old.PLAN_STEP_NS,
            "installed_age_ms": (installed * tick_ns - now) / 1e6 if installed is not None else None,
        }
        if installed is not None:
            previous = plan


def per_episode(row, tick_ns):
    plans = row["plans"]
    for plan, values in zip(plans, queue_metadata(plans, tick_ns), strict=True):
        if any(plan.get(key) != value for key, value in values.items()):
            raise ValueError("Installed queue age or source does not match the raw delivery event")
    stats = recovery.per_episode(row)
    installed = [p for p in plans if p["status"] == "on_time"]
    first = installed[0] if installed else None
    computed = [p for p in plans if "queue" in p]
    if any(not (1 <= p["qps"] <= 58) for p in computed):
        raise ValueError("Unexpected actual constrained QP count")
    if row["mode"] == "recovery_full" and any(p["qps"] != 58 for p in computed):
        raise ValueError("Incomplete full scan")
    return stats | {
        "first_release_on_time": bool(first is not None and first["cycle"] == 0),
        "no_delivery": not bool(first), "first_delivery_ms": first["installed_tick"] * tick_ns / 1e6 if first else None,
        "first_release_qps": plans[0].get("qps"), "first_release_ms": plans[0]["wall_ns"]/1e6,
        "total_qps_completed_queues": sum(p["qps"] for p in computed),
    }


def grouped(rows, episodes, cohort, budget, mode, family=None):
    chosen = [i for i, r in enumerate(rows)
              if r["cohort"] == cohort and r["budget_ms"] == budget and r["mode"] == mode
              and (family is None or r["family"] == family)]
    eps = [episodes[i] for i in chosen]
    plans = [p for i in chosen for p in rows[i]["plans"]]
    times = [p["wall_ns"] / 1e6 for p in plans if "wall_ns" in p]
    deliveries = [e["first_delivery_ms"] for e in eps if e["first_delivery_ms"] is not None]
    totals = ("releases", "queues", *recovery.STATUSES, "terminal_ok", "success", "no_delivery",
              "first_release_on_time", "total_qps_completed_queues", "overspeed_releases")
    result = {"cohort": cohort, "budget_ms": budget, "mode": mode, "episodes": len(eps)}
    if family is not None:
        result["family"] = family
    return result | {k: sum(e[k] for e in eps) for k in totals} | {
        "first_delivery_median_ms_given_delivery": float(np.median(deliveries)) if deliveries else None,
        "first_release_p50_ms": float(np.median([e["first_release_ms"] for e in eps])),
        "latency_p50_ms": float(np.median(times)), "latency_p95_ms": float(np.percentile(times, 95)),
    } | {k+"_median": float(np.median([e[k] for e in eps])) for k in TERMINAL_LIMITS} | {
        k: max(e[k] for e in eps) for k in ("speed_violation_mps","target_violation_mps","acceleration_violation_mps2")}


def summarize(rows, out, tick_ns):
    if [(r["cohort"], r["seed"], r["budget_ms"], r["mode"]) for r in rows] != list(orders()):
        raise ValueError("Starts or method order differ from the frozen protocol")
    episodes = [per_episode(row, tick_ns) for row in rows]
    keys = [(c, b, m) for c in COHORTS for b in bench.BUDGETS for m in METHODS]
    summaries = [grouped(rows, episodes, *key) for key in keys]
    families = [grouped(rows, episodes, *key, family) for key in keys for family in bench.old.FAMILIES]
    for filename, data in (("per_episode.csv", episodes), ("summary.csv", summaries), ("families.csv", families)):
        recovery.write_csv(out / filename, data)


def prepare(template):
    from .planner import ScreenPrepared
    controllers, setup = {}, {}
    for name in METHODS:
        started = perf_counter_ns()
        planner = (ScreenPrepared if name == "screen" else RecoveryPrepared)(template, scout)
        prepared_ms = (perf_counter_ns() - started) / 1e6
        controller = recovery.RecordedRequests(planner)
        observations = [(-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)]
        warmup = [bench.measured_request(controller, template, np.array(obs), BRANCH[name]) for obs in observations]
        for result in warmup:
            if "error" in result:
                raise RuntimeError(f"{name} warmup: {result['error']}")
        controller.details.clear()
        controllers[name] = controller
        setup[name] = {"construction_ms": prepared_ms,
                       "warmup_wall_ms": [p["wall_ns"]/1e6 for p in warmup],
                       "warmup_lazy_setup_ms": [p["cache_build_ms"] for p in warmup]}
    return controllers, setup


def measure(model, out):
    import clarabel, mujoco, scipy
    robot = bench.make_plant(model)
    tick_ns = bench.old.physics_tick(robot)
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / bench.RAW
    if raw.exists():
        raise FileExistsError(f"Timing archive exists at {raw}")
    sources = hashes()
    controllers, setup = prepare(template)
    rows = []
    with gzip.open(raw, "xt", compresslevel=6) as archive:
        for cohort, seed, budget, method in orders():
            controller = controllers[method]
            row = bench.episode(robot, controller, template, seed, budget, BRANCH[method])
            controller.attach(row)
            row.update(cohort=cohort, mode=method)
            for p, extra in zip(row["plans"], queue_metadata(row["plans"], tick_ns), strict=True):
                p.update(extra)
            archive.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            archive.flush()
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/144 episodes", flush=True)
    if sources != hashes():
        raise RuntimeError("A measurement source changed during timing")
    manifest = dict(cohorts=COHORTS, methods=METHODS, budgets_ms=bench.BUDGETS,
                    setup_by_method=setup, model_manifest=robot.manifest, sources=sources,
                    physics_tick_ns=tick_ns, archive_sha256=bench.file_hash(raw),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    mujoco=mujoco.__version__, clarabel=clarabel.__version__, platform=platform.platform())
    (out/"protocol.json").write_text(json.dumps(manifest, indent=2)+"\n")
    summarize(rows, out, tick_ns)


def verify(model, data, out):
    robot = bench.make_plant(model)
    raw = data / bench.RAW
    manifest = json.loads((data/"protocol.json").read_text())
    tick_ns = bench.old.physics_tick(robot)
    if (bench.file_hash(raw) != manifest["archive_sha256"] or robot.manifest != manifest["model_manifest"]
            or tick_ns != manifest["physics_tick_ns"]):
        raise ValueError("Timing archive or model differs from the measurement manifest")
    with gzip.open(raw, "rt") as fp:
        rows = list(map(json.loads, fp))
    out.mkdir(exist_ok=True, parents=True)
    summarize(rows, out, tick_ns)
    error = max(bench.verify_episode(robot, row) for row in rows)
    checks = {"episodes": len(rows), "releases": sum(len(r["plans"]) for r in rows),
              "maximum_physics_replay_error": error, "archive_sha256": manifest["archive_sha256"]}
    (out/"verification.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Existing archive for replay")
    args = parser.parse_args()
    if args.action == "measure":
        if args.data is not None:
            parser.error("--data applies to verify")
        measure(args.model, args.out)
    else:
        verify(args.model, args.data or args.out, args.out)

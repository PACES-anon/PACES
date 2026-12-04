"""Measure and independently replay the pre-specified Scout docking recovery study."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import platform

# The shared measurement module sets numerical thread counts before importing NumPy.
from experiments.adaptive_reach import closed_loop as bench
from experiments.adaptive_reach.diagnostics import TERMINAL_LIMITS
from experiments.adaptive_reach.planner import Prepared as LegacyPrepared
from experiments.multistep_reach import scout
from experiments.scout_mujoco import planner as wheel_model
import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = {"diagnostic": tuple(range(9700, 9708)), "fresh": tuple(range(9900, 9908))}
METHODS = ("legacy_adaptive", "recovery_adaptive", "recovery_full")
BRANCH = {"legacy_adaptive": "adaptive", "recovery_adaptive": "adaptive", "recovery_full": "full"}
EXTRA = {"overspeed_mps": float, "repaired_candidates": int, "max_control_correction": float,
         "max_repaired_cost_change": float, "selected_repaired": bool}
MANIFEST = "protocol.json"
STATUSES = ("on_time", "late", "busy", "error")


def orders():
    for index in range(8):
        for c, (cohort, seeds) in enumerate(COHORTS.items()):
            budgets = bench.BUDGETS if index % 2 == 0 else bench.BUDGETS[::-1]
            for budget in budgets:
                offset = (index + c + bench.BUDGETS.index(budget)) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    yield cohort, seeds[index], budget, method


def source_hashes():
    sha = bench.source_hashes()
    paths = [HERE / "loop.py", HERE / "planner.py", HERE / "protocol.md"]
    return sha | {str(p.relative_to(HERE.parents[1])): bench.file_hash(p) for p in paths}


class RecordedRequests:
    """Pass each result to the shared timer and retain its optional scalar repair diagnostics."""

    def __init__(self, prepared):
        self.prepared = prepared
        self.details = []

    def plan(self, case, method, gate):
        self.details.append(None)
        result = self.prepared.plan(case, method, gate=gate)
        self.details[-1] = tuple(result.get(k) for k in EXTRA)
        return result

    def attach(self, row):
        attempted = [p for p in row["plans"] if p["status"] != "busy"]
        if len(attempted) != len(self.details):
            raise ValueError("Request diagnostics disagree with the episode schedule")
        for p, details in zip(attempted, self.details):
            if details is not None:
                p.update({k: convert(v) for (k, convert), v in zip(EXTRA.items(), details)
                          if v is not None})
        self.details.clear()


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def wheel_violation(p):
    """Reconstruct future wheel speeds and accelerations independently from motor targets."""
    queue = np.asarray(p["queue"])
    if queue.shape != (p["T"], 2) or not np.isfinite(queue).all():
        raise ValueError("Malformed motor target queue")
    wheel = np.array(p["observation"][3:5])
    speed = 0.
    accel = 0.
    for target in queue:
        next_wheel = wheel_model.RETENTION * wheel + (1. - wheel_model.RETENTION) * target
        accel = max(accel, np.max(np.abs((next_wheel-wheel) / wheel_model.DT))-1.)
        speed = max(speed, np.max(np.abs(next_wheel))-wheel_model.SPEED_CAP)
        wheel = next_wheel
    target = max(0., np.max(np.abs(queue))-wheel_model.SPEED_CAP)
    return float(speed), float(accel), float(target)


def per_episode(row):
    plans = row["plans"]
    queues = [p for p in plans if "queue" in p]
    terminal = all(row["ending"][k] <= v for k, v in TERMINAL_LIMITS.items())
    errors = sum(p["status"] == "error" for p in plans)
    if bool(terminal and not errors) != row["success"]:
        raise ValueError("Strict success does not match physical tolerances and error count")
    overspeeds = [max(0., max(abs(v) for v in p["observation"][3:5])-wheel_model.SPEED_CAP)
                  for p in plans]
    repaired = row["mode"] != "legacy_adaptive"
    violation = np.max([wheel_violation(p) for p in queues], axis=0) if queues else np.zeros(3)
    if repaired:
        for p in queues:
            if not set(EXTRA).issubset(p):
                raise ValueError("A repaired planner returned incomplete numerical diagnostics")
            if abs(p["overspeed_mps"] - overspeeds[p["cycle"]]) > 1e-14:
                raise ValueError("Repaired planner used a different measured wheel speed")
    # Reconstructing wheel states from stored decimal motor targets changes a few ulps.
    if max(violation) > 1e-12:
        raise ValueError(f"Reconstructed queue leaves its hard bounds: {list(violation)}")
    return ({k: row[k] for k in ("cohort", "seed", "budget_ms", "mode", "family", "success")}
            | {"terminal_ok": bool(terminal), "releases": len(plans), "queues": len(queues)}
            | row["ending"]
            | {s: sum(p["status"] == s for p in plans) for s in STATUSES}
            | {"overspeed_releases": sum(e > 0. for e in overspeeds),
               "max_observed_overspeed_mps": max(overspeeds),
               "repaired_requests": sum(p.get("repaired_candidates", 0) > 0 for p in queues),
               "repaired_candidates": sum(p.get("repaired_candidates", 0) for p in queues),
               "selected_repaired": sum(p.get("selected_repaired", False) for p in queues),
               "speed_violation_mps": float(violation[0]),
               "acceleration_violation_mps2": float(violation[1]),
               "target_violation_mps": float(violation[2])})


def summarize(rows, out):
    episodes = [per_episode(row) for row in rows]
    summaries = []
    for cohort in COHORTS:
        for budget in bench.BUDGETS:
            for mode in METHODS:
                key = (cohort, budget, mode)
                eps = [r for r in episodes if (r["cohort"], r["budget_ms"], r["mode"]) == key]
                plans = [p for r in rows if (r["cohort"], r["budget_ms"], r["mode"]) == key
                         for p in r["plans"] if "wall_ns" in p]
                if len(eps) != len(COHORTS[cohort]):
                    raise ValueError(f"Incomplete group {key}")
                times = [p["wall_ns"]/1e6 for p in plans]
                total_fields = ("releases", "queues", *STATUSES, "success", "terminal_ok",
                                "overspeed_releases", "repaired_requests", "repaired_candidates",
                                "selected_repaired")
                max_fields = ("max_observed_overspeed_mps", "speed_violation_mps",
                              "acceleration_violation_mps2", "target_violation_mps")
                summaries.append(dict(cohort=cohort, budget_ms=budget, mode=mode, episodes=len(eps))
                                 | {k: sum(r[k] for r in eps) for k in total_fields}
                                 | {k+"_median": float(np.median([r[k] for r in eps]))
                                    for k in TERMINAL_LIMITS}
                                 | dict(latency_p50_ms=float(np.median(times)),
                                        latency_p95_ms=float(np.percentile(times, 95)))
                                 | {k: max(r[k] for r in eps) for k in max_fields})
    write_csv(out / "per_episode.csv", episodes)
    write_csv(out / "summary.csv", summaries)


def measure(model, out):
    import clarabel
    import mujoco
    import scipy
    from .planner import RecoveryPrepared

    robot = bench.make_plant(model)
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / bench.RAW
    if raw.exists():
        raise FileExistsError(f"Timing archive already exists in {out}")
    controllers = {m: RecordedRequests((LegacyPrepared if m == "legacy_adaptive" else RecoveryPrepared)(
        template, scout)) for m in METHODS}
    for m, controller in controllers.items():
        for obs in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            p = bench.measured_request(controller, template, np.array(obs), BRANCH[m])
            if "error" in p:
                raise RuntimeError(f"{m} warmup: {p['error']}")
        controller.details.clear()
    hashes = source_hashes()
    rows = []
    with gzip.open(raw, "xt", compresslevel=6) as archive:
        for cohort, seed, budget, method in orders():
            controller = controllers[method]
            row = bench.episode(robot, controller, template, seed, budget, BRANCH[method])
            controller.attach(row)
            row.update(cohort=cohort, mode=method)
            archive.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            archive.flush()
            rows.append(row)
            if len(rows) % 12 == 0:
                print(f"{len(rows)}/96 episodes complete", flush=True)
    if hashes != source_hashes():
        raise RuntimeError("A measurement source changed during the experiment")
    manifest = dict(cohorts=COHORTS, budgets_ms=bench.BUDGETS, methods=METHODS,
                    physics_step_s=robot.dt, releases_per_episode=bench.old.RELEASES,
                    sources=hashes, archive_sha256=bench.file_hash(raw), model_manifest=robot.manifest,
                    python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__,
                    clarabel=clarabel.__version__, scipy=scipy.__version__, platform=platform.platform())
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2)+"\n")
    summarize(rows, out)


def verify(model, data, out):
    robot = bench.make_plant(model)
    meta = json.loads((data / MANIFEST).read_text())
    raw = data / bench.RAW
    if bench.file_hash(raw) != meta["archive_sha256"] or robot.manifest != meta["model_manifest"]:
        raise ValueError("Model or episode archive differs from measurement manifest")
    with gzip.open(raw, "rt") as fp:
        rows = list(map(json.loads, fp))
    if [(r["cohort"], r["seed"], r["budget_ms"], r["mode"]) for r in rows] != list(orders()):
        raise ValueError("Starts, episode order or tested methods differ from the protocol")
    error = max(bench.verify_episode(robot, row) for row in rows)
    out.mkdir(parents=True, exist_ok=True)
    summarize(rows, out)
    checks = dict(episodes=len(rows), releases=sum(len(r["plans"]) for r in rows),
                  maximum_physics_replay_error=error, archive_sha256=bench.file_hash(raw))
    (out / "verification.json").write_text(json.dumps(checks, indent=2)+"\n")
    print(json.dumps(checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="Archived input for verify (default: --out)")
    args = parser.parse_args()
    if args.action == "measure":
        if args.data is not None:
            parser.error("--data is for verification only")
        measure(args.model, args.out)
    else:
        verify(args.model, args.data or args.out, args.out)

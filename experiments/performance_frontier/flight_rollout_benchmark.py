"""Paired flight solve timing with the same compiled QR and two transition evaluators.

Time complete nonlinear planning on the eight frozen motor-limited flight starts.
Replay each selected motor sequence with the independent simulator and use the
original HOP plant to check the physical state reached by the first command.
The additional seeded starts are checked separately after timing.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# The timing module fixes the BLAS thread count before importing NumPy.
from experiments.performance_frontier import benchmark as common
import numpy as np

HOLDOUT_SEED = 7319


def holdout_cases(template):
    """Eight new states, with the same goal and weights and nonzero body rates."""
    rng = np.random.default_rng(HOLDOUT_SEED)
    for i in range(8):
        # (horizontal offset range, height offset range, speed, tilt, yaw, body rate).
        low, high, zlow, zhigh, speed, tilt, yaw, rate = (
            (.2, .6, .25, .65, .1, .04, .08, .025) if i < 4 else
            (1.1, 2.2, 1.1, 2.2, .3, .12, .12, .10)
        )
        x = template.args[1].copy()
        x[:2] += rng.choice([-1., 1.], 2)*rng.uniform(low, high, 2)
        x[2] += rng.uniform(zlow, zhigh)
        x[3:6] = rng.uniform(-speed, speed, 3)
        x[6:8] = rng.uniform(-tilt, tilt, 2)
        x[8] = rng.uniform(-yaw, yaw)
        x[9:12] = rng.uniform(-rate, rate, 3)
        yield replace(template, key=f"holdout_{i:02d}", args=(x, *template.args[1:]))


def compare_pair(f, first, rep, runs):
    row = common.compare(f.group, f.key, rep, first, runs["baseline"], runs["candidate"])
    physical_next, first_commands = {}, {}
    for arm, run in runs.items():
        u0 = np.asarray(run["U"][0])
        first_commands[arm] = u0
        physical_next[arm] = f.model(f.args[0], u0)  # Always the original HOP transition.
        row[f"{arm}_first_prediction_error"] = float(np.max(np.abs(physical_next[arm]-run["X"][1])))
    row["first_command_delta"] = float(np.max(np.abs(first_commands["baseline"]-first_commands["candidate"])))
    row["first_physical_state_delta"] = float(np.max(np.abs(physical_next["baseline"]-physical_next["candidate"])))
    row["same_jacobian_work"] = runs["baseline"]["jacobians"] == runs["candidate"]["jacobians"]
    row["same_qr_dispatch"] = all(runs["baseline"][key] == runs["candidate"][key]
                                  for key in ("forward_native", "forward_scipy", "backward_native", "backward_scipy"))
    row["verified"] &= (row["same_jacobian_work"] and row["same_qr_dispatch"] and
                        max(row["first_command_delta"], row["first_physical_state_delta"],
                            row["baseline_first_prediction_error"], row["candidate_first_prediction_error"]) <= common.ATOL)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", default=6, type=int, help="even pairs per original input")
    parser.add_argument("--reverse", action="store_true", help="reverse both input order and method order")
    parser.add_argument("--limit", type=int, help="first n original and additional inputs for a smoke check")
    args = parser.parse_args()
    if sys.flags.optimize or args.repeats < 2 or args.repeats % 2 or (args.limit is not None and args.limit < 1):
        parser.error("Use enabled assertions, an even number of pairs >= 2 and a positive input count")
    hop = args.hop.resolve()
    revision = subprocess.check_output(["git", "-C", hop, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", hop, "status", "--porcelain", "--untracked-files=no"], text=True)
    if revision != common.COMMIT or dirty:
        parser.error("Use a clean HOP checkout at " + common.COMMIT)
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Select a new or empty destination")
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(hop), str(ROOT/"reproduction"), str(ROOT/"experiments/bounded_quad"),
                    str(ROOT/"experiments/closed_loop")]
    import bounded_quad
    import ddp
    import docking_mpc
    import native_backward
    import prefix_compiled
    from flight_plant import make_bounded_flight_plant
    from summarize import physical

    archived, _ = common.get_fixtures(ddp, bounded_quad, docking_mpc)
    checks = list(holdout_cases(archived[0]))[:args.limit]
    indexed = list(enumerate(archived[:args.limit]))
    if args.reverse:
        indexed.reverse()

    with tempfile.TemporaryDirectory(prefix="paces-flight-rollout-") as directory:
        if not prefix_compiled.prepare_native(directory):
            raise RuntimeError("Could not prepare both compiled QR and backward recursion")
        before_build = time.perf_counter()
        transition = make_bounded_flight_plant(hop, directory, dt=bounded_quad.DT,
                                               mixer=bounded_quad.MIX, motor_mid=bounded_quad.MID)
        setup_ms = 1000*(time.perf_counter()-before_build)
        if getattr(transition, "backend", None) != "compiled":
            raise RuntimeError("Flight transition compilation did not produce the native backend")
        sources = [Path(__file__), Path(common.__file__), ROOT/"experiments/solver_performance/benchmark.py",
                   ROOT/"experiments/bounded_quad/data/runs.jsonl", ROOT/"experiments/bounded_quad/bounded_quad.py",
                   ROOT/"experiments/bounded_quad/summarize.py", *sorted((ROOT/"reproduction").glob("*.py")),
                   *sorted((ROOT/"reproduction").glob("*.c"))]
        meta = dict(arms={"baseline":"compiled QR with pinned HOP Python motor/plant transition",
                          "candidate":"the same compiled QR with compiled motor/plant transition"},
                    hop_commit=revision, compiler=subprocess.check_output(
                        [*shlex.split(os.environ.get("CC") or "cc"), "--version"], text=True).splitlines()[0],
                    platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                    scipy=common.scipy.__version__, threads={k:os.environ[k] for k in common.THREADS},
                    repeats=args.repeats, reverse=args.reverse, limit=args.limit, holdout_seed=HOLDOUT_SEED,
                    holdout_states={f.key:f.args[0].tolist() for f in checks}, pair_abs_tol=common.ATOL,
                    flight_plant_build_and_load_ms=setup_ms, started_utc=datetime.now(timezone.utc).isoformat(),
                    source_sha256={str(p.resolve().relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sources},
                    libraries={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in Path(directory).iterdir() if p.is_file()})
        common.write_json(out/"metadata.json", meta)

        def run(f, arm):
            fixture = replace(f, model=transition) if arm == "candidate" else f
            return common.trial(fixture, prefix_compiled.solve_prefix_compiled, ddp, bounded_quad, physical,
                                native_backward.backend_counts, prefix_compiled.backend_counts)

        for arm in common.ARMS:
            run(archived[0], arm)
        rows = []
        for rep in range(args.repeats):
            for i, fixture in indexed:
                order = common.ARMS[::-1] if (i+rep+int(args.reverse))%2 else common.ARMS
                runs = {arm:run(fixture, arm) for arm in order}
                rows.append(compare_pair(fixture, order[0], rep, runs))
        common.write_csv(out/"pairs.csv", rows)
        data = common.summarize(rows, out)
        holdouts = []
        for f in checks:
            runs = {arm:run(f, arm) for arm in common.ARMS}
            row = compare_pair(f, "baseline", 0, runs)
            holdouts.append({k:v for k,v in row.items() if not any(s in k for s in ("_ms", "speedup"))})
        common.write_csv(out/"holdout_checks.csv", holdouts)
        data["holdout"] = {"seed":HOLDOUT_SEED, "inputs":len(checks),
                           "verified_pairs":sum(r["verified"] for r in holdouts)}
        for group, pairs in (("flight", rows), ("holdout", holdouts)):
            for key in ("first_command_delta", "first_physical_state_delta", "baseline_first_prediction_error",
                        "candidate_first_prediction_error", "max_abs_X", "max_abs_U", "max_replay_error"):
                data[group]["max_"+key.removeprefix("max_")] = max(
                    (r[key] for r in pairs if r[key] is not None), default=None)
        common.write_json(out/"summary.json", data)
        print(json.dumps(data, indent=2))
        if not (all(r["verified"] for r in rows + holdouts)
                and all(data["flight"][a+"_"+k] > 0 for a in common.ARMS for k in ("forward_native","backward_native"))):
            raise SystemExit("Trajectory, decision, physical replay, work or dispatch comparison failed")


if __name__ == "__main__":
    main()

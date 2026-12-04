"""Time both PACES implementations on the motor-bounded flight and docking fixtures.

From the repository root:
    python experiments/performance_frontier/benchmark.py --hop upstream_hop --out rerun/frontier

Each input has an even number of AB/BA pairs. Wall and CPU clocks surround only
the solver invocation. The selected control sequence is independently replayed.
"""
import argparse
import csv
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
from unittest.mock import patch

THREADS = ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
for variable in THREADS:
    os.environ[variable] = "1"

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.solver_performance.benchmark import COMMIT, get_fixtures, replay, write_csv

ARMS = ("baseline", "candidate")
ATOL = 1e-8


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def trial(fixture, solve, ddp, bounded, physical, backward_counts, forward_counts):
    before_backward, before_forward = backward_counts(), forward_counts()
    # Both methods receive the same plain model, current state and Jacobian callback.
    with patch.object(ddp, "linearize_trajectory", fixture.jac):
        cpu_start = time.process_time_ns()
        wall_start = time.perf_counter_ns()
        plan = solve(fixture.model, *fixture.args, max_iter=fixture.passes-1,
                     wrap_idx=fixture.wrap, stopping="prefix")
        wall_ns = time.perf_counter_ns() - wall_start
        cpu_ns = time.process_time_ns() - cpu_start
    result = replay(fixture, plan, bounded, physical)
    result.update(wall_ms=wall_ns/1e6, cpu_ms=cpu_ns/1e6,
                  jacobians=int(plan["jacobian_evaluations"]))
    for name, after, before in (("backward", backward_counts(), before_backward),
                                 ("forward", forward_counts(), before_forward)):
        for backend, count in after.items():
            result[f"{name}_{backend}"] = count - before[backend]
    return result


def compare(group, case, rep, first, baseline, candidate):
    row = dict(group=group, case=case, rep=rep, first=first)
    for arm, run in zip(ARMS, (baseline, candidate)):
        for key, value in run.items():
            if key in ("X", "U"):
                continue
            row[f"{arm}_{key}"] = json.dumps(value) if isinstance(value, list) else value
    row["wall_speedup"] = baseline["wall_ms"] / candidate["wall_ms"]
    row["cpu_speedup"] = baseline["cpu_ms"] / candidate["cpu_ms"]
    # An unaccepted attempt always terminates the outer loop in both APIs.
    decisions = ("T", "attempted", "scanned", "accepted")
    row["same_decisions"] = all(baseline[k] == candidate[k] for k in decisions)
    row["same_decisions"] &= all(
        r["accepted"] == r["attempted"][:len(r["accepted"])]
        and len(r["attempted"])-len(r["accepted"]) in (0, 1) for r in (baseline, candidate)
    )
    for key in ("X", "U"):
        a, b = np.asarray(baseline[key]), np.asarray(candidate[key])
        row[f"max_abs_{key}"] = float(np.max(np.abs(a-b))) if a.shape == b.shape else None
    row["max_replay_error"] = max(r["replay_state_error"] for r in (baseline, candidate))
    row["abs_cost_difference"] = abs(baseline["cost"]-candidate["cost"])
    differences = [row["max_abs_X"], row["max_abs_U"], row["max_replay_error"]]
    row["verified"] = bool(row["same_decisions"] and
                           all(v is not None and np.isfinite(v) and v <= ATOL for v in differences) and
                           row["abs_cost_difference"] <= ATOL*max(1., abs(baseline["cost"])) and
                           baseline["within_actuator_bounds"] and candidate["within_actuator_bounds"])
    return row


def summarize(rows, out):
    results, inputs = {}, []
    for group in dict.fromkeys(r["group"] for r in rows):
        group_rows = [r for r in rows if r["group"] == group]
        cases = []
        for key in dict.fromkeys(r["case"] for r in group_rows):
            paired = [r for r in group_rows if r["case"] == key]
            case = dict(group=group, case=key, pairs=len(paired))
            for arm in ARMS:
                case[arm+"_wall_median_ms"] = float(np.median([r[arm+"_wall_ms"] for r in paired]))
            case["wall_speedup"] = case["baseline_wall_median_ms"]/case["candidate_wall_median_ms"]
            cases.append(case)
        inputs.extend(cases)
        ratios = [c["wall_speedup"] for c in cases]
        n = len(group_rows)
        stats = dict(inputs=len(cases), pairs=n, verified_pairs=sum(r["verified"] for r in group_rows),
                     faster_inputs=sum(x>1. for x in ratios),
                     faster_pairs=sum(r["wall_speedup"]>1. for r in group_rows),
                     faster_pair_fraction=sum(r["wall_speedup"]>1. for r in group_rows)/n,
                     median_input_speedup=float(np.median(ratios)),
                     min_input_speedup=min(ratios), max_input_speedup=max(ratios))
        for arm in ARMS:
            times = [r[arm+"_wall_ms"] for r in group_rows]
            case_times = [c[arm+"_wall_median_ms"] for c in cases]
            for label, values in (("request", times), ("input_median", case_times)):
                for q in (50, 95):
                    stats[f"{arm}_{label}_p{q}_ms"] = float(np.percentile(values, q))
            for backend in ("forward_native", "forward_scipy", "backward_native", "backward_scipy"):
                stats[arm+"_"+backend] = sum(r[arm+"_"+backend] for r in group_rows)
        for k in ("max_abs_X", "max_abs_U", "abs_cost_difference", "max_replay_error"):
            stats[k] = max((r[k] for r in group_rows if r[k] is not None), default=None)
        results[group] = stats
    write_csv(out/"per_input.csv", inputs)
    write_json(out/"summary.json", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", type=Path, required=True, help="untouched pinned HOP Git checkout")
    p.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    p.add_argument("--repeats", type=int, default=6, help="positive even pairs per input")
    p.add_argument("--limit", type=int, help="first n inputs per platform for smoke tests")
    p.add_argument("--reverse", action="store_true", help="reverse both arm and input order for a second batch")
    args = p.parse_args()
    if sys.flags.optimize or args.repeats < 2 or args.repeats % 2 or (args.limit is not None and args.limit < 1):
        p.error("Use enabled assertions, positive input count and an even number of repetitions >= 2")
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("Select a new or empty output directory")
    hop = args.hop.resolve()
    source_commit = subprocess.check_output(["git", "-C", hop, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", hop, "status", "--porcelain", "--untracked-files=no"], text=True)
    if source_commit != COMMIT or dirty:
        p.error("Use a clean HOP checkout at " + COMMIT)
    sys.path[:0] = [str(hop), str(ROOT/"reproduction"), str(ROOT/"experiments/bounded_quad"),
                    str(ROOT/"experiments/closed_loop")]
    import bounded_quad
    import ddp
    import docking_mpc
    import native_backward
    import prefix_compiled
    import prefix_v3
    from summarize import physical

    groups = get_fixtures(ddp, bounded_quad, docking_mpc)
    solvers = {"baseline": prefix_v3.solve_prefix_v3, "candidate": prefix_compiled.solve_prefix_compiled}
    out.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), ROOT/"experiments/solver_performance/benchmark.py",
             ROOT/"experiments/bounded_quad/data/runs.jsonl",
             ROOT/"experiments/deadline_docking/data/sensitivity/instant.jsonl.gz",
             *sorted((ROOT/"reproduction").glob("*.c")), *sorted((ROOT/"reproduction").glob("*.py"))]
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), machine=platform.machine(), hop_commit=source_commit,
                methods={arm: solve.__module__+"."+solve.__name__ for arm, solve in solvers.items()},
                thread_environment={key: os.environ[key] for key in THREADS}, repeats=args.repeats,
                reverse=args.reverse, per_group_limit=args.limit, pair_abs_tol=ATOL,
                input_and_code_sha256={str(path.resolve().relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in paths},
                started_utc=datetime.now(timezone.utc).isoformat(), load_average_before=os.getloadavg())
    with tempfile.TemporaryDirectory(prefix="paces-compilation-") as temp:
        if not native_backward.prepare_native(temp) or not prefix_compiled.prepare_native(temp):
            raise RuntimeError("Could not enable both native backends before warmup")
        cc = shlex.split(os.environ.get("CC") or "cc")
        meta["compiler"] = subprocess.check_output([*cc, "--version"], text=True).splitlines()[0]
        meta["libraries"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in Path(temp).iterdir() if f.is_file()}
        write_json(out/"metadata.json", meta)
        rows = []
        with (out/"pairs.csv").open("w", newline="") as stream:
            writer = None
            for fixtures in groups:
                fixtures = fixtures[:args.limit]
                indexed_fixtures = list(enumerate(fixtures))
                if args.reverse:
                    indexed_fixtures.reverse()
                def run(arm, f):
                    return trial(f, solvers[arm], ddp, bounded_quad, physical,
                                 native_backward.backend_counts, prefix_compiled.backend_counts)
                # Untimed warmup on one input per platform for each implementation.
                for arm in ARMS:
                    run(arm, fixtures[0])
                for rep in range(args.repeats):
                    for i, f in indexed_fixtures:
                        order = ARMS[::-1] if (i+rep+int(args.reverse)) % 2 else ARMS
                        runs = {arm: run(arm, f) for arm in order}
                        row = compare(f.group, f.key, rep, order[0], runs["baseline"], runs["candidate"])
                        if writer is None:
                            # Both platforms have distinct actuator-limit columns. The
                            # independent within-bounds flag is recorded for both.
                            skip = ("min_motor_N", "max_motor_N", "max_abs_accel", "max_abs_yaw_rate")
                            fields = [k for k in row if not k.endswith(skip)]
                            writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                    stream.flush()
                print(f"{fixtures[0].group}: {len(fixtures)*args.repeats} pairs measured.", flush=True)
        meta["load_average_after"] = os.getloadavg()
        meta["completed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out/"metadata.json", meta)
    stats = summarize(rows, out)
    print(json.dumps(stats, indent=2))
    if any(s["verified_pairs"] != s["pairs"] or not s["candidate_forward_native"]
           or not s["baseline_backward_native"] or not s["candidate_backward_native"] for s in stats.values()):
        raise SystemExit("Correctness or native-dispatch checks failed. Inspect pairs.csv.")


if __name__ == "__main__":
    main()

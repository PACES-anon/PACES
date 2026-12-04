"""Frozen PiPER requests with balanced comparisons of Full, PACES and gated PACES."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.frozen import DATA, fingerprint, inputs_from, read_lines, write_lines
from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.audit import OBJECTIVE_ATOL, TORQUE_ATOL, compare
from experiments.piper_transfer.run import ROOT, digest, save_json


METHODS = ("full", "paces", "gated")
ORDERS = tuple(permutations(METHODS))
ORIGINAL = ROOT / "experiments/piper_screening/data/frozen"
ARCHIVE = DATA / "replans.jsonl.gz"
SOURCES = ("experiments/piper_gate/frozen.py", "experiments/piper_screening/gated.py",
           "experiments/piper_screening/frozen.py", "experiments/piper_screening/benchmark_env.py",
           "experiments/piper_transfer/planner.py", "experiments/piper_transfer/screening.py")
FILES = ("calls.jsonl.gz", "decisions.jsonl.gz", "protocol.json", "summary.json")


def registered_inputs():
    """Choose the diagnostic subgroup from the preceding campaign before this replay."""
    archived = read_lines(ARCHIVE)
    if len(archived) != 400 or any(i != r["release"] for i, r in enumerate(archived)):
        raise ValueError("Expected all 400 original releases in order")
    prior_protocol = json.loads((ORIGINAL / "protocol.json").read_text())
    prior_manifest = json.loads((ORIGINAL / "sha256.json").read_text())
    if (digest(ARCHIVE) != prior_protocol["archive_sha256"]
            or digest(ORIGINAL / "protocol.json") != prior_manifest["protocol.json"]
            or digest(ORIGINAL / "calls.jsonl.gz") != prior_manifest["calls.jsonl.gz"]):
        raise ValueError("Frozen inputs and subgroup records must match the prior campaign")
    old = [r for r in read_lines(ORIGINAL / "calls.jsonl.gz") if r["method"] == "paces" and r["round"] == 0]
    if [r["release"] for r in old] != list(range(400)):
        raise ValueError("Incomplete prior PACES sweep")
    moving = [r["release"] for r in archived if r["time_s"] < 6.]
    locked = [i for i in moving if old[i]["solved"] == len(archived[i]["input"]["horizons"])]
    if len(moving) != 300 or len(locked) != 147:
        raise ValueError("Original moving and nine-candidate subgroups have changed")
    return archived, locked


def call_schedule(count):
    for j in range(len(ORDERS)):
        releases = range(count) if j % 2 == 0 else reversed(range(count))
        for i in releases:
            for method in ORDERS[(i + j) % len(ORDERS)]:
                yield j, i, method


def measure(method, inputs, solve):
    start = perf_counter_ns()
    plan, diagnostics = solve(inputs)
    check_queue(plan, inputs)
    queue = plan.commands.copy()
    wall = perf_counter_ns() - start
    if diagnostics["solved"] != len(plan.candidates):
        raise ValueError("Solver and certificate candidate counts differ")
    record = dict(method=method, wall_ns=wall, **diagnostics,
                  digest=fingerprint(plan.horizon, plan.objective, queue),
                  scores=[c.objective for c in plan.candidates])
    return plan, record


def checked_outputs(archived, decisions, calls):
    if len(decisions) != len(archived):
        raise ValueError("Missing canonical plan")
    identities = []
    max_score_error = max_command_error = 0.
    for i, (ref, decision) in enumerate(zip(archived, decisions, strict=True)):
        if i != decision["release"] or ref["horizon"] != decision["horizon"]:
            raise ValueError(f"Archived horizon mismatch at {i}")
        grid = ref["input"]["horizons"]
        winner = int(np.argmin(decision["scores"]))
        if (len(decision["scores"]) != len(grid) or grid[winner] != decision["horizon"]
                or decision["scores"][winner] != decision["objective"]
                or np.shape(decision["commands"]) != (decision["horizon"], planner.JOINTS)):
            raise ValueError(f"Invalid winning plan at {i}")
        compare("archived candidate scores", decision["scores"], [c["objective"] for c in ref["candidates"]],
                atol=OBJECTIVE_ATOL)
        max_score_error = max(max_score_error, compare("archived objective", decision["objective"],
                                                        ref["objective"], atol=OBJECTIVE_ATOL))
        max_command_error = max(max_command_error, compare("archived complete queue", decision["commands"],
                                                            ref["commands"], atol=TORQUE_ATOL))
        identities.append(fingerprint(decision["horizon"], decision["objective"], decision["commands"]))
    for (j, i, method), call in zip(call_schedule(len(archived)), calls, strict=True):
        if (j, i, method) != (call["round"], call["release"], call["method"]) or call["digest"] != identities[i]:
            raise ValueError(f"Order or bitwise horizon, objective and torque mismatch: {j}, {i}, {method}")
        d = decisions[i]
        n = call["solved"]
        grid = archived[i]["input"]["horizons"]
        if (not 1 <= n <= len(grid) or d["horizon"] not in grid[:n]
                or np.asarray(call["scores"], dtype="<f8").tobytes() != np.asarray(d["scores"][:n], dtype="<f8").tobytes()):
            raise ValueError(f"Evaluated prefix disagrees with canonical enumeration: {j}, {i}, {method}")
        if n < len(grid):
            low, high = call["lower_at_stop"], call["upper_at_stop"]
            if not (call["stop_before"] == grid[n] and min(d["scores"][n:]) >= low > high >= d["objective"]):
                raise ValueError("Pruned suffix failed exhaustive certificate check")
        elif call["stop_before"] is not None:
            raise ValueError("Stop marker inconsistent with candidate count")
        if method == "full" and (n != len(grid) or call["certificate_ns"] != 0):
            raise ValueError("Incomplete exhaustive comparator")
        if not 0 <= call.get("gate_ns", 0) <= call["certificate_ns"] <= call["wall_ns"] or call["wall_ns"] <= 0:
            raise ValueError("Invalid nested timer")
        if method == "gated" and ("gate_ns" not in call or type(call.get("gate_open")) is not bool):
            raise ValueError("Missing gate timer or dispatch decision")
    return dict(archive_max_objective_error=max_score_error, archive_max_torque_error_nm=max_command_error,
                queue_scalars_per_method_per_sweep=sum(d["horizon"] * planner.JOINTS for d in decisions),
                bitwise_complete_decisions_per_screened_method=len(archived) * len(ORDERS))


def group_summary(releases, indexed):
    result = {}
    walls = {}
    for method in METHODS:
        rows = [[indexed[j, i, method] for i in releases] for j in range(len(ORDERS))]
        wall = np.array([[c["wall_ns"] for c in sweep] for sweep in rows]) / 1e6
        walls[method] = wall
        work = np.array([[c["solved"] for c in sweep] for sweep in rows])
        if np.any(work != work[0]):
            raise ValueError("Candidate count differs across repeated measurements")
        flat = [c for sweep in rows for c in sweep]
        result[method] = dict(
            inputs=len(releases), timed_calls=len(flat), candidates_per_sweep=int(work[0].sum()),
            early_stops_per_sweep=sum(c["stop_before"] is not None for c in rows[0]),
            p50_ms=float(np.percentile(wall, 50)), p95_ms=float(np.percentile(wall, 95)),
            round_p95_ms=np.percentile(wall, 95, axis=1).tolist(),
            certificate_p95_ms=float(np.percentile([c["certificate_ns"] for c in flat], 95) / 1e6))
        if method == "gated":
            gate = np.array([[c["gate_open"] for c in sweep] for sweep in rows])
            if np.any(gate != gate[0]):
                raise ValueError("Gate decision differs across sweeps")
            result[method]["gate_open_per_sweep"] = int(gate[0].sum())
            result[method]["gate_p95_us"] = float(np.percentile([c["gate_ns"] for c in flat], 95) / 1e3)
    for comparator in ("full", "paces"):
        # Difference of the two marginal P95s is distinct from the paired per-call differences.
        diffs = walls["gated"] - walls[comparator]
        result[f"gated_minus_{comparator}"] = dict(
            p95_delta_ms=result["gated"]["p95_ms"] - result[comparator]["p95_ms"],
            round_p95_deltas_ms=(np.percentile(walls["gated"], 95, axis=1)
                                 - np.percentile(walls[comparator], 95, axis=1)).tolist(),
            paired_wall_delta_p50_ms=float(np.median(diffs)),
            paired_wall_delta_p95_ms=float(np.percentile(diffs, 95)))
    return result


def summary(archived, locked, decisions, calls):
    checks = checked_outputs(archived, decisions, calls)
    indexed = {(r["round"], r["release"], r["method"]): r for r in calls}
    moving = [r["release"] for r in archived if r["time_s"] < 6.]
    hold = [r["release"] for r in archived if r["time_s"] >= 6.]
    observed_nine = [i for i in moving if indexed[0, i, "paces"]["solved"] == len(archived[i]["input"]["horizons"])]
    groups = {"moving": moving, "prior_nine_moving": locked, "hold": hold, "all": range(len(archived))}
    return dict(**checks, rounds=len(ORDERS), timed_calls=len(calls),
                rescan_reproduced_locked_subgroup=observed_nine == locked,
                groups={k: group_summary(releases, indexed) for k, releases in groups.items()})


def run(out, cpu):
    from experiments.piper_screening.gated import solve as solve_gated

    env = resources(cpu)
    archived, locked = registered_inputs()
    requests = [inputs_from(r) for r in archived]
    solvers = {"full": lambda x: screening.solve("full", x), "paces": lambda x: screening.solve("paces", x),
               "gated": solve_gated}
    decisions = [None] * len(requests)
    calls = []
    for method in METHODS:
        measure(method, requests[0], solvers[method])
    for j, i, method in call_schedule(len(archived)):
        plan, row = measure(method, requests[i], solvers[method])
        calls.append(row | dict(round=j, release=i))
        if method == "full" and j == 0:
            decisions[i] = dict(release=i, horizon=plan.horizon, objective=plan.objective,
                                commands=plan.commands.tolist(), scores=row["scores"])
    end_env = resources(cpu)
    metrics = summary(archived, locked, decisions, calls)
    out.mkdir()
    save_json(out / "protocol.json", dict(start=env, end=end_env, sources={s:digest(ROOT / s) for s in SOURCES},
              archive_sha256=digest(ARCHIVE), previous_calls_sha256=digest(ORIGINAL / "calls.jsonl.gz"),
              prior_nine_moving_releases=locked, method_orders=ORDERS,
              timing="From frozen input through dispatch, discretization, gate, screening, QPs, queue validation and copy. "
                     "One warm-up per method. Alternating archive traversal. Six distinct method orders per release. "
                     "Evaluation of archived outcomes and file I/O follow each timed request."))
    write_lines(out / "calls.jsonl.gz", calls)
    write_lines(out / "decisions.jsonl.gz", decisions)
    save_json(out / "summary.json", metrics)
    save_json(out / "sha256.json", {name:digest(out / name) for name in FILES})


def verify(folder):
    manifest = json.loads((folder / "sha256.json").read_text())
    if set(manifest) != set(FILES) or any(digest(folder/name) != manifest[name] for name in FILES):
        raise ValueError("Benchmark files differ from the manifest")
    archived, locked = registered_inputs()
    protocol = json.loads((folder / "protocol.json").read_text())
    if (protocol["archive_sha256"] != digest(ARCHIVE) or protocol["previous_calls_sha256"] != digest(ORIGINAL / "calls.jsonl.gz")
            or protocol["prior_nine_moving_releases"] != locked):
        raise ValueError("Input archive or locked subgroup changed")
    result = summary(archived, locked, read_lines(folder / "decisions.jsonl.gz"), read_lines(folder / "calls.jsonl.gz"))
    if result != json.loads((folder / "summary.json").read_text()):
        raise ValueError("Summary differs from the paired raw measurements")
    print(f"Verified {result['timed_calls']} calls and {len(locked)} locked motion inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collect = modes.add_parser("run")
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--cpu", type=int)
    audit = modes.add_parser("verify")
    audit.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.data)
        return
    if args.out.exists():
        parser.error("Choose a new output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as work:
        stage = Path(work) / "run"
        run(stage, args.cpu)
        stage.rename(args.out)


if __name__ == "__main__":
    main()

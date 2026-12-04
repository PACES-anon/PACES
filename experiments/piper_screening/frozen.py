"""Compare three actual planners on every release of the published PiPER transfer."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from experiments.piper_transfer import screening
from experiments.piper_transfer.audit import OBJECTIVE_ATOL, TORQUE_ATOL, compare
from experiments.piper_transfer.run import ROOT, digest, save_json
from .benchmark_env import check_queue, resources


DATA = ROOT / "experiments/piper_transfer/data"
METHODS = ("full", "time", "paces")
ORDERS = tuple(itertools.permutations(METHODS))
SOURCES = ("experiments/piper_screening/frozen.py", "experiments/piper_screening/benchmark_env.py",
           "experiments/piper_transfer/screening.py", "experiments/piper_transfer/planner.py")


def read_lines(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def write_lines(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def inputs_from(record):
    raw = record["input"]
    fields = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items() if k not in ("dt", "horizons")}
    for value in fields.values():
        value.setflags(write=False)
    return fields | dict(dt=raw["dt"], horizons=tuple(raw["horizons"]))


def fingerprint(horizon, score, commands):
    return hashlib.sha256(int(horizon).to_bytes(4, "little") + np.asarray(score, dtype="<f8").tobytes()
                          + np.asarray(commands, dtype="<f8").tobytes()).hexdigest()


def measure(method, frozen):
    start = perf_counter_ns()
    plan, info = screening.solve(method, frozen)
    check_queue(plan, frozen)
    commands = plan.commands.copy()
    wall = perf_counter_ns() - start
    return plan, commands, dict(method=method, wall_ns=wall, **info,
                                digest=fingerprint(plan.horizon, plan.objective, commands))


def checked_summary(records, decisions, timings):
    count = len(records)
    if count != 400 or len(decisions) != count or len(timings) != len(ORDERS)*count*len(METHODS):
        raise ValueError("Incomplete registered six-round campaign")
    archive_exact_score = archive_exact_queue = 0
    max_score_error = max_queue_error = 0.
    for i, (source, d) in enumerate(zip(records, decisions, strict=True)):
        if source["release"] != i or d["release"] != i or source["horizon"] != d["horizon"]:
            raise ValueError(f"Different input or archived horizon at {i}")
        if np.shape(d["commands"]) != (d["horizon"], 6):
            raise ValueError(f"Invalid saved queue at {i}")
        queue = np.asarray(d["commands"], dtype="<f8")
        archive_queue = np.asarray(source["commands"], dtype="<f8")
        max_queue_error = max(max_queue_error, compare("archived queue", queue, archive_queue, atol=TORQUE_ATOL))
        max_score_error = max(max_score_error, compare("archived objective", d["objective"], source["objective"], atol=OBJECTIVE_ATOL))
        archive_exact_queue += queue.tobytes() == archive_queue.tobytes()
        archive_exact_score += np.float64(d["objective"]).tobytes() == np.float64(source["objective"]).tobytes()
        if len(d["scores"]) != len(source["candidates"]):
            raise ValueError("Incomplete canonical score trace")
        compare("all archived objectives", d["scores"], [c["objective"] for c in source["candidates"]], atol=OBJECTIVE_ATOL)
    for pos, call in enumerate(timings):
        triplet, order_slot = divmod(pos, 3)
        round_id, offset = divmod(triplet, count)
        i = offset if round_id % 2 == 0 else count - 1 - offset
        method = ORDERS[(i + round_id) % 6][order_slot]
        d = decisions[i]
        if (i, round_id, method) != (call["release"], call["round"], call["method"]):
            raise ValueError("Measurement order differs from the protocol")
        if call["digest"] != fingerprint(d["horizon"], d["objective"], d["commands"]):
            raise ValueError(f"Different score, horizon or complete queue: {i}, {method}")
        if not (0 <= call["certificate_ns"] <= call["wall_ns"]) or call["wall_ns"] <= 0:
            raise ValueError("Invalid timing")
        grid = records[i]["input"]["horizons"]
        n = call["solved"]
        if not 1 <= n <= len(grid) or d["horizon"] not in grid[:n]:
            raise ValueError("Inconsistent solved prefix")
        if method == "full" and (n != len(grid) or call["certificate_ns"] != 0):
            raise ValueError("Incomplete full-scan comparator")
        if n < len(grid):
            lo, hi = call["lower_at_stop"], call["upper_at_stop"]
            if not (call["stop_before"] == grid[n] and min(d["scores"][n:]) >= lo > hi >= d["objective"]):
                raise ValueError("Stop certificate disagrees with the exhaustive suffix")
        elif call["stop_before"] is not None:
            raise ValueError("Unexpected early stop")
    groups = {}
    for phase in ("all", "moving", "hold"):
        indices = {i for i, r in enumerate(records) if phase == "all" or (r["time_s"] < 6) == (phase == "moving")}
        group = {}
        for method in METHODS:
            calls = [t for t in timings if t["method"] == method and t["release"] in indices]
            solves = [sum(t["solved"] for t in calls if t["round"] == j) for j in range(6)]
            if len(set(solves)) != 1:
                raise ValueError("Candidate work changed between sweeps")
            def ms(key, values, quantile):
                return float(np.percentile([c[key] for c in values], quantile) / 1e6)
            group[method] = dict(inputs=len(indices), calls=len(calls), candidates_per_sweep=solves[0],
                                 p50_ms=ms("wall_ns", calls, 50), p95_ms=ms("wall_ns", calls, 95),
                                 certificate_p95_ms=ms("certificate_ns", calls, 95),
                                 round_p95_ms=[ms("wall_ns", [t for t in calls if t["round"] == j], 95)
                                               for j in range(6)])
        groups[phase] = group
    return dict(inputs=count, rounds=6, timed_calls=len(timings), comparisons_per_screened_method=count*6,
                commands_scalars_per_sweep=sum(d["horizon"] * 6 for d in decisions),
                archive_exact_objectives=archive_exact_score, archive_exact_queues=archive_exact_queue,
                archive_max_objective_error=max_score_error, archive_max_torque_error_nm=max_queue_error, groups=groups)


def run(out, cpu):
    env = resources(cpu)
    records = read_lines(DATA / "replans.jsonl.gz")
    frozen = [inputs_from(r) for r in records]
    decisions = [None] * len(records)
    timings = []
    for method in METHODS:
        measure(method, frozen[0])
    for j in range(6):
        indices = range(len(records)) if j % 2 == 0 else reversed(range(len(records)))
        for i in indices:
            batch = {}
            for method in ORDERS[(i + j) % 6]:
                plan, commands, diag = measure(method, frozen[i])
                timings.append(diag | dict(release=i, round=j))
                batch[method] = plan
            full = batch["full"]
            for method in ("time", "paces"):
                partial = batch[method]
                if partial.candidates != full.candidates[:len(partial.candidates)]:
                    raise ValueError(f"Canonical QP candidate changed: {i}, {method}")
            if j == 0:
                decisions[i] = dict(release=i, horizon=full.horizon, objective=full.objective,
                                    commands=full.commands.tolist(), scores=[c.objective for c in full.candidates])
        print(f"Completed frozen sweep {j+1}/6", flush=True)
    summary = checked_summary(records, decisions, timings)
    out.mkdir()
    write_lines(out / "calls.jsonl.gz", timings)
    write_lines(out / "decisions.jsonl.gz", decisions)
    save_json(out / "summary.json", summary)
    save_json(out / "protocol.json", dict(start=env, end=resources(cpu), sources={p:digest(ROOT/p) for p in SOURCES},
              archive_sha256=digest(DATA / "replans.jsonl.gz"), methods=METHODS, method_orders=ORDERS,
              scope="Existing frozen arrays through canonical planning, screening, torque validation and queue copy.",
              repeats="Six permutations per release; alternating forward and reverse archive sweeps. One warm-up per method."))
    files = ("calls.jsonl.gz", "decisions.jsonl.gz", "summary.json", "protocol.json")
    save_json(out / "sha256.json", {name:digest(out/name) for name in files})


def verify(folder):
    manifest = json.loads((folder / "sha256.json").read_text())
    for name, expected in manifest.items():
        if digest(folder/name) != expected:
            raise ValueError(f"Archive hash mismatch: {name}")
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol["archive_sha256"] != digest(DATA / "replans.jsonl.gz"):
        raise ValueError("Unexpected frozen input archive")
    summary = checked_summary(read_lines(DATA/"replans.jsonl.gz"), read_lines(folder/"decisions.jsonl.gz"),
                              read_lines(folder/"calls.jsonl.gz"))
    if summary != json.loads((folder / "summary.json").read_text()):
        raise ValueError("Published summary differs from per-request results")
    print(f"Verified {summary['timed_calls']} calls and both complete-queue comparisons.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--out", type=Path)
    paths.add_argument("--verify", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        return
    if args.out.exists():
        parser.error("Select a fresh output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp)/"frozen"
        run(stage, args.cpu)
        stage.rename(args.out)


if __name__ == "__main__":
    main()

"""Measure and audit full, prior gated and optimized decisions on the published PiPER inputs."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_gate import frozen as original
from experiments.piper_screening import gated
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_screening.frozen import fingerprint, inputs_from, read_lines, write_lines
from experiments.piper_transfer import screening
from experiments.piper_transfer.audit import OBJECTIVE_ATOL, TORQUE_ATOL, compare
from experiments.piper_transfer.run import ROOT, digest, save_json


METHODS = ("full", "gated", "optimized")
ORDERS = tuple(permutations(METHODS))
FILES = ("calls.jsonl.gz", "decisions.jsonl.gz", "protocol.json", "summary.json")


def schedule(count):
    for sweep in range(len(ORDERS)):
        indices = range(count) if sweep % 2 == 0 else reversed(range(count))
        for release in indices:
            for method in ORDERS[(sweep + release) % len(ORDERS)]:
                yield sweep, release, method


def summarize(records, locked, decisions, calls):
    if len(decisions) != len(records):
        raise ValueError("Missing canonical decisions")
    digests = []
    max_score_error = max_queue_error = 0.0
    for i, (decision, record) in enumerate(zip(decisions, records, strict=True)):
        scores = decision["scores"]
        grid = record["input"]["horizons"]
        h = decision["horizon"]
        if (i != decision["release"] or len(scores) != len(grid) or h != record["horizon"]
                or grid[int(np.argmin(scores))] != h or min(scores) != decision["objective"]
                or np.shape(decision["commands"]) != (h, 6)):
            raise ValueError(f"Canonical decision inconsistent at release {i}")
        compare("archived candidate objectives", scores, [c["objective"] for c in record["candidates"]],
                atol=OBJECTIVE_ATOL)
        max_score_error = max(max_score_error,compare("archive objective", decision["objective"],
                                                     record["objective"], atol=OBJECTIVE_ATOL))
        max_queue_error = max(max_queue_error,compare("archive six-axis queue", decision["commands"],
                                                     record["commands"], atol=TORQUE_ATOL))
        digests.append(fingerprint(h, decision["objective"], decision["commands"]))

    index = {}
    for (sweep, i, method), row in zip(schedule(len(records)), calls, strict=True):
        if ((sweep, i, method) != (row["sweep"], row["release"], row["method"]) or row["digest"] != digests[i]
                or not 0 <= row.get("gate_ns", 0) <= row["certificate_ns"] <= row["wall_ns"]):
            raise ValueError(f"Different decision digest, schedule or invalid clocks at {sweep}/{i}/{method}")
        n, decision = row["solved"], decisions[i]
        grid = records[i]["input"]["horizons"]
        if (not 1 <= n <= len(grid) or decision["horizon"] not in grid[:n]
                or np.asarray(row["scores"], dtype="<f8").tobytes()
                != np.asarray(decision["scores"][:n], dtype="<f8").tobytes()):
            raise ValueError(f"Different candidate prefix at {i}/{method}")
        if n < len(grid):
            if (method == "full" or row["stop_before"] != grid[n]
                    or not min(decision["scores"][n:]) >= row["lower_at_stop"] > row["upper_at_stop"] >= decision["objective"]):
                raise ValueError(f"Certificate failed the exhaustive suffix check at {i}/{method}")
        elif row["stop_before"] is not None:
            raise ValueError(f"Unexpected stop at {i}/{method}")
        index[sweep,i,method] = row

    groups = {}
    for phase, releases in (("motion", [i for i,r in enumerate(records) if r["time_s"] < 6]),
                            ("hold", [i for i,r in enumerate(records) if r["time_s"] >= 6]),
                            ("prior_unproductive_motion", locked)):
        metrics = {}
        for method in METHODS:
            sweeps = [[index[j,i,method] for i in releases] for j in range(len(ORDERS))]
            if any([c["solved"] for c in s] != [c["solved"] for c in sweeps[0]] for s in sweeps[1:]):
                raise ValueError("Candidate counts changed between repeats")
            wall = np.asarray([[c["wall_ns"] for c in s] for s in sweeps])/1e6
            metrics[method] = dict(p50_ms=float(np.median(wall)), p95_ms=float(np.percentile(wall,95)),
                round_p95_ms=np.percentile(wall,95,axis=1).tolist(), candidates=sum(c["solved"] for c in sweeps[0]),
                early_stops=sum(c["stop_before"] is not None for c in sweeps[0]),
                certificate_p95_us=float(np.percentile([c["certificate_ns"] for s in sweeps for c in s],95)/1e3))
        groups[phase] = dict(inputs=len(releases), methods=metrics)
    hold_match = sum((index[0,i,"optimized"]["solved"], index[0,i,"optimized"]["stop_before"])
                     == (index[0,i,"gated"]["solved"], index[0,i,"gated"]["stop_before"])
                     for i,r in enumerate(records) if r["time_s"] >= 6)
    return dict(inputs=len(records), calls=len(calls), rounds=len(ORDERS), bitwise_per_method=len(records)*len(ORDERS),
                queue_scalars_per_sweep=sum(d["horizon"]*6 for d in decisions),
                archive_max_score_error=max_score_error, archive_max_torque_error_nm=max_queue_error,
                same_hold_stop_and_work_as_gated=hold_match, groups=groups)


def run(folder, cpu):
    from . import optimized

    start = resources(cpu)
    records, locked = original.registered_inputs()
    requests = [inputs_from(r) for r in records]
    solvers = {"full":lambda x:screening.solve("full",x), "gated":gated.solve, "optimized":optimized.solve}
    for method in METHODS:
        original.measure(method,requests[0],solvers[method])
    calls = []
    decisions = []
    for sweep, i, method in schedule(len(records)):
        plan, row = original.measure(method,requests[i],solvers[method])
        if method == "full" and sweep == 0:
            decisions.append(dict(release=i, horizon=plan.horizon, objective=plan.objective,
                                  commands=plan.commands.tolist(), scores=row["scores"]))
        calls.append(row | dict(sweep=sweep,release=i))
    end = resources(cpu)
    report = summarize(records,locked,decisions,calls)
    write_lines(folder/"calls.jsonl.gz",calls)
    write_lines(folder/"decisions.jsonl.gz",decisions)
    save_json(folder/"summary.json",report)
    paths = set(original.SOURCES) | {"experiments/piper_motion_tail/frozen.py",
                                    "experiments/piper_motion_tail/optimized.py", "experiments/piper_gate/frozen.py"}
    paths.update(str(p.relative_to(ROOT)) for p in Path(__file__).parent.glob("native.*")
                 if p.suffix in {".py", ".h", ".c"})
    save_json(folder/"protocol.json",dict(archive_sha256=digest(original.ARCHIVE), start=start, end=end, methods=METHODS,
              orders=ORDERS, locked=locked, sources={s:digest(ROOT/s) for s in sorted(paths)},
              timing="Single-thread, ordinary GC, one warm-up per method. Wall time includes dispatch, all screening, "
                     "candidate solves, queue validation and copy. Fingerprinting and file I/O follow the timed return."))
    save_json(folder/"sha256.json",{f:digest(folder/f) for f in FILES})


def verify(folder):
    manifest = json.loads((folder/"sha256.json").read_text())
    if manifest != {f:digest(folder/f) for f in FILES}:
        raise ValueError("Frozen campaign hash mismatch")
    protocol = json.loads((folder/"protocol.json").read_text())
    records, locked = original.registered_inputs()
    if protocol["archive_sha256"] != digest(original.ARCHIVE) or protocol["locked"] != locked:
        raise ValueError("Frozen inputs changed")
    result = summarize(records, locked, read_lines(folder/"decisions.jsonl.gz"), read_lines(folder/"calls.jsonl.gz"))
    if result != json.loads((folder/"summary.json").read_text()):
        raise ValueError("Published summary does not match the raw data")
    print(f"Verified {result['calls']} frozen calls and all suffix bounds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collect = modes.add_parser("run")
    collect.add_argument("--out",type=Path,required=True)
    collect.add_argument("--cpu",type=int)
    modes.add_parser("verify").add_argument("--data",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.data)
        return
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/"campaign"
        stage.mkdir()
        run(stage,args.cpu)
        stage.rename(args.out)


if __name__ == "__main__":
    main()

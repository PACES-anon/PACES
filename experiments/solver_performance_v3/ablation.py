"""Isolate the optional native backward pass inside the same v3 solver."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.solver_performance_v3.run import (
    COMMIT, THREADS, attempt, build_native, get_fixtures, source_hashes, write_csv,
)

ARMS = ("scipy", "native")


def verify_pair(scipy_run, native_run):
    pair = {"verified": False}
    for name, row in zip(ARMS, (scipy_run, native_run)):
        if "U" not in row:
            return dict(pair, reason=f"{name}: {row.get('solver_error') or row.get('validation_error')}")
    a, b = scipy_run, native_run
    flags_ok = all(r["accepted"] == r["attempted"][:len(r["accepted"])] and
                   len(r["attempted"]) - len(r["accepted"]) in (0, 1) for r in (a, b))
    pair["decisions_equal"] = flags_ok and all(a[k] == b[k] for k in ("T", "scanned", "attempted", "accepted"))
    pair["work_equal"] = all(a[k] == b[k] for k in ("calls", "stages"))
    pair["dispatch_verified"] = (sum(a["dispatch"].values()) == 0 and
                                 sum(b["dispatch"].values()) == len(b["attempted"]))
    pair["bounds_ok"] = a["within_actuator_bounds"] and b["within_actuator_bounds"]
    pair["max_replay_error"] = max(a["replay_state_error"], b["replay_state_error"])
    if a["T"] != b["T"]:
        return dict(pair, reason="different trajectory lengths")
    for k in ("X", "U", "cost", "input_effort"):
        pair["abs_" + k] = float(np.max(np.abs(np.asarray(a[k]) - b[k])))
    pair["within_tolerance"] = (max(pair["abs_X"], pair["abs_U"], pair["max_replay_error"]) <= 1e-8 and
                                all(pair["abs_" + k] <= 1e-8 * max(1., abs(a[k]))
                                    for k in ("cost", "input_effort")))
    pair["verified"] = all(pair[k] for k in ("decisions_equal", "work_equal", "dispatch_verified",
                                              "bounds_ok", "within_tolerance"))
    return pair


def summarize(data, out):
    with gzip.open(data / "attempts.jsonl.gz", "rt") as stream:
        raw = [json.loads(s) for s in stream]
    index = {(r["group"], r["case"], r["method"], r["rep"]): r for r in raw}
    assert len(raw) == len(index) == 336
    checks, inputs, report = [], [], {}
    for group, n in (("flight", 8), ("docking", 48)):
        cases = list(dict.fromkeys(r["case"] for r in raw if r["group"] == group))
        assert len(cases) == n
        for i, case in enumerate(cases):
            result = {"group": group, "case": case}
            for j, name in enumerate(ARMS):
                trials = [index[group, case, name, rep] for rep in range(3)]
                assert all(r["slot"] == (i + r["rep"] + j) % 2 for r in trials)
                result[name + "_errors"] = sum("U" not in r for r in trials)
                for clock in ("wall", "cpu"):
                    result[f"{name}_{clock}_ms"] = float(np.median([r[clock+"_ns"] for r in trials])) / 1e6
            for clock in ("wall", "cpu"):
                result[clock+"_ratio"] = result["scipy_"+clock+"_ms"] / result["native_"+clock+"_ms"]
            inputs.append(result)
            for rep in range(3):
                pair = verify_pair(index[group, case, "scipy", rep], index[group, case, "native", rep])
                checks.append(dict(group=group, case=case, rep=rep, **pair))
        cells = [r for r in inputs if r["group"] == group]
        pairs = [r for r in checks if r["group"] == group]
        compiled = [r for r in raw if r["group"] == group and r["method"] == "native"]
        ratios = [r["wall_ratio"] for r in cells]
        stats = dict(inputs=n, total_calls=n*6, matched_pairs=n*3,
                     verified_pairs=sum(r["verified"] for r in pairs),
                     failed_calls=sum(r["scipy_errors"]+r["native_errors"] for r in cells),
                     faster_inputs=sum(r>1. for r in ratios), slower_inputs=sum(r<1. for r in ratios),
                     median_wall_ratio=float(np.median(ratios)), wall_ratio_range=[min(ratios), max(ratios)],
                     median_cpu_ratio=float(np.median([r["cpu_ratio"] for r in cells])),
                     native_backward_calls=sum(r["dispatch"]["native"] for r in compiled),
                     compiled_arm_fallbacks=sum(r["dispatch"]["scipy"] for r in compiled))
        for name in ARMS:
            times = [r[name+"_wall_ms"] for r in cells]
            stats[name+"_wall_median_ms"], stats[name+"_wall_p95_ms"] = np.percentile(times, [50, 95]).tolist()
        for k in ("abs_X", "abs_U", "abs_cost", "abs_input_effort", "max_replay_error"):
            stats[k] = max((r[k] for r in pairs if k in r), default=None)
        report[group] = stats
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"paired_checks.csv", checks)
    write_csv(out/"per_input.csv", inputs)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def acquire(hop, out):
    if out.exists():
        raise ValueError("Timing needs a fresh output directory.")
    if sys.flags.optimize or any(os.getenv(k) != "1" for k in THREADS):
        raise ValueError("Enable assertions and set all three BLAS/OMP threading variables to 1.")
    head = subprocess.check_output(["git", "-C", str(hop), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError("Unexpected HOP revision.")
    sys.path[:0] = [str(hop), str(ROOT/"reproduction"), str(HERE.parent/"bounded_quad"), str(HERE.parent/"closed_loop")]
    import ddp
    import bounded_quad
    import docking_mpc
    import native_backward
    import backward_fast
    import prefix_v3
    from summarize import physical

    blocks = get_fixtures(ddp, bounded_quad, docking_mpc)
    backends = {"scipy": backward_fast.iLQR_backward_pass, "native": native_backward.iLQR_backward_pass}
    digest = source_hashes(hop)
    digest["experiments/solver_performance_v3/ABLATION.md"] = hashlib.sha256((HERE/"ABLATION.md").read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="horizon-ablation-") as directory:
        native = build_native(native_backward.prepare_native, directory)
        meta = dict(HOP=head, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    platform=platform.platform(), machine=platform.machine(), threads={k: os.getenv(k) for k in THREADS},
                    native=native, sha256=digest, load_start=os.getloadavg(), load_by_round={}, warmup={},
                    utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        out.mkdir(parents=True)
        def save():
            (out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
        save()
        with gzip.open(out/"attempts.jsonl.gz", "wt", compresslevel=3) as stream:
            for fixtures in blocks:
                group = fixtures[0].group
                for name in ARMS:
                    with patch.object(prefix_v3, "backward", backends[name]):
                        warm = attempt(fixtures[0], prefix_v3.solve_prefix_v3, name, -1, -1, ddp, bounded_quad, physical)
                    meta["warmup"][group+"_"+name] = warm.get("solver_error") or warm.get("validation_error")
                for rep in range(3):
                    for i, f in enumerate(fixtures):
                        for slot, name in enumerate(ARMS if (i+rep)%2 == 0 else ARMS[::-1]):
                            before = native_backward.backend_counts()
                            with patch.object(prefix_v3, "backward", backends[name]):
                                r = attempt(f, prefix_v3.solve_prefix_v3, name, rep, slot, ddp, bounded_quad, physical)
                            r["dispatch"] = {k:v-before[k] for k,v in native_backward.backend_counts().items()}
                            if "U" in r:
                                delta = np.asarray(r["U"]) - f.args[2]
                                r["input_effort"] = .5 * float(np.sum((delta @ f.args[4]) * delta))
                            stream.write(json.dumps(r, separators=(",",":"), allow_nan=False)+"\n")
                    stream.flush()
                    meta["load_by_round"][f"{group}_{rep}"] = os.getloadavg()
                    save()
                    print(f"{group}: completed ablation round {rep+1}", flush=True)
        final = source_hashes(hop)
        meta["sources_unchanged"] = all(final.get(k) == v for k,v in digest.items() if not k.endswith("ABLATION.md"))
        meta["sources_unchanged"] &= hashlib.sha256((HERE/"ABLATION.md").read_bytes()).hexdigest() == digest["experiments/solver_performance_v3/ABLATION.md"]
        meta["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
    summarize(out, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hop", type=Path)
    mode.add_argument("--audit", type=Path, help="Recompute reports from existing timed calls")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.audit:
        summarize(args.audit, args.out)
    else:
        acquire(args.hop.resolve(), args.out)


if __name__ == "__main__":
    main()

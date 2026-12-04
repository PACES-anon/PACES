"""Acquire a predeclared closed-loop comparison on fresh simulated docking starts."""
import argparse
from collections import Counter
from functools import partial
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

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "deadline_docking")]
from run_deadline import COMMIT, INPUT_WEIGHTS, STATE_WEIGHTS, TERMINAL_WEIGHTS, episode

METHODS = ("v3", "v4")
CONDITIONS = ("disturbed", "nominal")
SEEDS = range(400, 448)
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


MECHANISMS = ("v3", "nominal_analytic", "capture_fd", "v4", "fixed30")
MECHANISM_SEEDS = range(460, 484)


def design(batch, study="main"):
    if study == "mechanisms":
        for i, seed in enumerate(MECHANISM_SEEDS):
            offset = i % len(MECHANISMS)
            for method in MECHANISMS[offset:] + MECHANISMS[:offset]:
                yield seed, "disturbed", method
        return
    for i, seed in enumerate(SEEDS):
        conditions = CONDITIONS if (i + batch - 1) % 2 == 0 else CONDITIONS[::-1]
        for condition in conditions:
            reverse = (i + batch - 1 + CONDITIONS.index(condition)) % 2
            for method in METHODS[::(-1 if reverse else 1)]:
                yield seed, condition, method


def source_hashes(hop):
    files = [HERE / name for name in ("PROTOCOL.md", "MECHANISMS.md", "aggregate.py", "run.py")]
    files += [HERE.parent / "deadline_docking" / name for name in ("run_deadline.py", "verify_and_summarize.py")]
    files += [HERE.parent / "closed_loop" / name for name in ("docking_mpc.py", "fixed_ilqr.py")]
    files += [HERE.parent / "solver_performance_v3" / "run.py"]
    files += list((ROOT / "reproduction").glob("*.py")) + list((ROOT / "reproduction").glob("*.c"))
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    for f in sorted(hop.glob("*.py")):
        hashes[f"upstream_hop/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    return hashes


def acquire_batch(hop, dest, batch, study):
    import scipy
    if sys.flags.optimize or any(os.environ.get(k) != "1" for k in THREADS):
        raise RuntimeError("Use assertions and set each numerical thread count to one.")
    sha = subprocess.check_output(["git", "-C", str(hop), "rev-parse", "HEAD"], text=True).strip()
    if sha != COMMIT:
        raise ValueError(f"Expected upstream {COMMIT}, found {sha}")
    sys.path[:0] = [str(hop), str(ROOT / "reproduction"), str(HERE.parent / "closed_loop")]
    import docking_mpc as docking
    from docking_v4 import make_solver
    from fixed_ilqr import solve_fixed
    import native_backward
    from prefix_v3 import prepare_native, solve_prefix_v3
    from experiments.solver_performance_v3.run import build_native

    for W, diagonal in ((docking.Q, STATE_WEIGHTS), (docking.R, INPUT_WEIGHTS), (docking.QF, TERMINAL_WEIGHTS)):
        np.testing.assert_array_equal(W, np.diag(diagonal))
    docking.N = 160
    dest.mkdir(parents=True, exist_ok=True)
    raw = dest / f"batch{batch}.jsonl.gz"
    meta_file = dest / f"batch{batch}.meta.json"
    if raw.exists() or meta_file.exists():
        raise FileExistsError(f"Batch {batch} already exists.")
    hashes = source_hashes(hop)
    if batch == 2:
        prior = json.loads((dest / "batch1.meta.json").read_text())
        if not prior["complete"] or hashes != prior["sha256"]:
            raise RuntimeError("The two batches require an identical source snapshot.")
    make = {"v3": lambda: solve_prefix_v3, "v4": make_solver,
            "capture_fd": lambda: make_solver(mode="capture_fd"),
            "nominal_analytic": lambda: make_solver(mode="nominal_analytic"),
            "fixed30": lambda: partial(solve_fixed, horizon=30)}
    mechanisms = study == "mechanisms"
    seeds = MECHANISM_SEEDS if mechanisms else SEEDS
    methods = MECHANISMS if mechanisms else METHODS
    expected = 120 if mechanisms else 192
    with tempfile.TemporaryDirectory(prefix="docking-native-") as temp:
        native = build_native(prepare_native, temp)
        if not native_backward.native_ready():
            raise RuntimeError("Native backward unavailable.")
        meta = dict(batch=batch, study=study, HOP=sha, sha256=hashes, native=native, python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    machine=platform.machine(), threads={k: os.environ[k] for k in THREADS},
                    utc_start=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    load_start=os.getloadavg(), complete=False, seed_first=seeds.start, n_seeds=len(seeds),
                    cap=docking.N, deadline_ms=50, releases_per_episode=24)
        meta_file.write_text(json.dumps(meta, indent=2) + "\n")
        for name in methods[::(1 if batch == 1 else -1)]:
            episode(100, True, 50, name, make[name](), docking, 3, False)
        count = 0
        dispatch = {m: Counter() for m in methods}
        with gzip.open(raw, mode="xt", encoding="utf-8", compresslevel=3) as stream:
            for seed, condition, name in design(batch, study):
                controller = make[name]()
                before = native_backward.backend_counts()
                row = episode(seed, condition == "disturbed", 50, name, controller, docking, 24, False)
                after = native_backward.backend_counts()
                row["backward_dispatch"] = {k: after[k] - before[k] for k in before}
                dispatch[name].update(row["backward_dispatch"])
                if hasattr(controller, "slip_speed"):
                    row["capture_final_slip_estimate"] = float(controller.slip_speed)
                    row["capture_last_target"] = controller.last_target
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                count += 1
        if source_hashes(hop) != hashes:
            raise RuntimeError("Sources changed during acquisition.")
        if count != expected:
            raise ValueError(f"Expected {expected} episodes, got {count}")
        meta.update(complete=True, episodes=count, sha256_raw=hashlib.sha256(raw.read_bytes()).hexdigest(),
                    utc_end=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), load_end=os.getloadavg(),
                    backward_dispatch={k: dict(v) for k,v in dispatch.items()})
        meta_file.write_text(json.dumps(meta, indent=2) + "\n")
        print(f"Batch {batch} captured {count} episodes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2))
    parser.add_argument("--study", choices=("main", "mechanisms"), default="main")
    args = parser.parse_args()
    if args.study == "mechanisms" and args.batch == 2:
        parser.error("The mechanism comparison has only one batch.")
    hop = args.hop.resolve()
    if args.batch is not None:
        acquire_batch(hop, args.out, args.batch, args.study)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    for batch in ((1, 2) if args.study == "main" else (1,)):
        subprocess.run([sys.executable, "-B", str(__file__), "--hop", str(hop), "--out", str(args.out),
                        "--batch", str(batch), "--study", args.study], check=True, env={**os.environ, **dict.fromkeys(THREADS, "1")})
    from aggregate import reports
    reports(args.out, args.out, args.study)


if __name__ == "__main__":
    main()

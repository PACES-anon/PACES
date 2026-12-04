"""Portable engineering rerun; never substitutes for formal validation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("condensing", "reduced"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            parser.error("--cpu requires a platform with sched_setaffinity")
        os.sched_setaffinity(0, {args.cpu})
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

    import numpy as np

    from experiments.fixed_nmpc.backend import GOAL, relative
    from experiments.fixed_nmpc.run import safe_json
    from experiments.nonlinear_screen.backend import NativeFlight, QpPool
    from experiments.nonlinear_screen.controller import model_for
    from experiments.refinement_frontier import backend

    root = Path(__file__).resolve().parents[4]
    inputs_path = root/"experiments/nonlinear_screen/inputs.json"
    starts = [row for row in json.loads(inputs_path.read_text())["starts"] if row["cohort"] == "development"]
    if len(starts) != 8:
        raise ValueError("Expected exactly the original eight development starts")
    if args.suite == "condensing":
        configs = {f"gn_{c}": {"hessian": "GAUSS_NEWTON", "regularization": "NO_REGULARIZE",
                                "condensing_horizon": c} for c in (10, 5, 3, 1)}
        configs.update({f"exact_project_{c}": {"hessian": "EXACT", "regularization": "PROJECT",
                                               "condensing_horizon": c} for c in (10, 5, 3, 1)})
    else:
        configs = {f"exact_raw_{c}": {"hessian": "EXACT", "regularization": "NO_REGULARIZE",
                                       "condensing_horizon": c} for c in (10, 5)}
        configs.update({f"exact_reduced_{c}": {"hessian": "EXACT", "regularization": "PROJECT_REDUC_HESS",
                                               "condensing_horizon": c} for c in (10, 5)})
    native = NativeFlight(args.generated)
    horizons = (30, 50)
    pool = QpPool(horizons, args.generated, native=native)
    solvers = {(n, key): backend.Refiner(n, generated=args.generated, native=native, config=config)
               for n in horizons for key, config in configs.items()}
    seeds = {}
    for row in starts:
        state = relative(np.array(row["x0"]))+GOAL
        model, _ = model_for(native, state, np.zeros((max(horizons), 4)))
        for n in horizons:
            proposal = pool.solve(model, n)
            if proposal.get("error"):
                raise ArithmeticError(f"Unusable canonical seed: {row['start_id']}, N={n}: {proposal['error']}")
            seeds[row["start_id"], n] = proposal["controls"]
    records = []
    for phase in ("primary", "reverse"):
        tasks = [(row, n, key) for row in starts for n in horizons for key in configs]
        if phase == "reverse":
            tasks.reverse()
        for row, n, key in tasks:
            solver = solvers[n, key]
            solver.reset()
            state = np.array(row["x0"])
            started = perf_counter_ns()
            result = solver.request(state, elapsed_stages=0, seed_u=seeds[row["start_id"], n], reset_memory=True)
            if not result.get("error"):
                try:
                    result = native.validate_queue(state, result)
                except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    result["error"] = f"{type(exc).__name__}: {exc}"
            result["total_ns"] = perf_counter_ns()-started
            result.update(phase=phase, start=row["start_id"], N=n, config=key)
            records.append(result)
    summary = {}
    for n in horizons:
        for key in configs:
            rows = [r for r in records if r["N"] == n and r["config"] == key]
            residuals = [v for r in rows for v in r.get("residuals", []) if v is not None]
            costs = [r.get("common_rollout_J") for r in rows]
            summary[f"{n}_{key}"] = {
                "requests": len(rows), "errors": sum("error" in r for r in rows),
                "converged": sum(r.get("converged", False) for r in rows),
                "fallbacks": sum(r.get("refinement_fallback", False) for r in rows),
                "iterations": [r.get("iterations") for r in rows],
                "p50_ms": float(np.median([r["total_ns"] for r in rows])/1e6),
                "p95_ms": float(np.quantile([r["total_ns"] for r in rows], .95)/1e6),
                "sum_nonlinear_prediction_J": sum(costs) if all(v is not None for v in costs) else None,
                "maximum_known_residual": max(residuals) if residuals else None,
            }
    source_paths = [Path(__file__), Path(backend.__file__), root/"experiments/nonlinear_screen/backend.py",
                    root/"experiments/fixed_nmpc/backend.py"]
    dependency_path = os.environ.get("FIXED_NMPC_DEPENDENCIES")
    report = {
        "scope": "engineering rerun using final backend; not historical timing regeneration or formal validation",
        "suite": args.suite, "configs": configs, "summary": summary, "records": records,
        "inputs_sha256": digest(inputs_path),
        "sources": {str(p.relative_to(root)): digest(p) for p in source_paths},
        "dependency_manifest_sha256": digest(dependency_path) if dependency_path else None,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "setup": {f"{n}_{key}": value.metadata for (n, key), value in solvers.items()},
    }
    args.out.mkdir(parents=True)
    raw = json.dumps(safe_json(report), indent=2, allow_nan=False).encode()
    (args.out/"pilot.json.gz").write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    (args.out/"summary.json").write_text(json.dumps(safe_json(summary), indent=2, allow_nan=False)+"\n")
    print(json.dumps(safe_json(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

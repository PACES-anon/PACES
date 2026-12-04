"""Single-threaded runner for the six PACES strong-baseline benchmarks (Table IV & Sec. V-E)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

BENCHMARKS = {
    "hover":   ("bench_hover_rump.py",    "Hover 144-record Rump C verification kernel"),
    "go2":     ("bench_go2_exact.py",     "Unitree Go2 exact __int128 C planner (1,750 queries + MuJoCo)"),
    "piper":   ("bench_piper_fenchel.py", "PiPER-L 6-axis sparse-checkpoint Fenchel screening (400 x 6)"),
    "orbital": ("bench_orbital_atcs.py",  "Quartullo Orbital ATCS residual-gated prefix LP (218 x 2)"),
    "ltv":     ("bench_affine_ltv.py",    "Affine LTV 1,152-cell Loewner suffix & eps-stopping sweep"),
    "persson": ("bench_persson_ldl.py",   "Persson Recursive-LDL 114-input box warm-ADMM + Rump (requires libpersson)"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only",
        type=str,
        default="hover,go2,piper,orbital,ltv,persson",
        help="Comma-separated subset of benchmarks: " + ",".join(BENCHMARKS),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "build" / "benchmark_results",
        help="Output directory for JSON results (defaults to build/benchmark_results to keep reference JSONs intact).",
    )
    ap.add_argument(
        "--overwrite-ref",
        action="store_true",
        help="Write directly to certificates/results/ (overwriting archived Apple M5 reference JSONs).",
    )
    args = ap.parse_args()

    selected = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in selected if s not in BENCHMARKS]
    if unknown:
        raise SystemExit(f"Unknown benchmark key(s): {unknown}. Choose from: {list(BENCHMARKS)}")

    out_dir = (REPO_ROOT / "certificates" / "results") if args.overwrite_ref else args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PACES_RESULTS_DIR": str(out_dir),
    })

    print(f"Building C99 certificate kernels...")
    subprocess.run([sys.executable, "-m", "certificates.kernels.build_kernels"], cwd=str(REPO_ROOT), env=env, check=True)

    t0_all = time.perf_counter()
    for key in selected:
        script, desc = BENCHMARKS[key]
        print(f"\n{'=' * 72}\n[{key}] {desc}\n{'=' * 72}")
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-B", str(HERE / script)], cwd=str(REPO_ROOT), env=env, check=True)
        print(f"[{key}] Completed in {time.perf_counter() - t0:.2f} s")

    print(f"\nAll {len(selected)} benchmark(s) finished in {time.perf_counter() - t0_all:.2f} s.")
    print(f"JSON results written to: {out_dir}")


if __name__ == "__main__":
    main()

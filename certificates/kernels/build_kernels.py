"""Cross-platform CLI to compile all PACES C99 certificate kernels (and optional Persson LDL)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from .loader import BUILD_DIR, KERNEL_SPECS, REPO_ROOT, build_all_kernels, detect_compiler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="Force recompilation of all C99 kernels.")
    ap.add_argument("--clean", action="store_true", help="Remove build/kernels before building.")
    ap.add_argument("--with-persson", action="store_true",
                    help="Also build the pinned upstream Persson Recursive-LDL C++ shared library.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print exact compiler commands.")
    args = ap.parse_args()

    if args.clean and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
        print(f"Cleaned {BUILD_DIR}")

    cc = detect_compiler()
    print(f"Platform: {sys.platform} | Compiler: {cc}")
    built = build_all_kernels(force=args.force, verbose=args.verbose)
    for name, path in built.items():
        tag = "strict IEEE-754" if KERNEL_SPECS[name].strict_fp else "standard -O3"
        print(f"  [OK] {name:20s} ({tag}) -> {path.relative_to(REPO_ROOT)}")

    if args.with_persson:
        print("\nBuilding pinned upstream Persson Recursive-LDL library...")
        subprocess.run(
            [sys.executable, "-m", "experiments.persson_ldl.native.build"],
            cwd=str(REPO_ROOT),
            check=True,
        )


if __name__ == "__main__":
    main()

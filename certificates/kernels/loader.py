"""Cross-platform builder and ctypes loader for PACES C99 certificate kernels.

Supports macOS (arm64 / x86_64, .dylib) and Linux (x86_64 / ARM64, .so).
Strict IEEE-754 binary64 kernels (hover_rump_cert, piper_fenchel_cert) are
compiled with `-O3 -fno-fast-math -ffp-contract=off -frounding-math` so that
Rump/Higham rounding bounds and runtime FE_TONEAREST checks remain valid across
compilers and architectures.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

KERNELS_DIR = Path(__file__).resolve().parent
REPO_ROOT = KERNELS_DIR.parents[1]
BUILD_DIR = REPO_ROOT / "build" / "kernels"


@dataclass(frozen=True)
class KernelSpec:
    name: str
    source: str
    strict_fp: bool
    description: str


KERNEL_SPECS: Dict[str, KernelSpec] = {
    "hover_rump_cert": KernelSpec(
        name="hover_rump_cert",
        source="hover_rump_cert.c",
        strict_fp=True,
        description="Concave Rump box-dual enclosure kernel (Prop. 5b, strict FE_TONEAREST)",
    ),
    "persson_witness": KernelSpec(
        name="persson_witness",
        source="persson_witness.c",
        strict_fp=False,
        description="Shared-Riccati state+input box warm-ADMM dual witness engine",
    ),
    "piper_fenchel_cert": KernelSpec(
        name="piper_fenchel_cert",
        source="piper_fenchel_cert.c",
        strict_fp=True,
        description="Sparse-checkpoint 6-axis Fenchel dual kernel (strict binary64)",
    ),
    "go2_exact_rational": KernelSpec(
        name="go2_exact_rational",
        source="go2_exact_rational.c",
        strict_fp=False,
        description="Exact __int128 rational Go2 prefix screening kernel",
    ),
}

_LOADED: Dict[str, ct.CDLL] = {}


def shared_lib_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform.startswith("linux"):
        return ".so"
    raise RuntimeError(f"Unsupported platform '{sys.platform}'; supported platforms are macOS and Linux.")


def detect_compiler() -> str:
    env_cc = os.environ.get("CC")
    if env_cc:
        resolved = shutil.which(env_cc) or (env_cc if Path(env_cc).exists() else None)
        if resolved:
            return resolved
        raise RuntimeError(f"CC='{env_cc}' not found on PATH.")
    candidates = ("clang", "cc", "gcc") if sys.platform == "darwin" else ("gcc", "cc", "clang")
    for cand in candidates:
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No C99 compiler found (tried clang, gcc, cc). Set CC or install a C toolchain.")


def compile_flags(strict_fp: bool) -> Tuple[str, ...]:
    base = ["-std=c99", "-O3"]
    if strict_fp:
        base += ["-fno-fast-math", "-ffp-contract=off", "-frounding-math"]
    if sys.platform == "darwin":
        base += ["-dynamiclib"]
    elif sys.platform.startswith("linux"):
        base += ["-shared", "-fPIC"]
    else:
        raise RuntimeError(f"Unsupported platform '{sys.platform}'.")
    return tuple(base)


def kernel_lib_path(name: str, build_dir: Path = BUILD_DIR) -> Path:
    if name not in KERNEL_SPECS:
        raise KeyError(f"Unknown kernel '{name}'. Available: {sorted(KERNEL_SPECS)}")
    return build_dir / f"lib{name}{shared_lib_ext()}"


def _stamp_path(lib_path: Path) -> Path:
    return lib_path.with_suffix(lib_path.suffix + ".sha256")


def _expected_stamp(src_path: Path, cc: str, flags: Tuple[str, ...]) -> str:
    h = hashlib.sha256()
    h.update(src_path.read_bytes())
    h.update(f"\0{sys.platform}\0{cc}\0{' '.join(flags)}".encode("utf-8"))
    return h.hexdigest()


def build_kernel(name: str, force: bool = False, build_dir: Path = BUILD_DIR, verbose: bool = False) -> Path:
    spec = KERNEL_SPECS[name]
    src_path = KERNELS_DIR / spec.source
    if not src_path.exists():
        raise FileNotFoundError(f"Missing kernel source: {src_path}")

    cc = detect_compiler()
    flags = compile_flags(spec.strict_fp)
    build_dir.mkdir(parents=True, exist_ok=True)
    lib_path = kernel_lib_path(name, build_dir=build_dir)
    stamp = _stamp_path(lib_path)
    expected = _expected_stamp(src_path, cc, flags)

    if not force and lib_path.exists() and stamp.exists() and stamp.read_text().strip() == expected:
        return lib_path

    tmp_path = lib_path.with_suffix(lib_path.suffix + ".tmp")
    cmd = [cc, *flags, str(src_path), "-o", str(tmp_path), "-lm"]
    if verbose:
        print(f"[build] {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Failed to compile {spec.source} with {cc}:\n"
            f"Command: {' '.join(cmd)}\n"
            f"Stderr:\n{proc.stderr}"
        )
    tmp_path.replace(lib_path)
    stamp.write_text(expected + "\n", encoding="utf-8")
    return lib_path


def build_all_kernels(force: bool = False, build_dir: Path = BUILD_DIR, verbose: bool = False) -> Dict[str, Path]:
    return {name: build_kernel(name, force=force, build_dir=build_dir, verbose=verbose) for name in KERNEL_SPECS}


def load_kernel(name: str, rebuild: bool = False) -> ct.CDLL:
    if not rebuild and name in _LOADED:
        return _LOADED[name]
    lib_path = build_kernel(name, force=rebuild)
    lib = ct.CDLL(str(lib_path))
    _LOADED[name] = lib
    return lib

"""Run the native scheduler through the registered frozen and closed-loop PiPER benchmarks."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import experiments.piper_motion_tail as package
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import closed_loop, frozen


SOURCE_DIR = Path(__file__).resolve().parent


@contextmanager
def frozen_orders(rounds):
    if rounds < 1 or rounds % 6:
        raise ValueError("Choose a positive multiple of six frozen sweeps")
    with patch.object(frozen, "ORDERS", frozen.ORDERS * (rounds // 6)):
        yield


def source_hashes():
    paths = [SOURCE_DIR/name for name in ("confirm_native.py", "second.py", "kernel.c", "frozen.py", "closed_loop.py", "optimized.py")]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(paths))}


def active_calls(folder, mode):
    """Check the dispatch that served each native request after all timing has ended."""
    if mode == "frozen":
        records = (r for r in frozen.read_lines(folder/"calls.jsonl.gz") if r["method"] == "optimized")
    else:
        protocol = json.loads((folder/"protocol.json").read_text())
        records = (r.get("screening", {}) for e in protocol["schedule"] if e["method"] == "optimized"
                   for r in loop.load_log(folder/e["directory"]) if r["status"] != "busy")
    counts = Counter()
    for r in records:
        if r.get("native_dispatch") is not True:
            raise ValueError("Measured optimized request did not attest native dispatch")
        counts["native"] += 1
        counts["gate_open"] += bool(r.get("gate_open"))
    if not counts["native"]:
        raise ValueError("The campaign had no native calls")
    return dict(counts)


NUMERIC_MODE = "binary64, round-to-nearest ties-to-even, gradual underflow"
REQUIRED_FLAGS = {"-std=c11", "-O2", "-fPIC", "-fno-fast-math", "-ffp-contract=off"}


def numeric_mode():
    one = np.float64(1)
    odd = np.nextafter(one, np.inf)
    half_ulp = np.spacing(one) * .5
    smallest = np.array(1, dtype=np.uint64).view(np.float64)
    if (np.finfo(np.float64).nmant != 52 or np.add(one, half_ulp) != one
            or np.add(odd, half_ulp) != np.nextafter(odd, np.inf)
            or np.add(smallest, smallest).view(np.uint64) != 2):
        raise RuntimeError("Unsupported floating-point mode on the benchmark thread")
    return NUMERIC_MODE


def check_build(build):
    if (not build["compiler"] or not build["compiler_version"] or not build["python"]
            or not build["binary"] or re.fullmatch(r"[a-f0-9]{64}", build["binary_sha256"]) is None
            or (set(build["flags"]) & {"-ffast-math", "-Ofast"})
            or not REQUIRED_FLAGS.issubset(build["flags"])
            or build["source_sha256"] != digest(SOURCE_DIR/"kernel.c")):
        raise ValueError("Native build provenance does not match the registered checker and flags")


def check_protocol(folder, mode):
    protocol = json.loads((folder/"protocol.json").read_text())
    info = protocol["native_benchmark"]
    check_build(info["build"])
    if (info["mode"] != mode or info["numeric_mode"] != NUMERIC_MODE
            or info["active_calls"] != active_calls(folder, mode)
            or info["sources"] != source_hashes()):
        raise ValueError("Native method identity, previously archived calls or source files differ")
    return info


def measure(folder, mode, cpu, rounds):
    from . import second

    build = second.require_native()
    check_build(build)
    numeric_mode()
    # The original benchmark imports its optimized module at call time. Substitute
    # only the package lookup, leaving first-generation callables inside second intact.
    target = SimpleNamespace(solve=second.solve_native)
    with patch.object(package, "optimized", target, create=True):
        if mode == "frozen":
            with frozen_orders(rounds):
                frozen.run(folder, cpu)
        else:
            closed_loop.measure(folder, cpu, rounds)
    path = folder/"protocol.json"
    protocol = json.loads(path.read_text())
    protocol["native_benchmark"] = dict(mode=mode, rounds=rounds, method="optimized",
        entry="experiments.piper_motion_tail.second.solve_native", build=build, sources=source_hashes(),
        numeric_mode=numeric_mode(),
        active_calls=active_calls(folder, mode))
    save_json(path, protocol)
    manifest = json.loads((folder/"sha256.json").read_text())
    manifest["protocol.json"] = digest(path)
    save_json(folder/"sha256.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("frozen", "closed-loop"):
        run = commands.add_parser(mode)
        run.add_argument("--cpu", type=int)
        run.add_argument("--rounds", type=int, default=12)
        run.add_argument("--out", type=Path, required=True)
        verify = commands.add_parser("verify-" + mode)
        verify.add_argument("--data", type=Path, required=True)
        if mode == "closed-loop":
            verify.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command.startswith("verify-"):
        mode = args.command.removeprefix("verify-")
        info = check_protocol(args.data, mode)
        if mode == "frozen":
            with frozen_orders(info["rounds"]):
                frozen.verify(args.data)
        else:
            result = closed_loop.verify(args.data)
            result["native_requests"] = info["active_calls"]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_json(args.out, result)
        return
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a fresh measurement directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        measure(stage, args.command, args.cpu, args.rounds)
        stage.rename(out)


if __name__ == "__main__":
    main()

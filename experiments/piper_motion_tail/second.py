"""Run the guarded binary64 PiPER checker using a standard C compiler and CPython."""
import argparse
from functools import lru_cache
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from experiments.piper_screening import gated
from experiments.piper_transfer import planner, screening
from . import optimized


SOURCE = Path(__file__).with_name("kernel.c")
FLAGS = ["-std=c11", "-O2", "-fPIC", "-fno-fast-math", "-ffp-contract=off"]
WEIGHTS = {k: np.tile(screening._W, k) for k in (4, 8)}
for weights in WEIGHTS.values():
    weights.setflags(write=False)


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _flags():
    flags = [*FLAGS, "-I"+sysconfig.get_path("include"), "-shared"]
    if sys.platform == "darwin":
        flags.extend(["-undefined", "dynamic_lookup"])
    return flags


def _location():
    cache = Path(os.environ.get("PIPER_KERNEL_CACHE", Path.home() / ".cache" / "paces-piper"))
    interpreter = sysconfig.get_config_var("SOABI")
    semantics = json.dumps([_digest(SOURCE), _flags(), interpreter, sys.platform, platform.machine()])
    return cache / sha256(semantics.encode()).hexdigest()[:32]


def build_native():
    folder = _location()
    if (folder / "build.json").exists():
        return require_native()
    folder.parent.mkdir(parents=True, exist_ok=True)
    # CC selects the executable. Its flags are fixed by the checker.
    compiler = [shutil.which(os.environ.get("CC", "cc"))]
    if not compiler[0]:
        raise RuntimeError("CC must name one C compiler executable with no additional options")
    options = _flags()
    name = "_kernel" + sysconfig.get_config_var("EXT_SUFFIX")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        build = Path(tmp) / "build"
        build.mkdir()
        binary = build / name
        subprocess.run([*compiler, *options, str(SOURCE), "-o", str(binary), "-lm"], check=True)
        provenance = dict(source_sha256=_digest(SOURCE), compiler=compiler,
                          compiler_version=subprocess.check_output([*compiler, "--version"], text=True).splitlines()[0],
                          flags=options, python=sys.version.split()[0], binary=name, binary_sha256=_digest(binary))
        (build / "build.json").write_text(json.dumps(provenance, indent=2)+"\n")
        try:
            build.rename(folder)
        except OSError:
            if not (folder / "build.json").is_file():
                raise
    return require_native()


@lru_cache(maxsize=1)
def _load():
    folder = _location()
    if not (folder / "build.json").is_file():
        raise RuntimeError("Run python -m experiments.piper_motion_tail.second --build-native first")
    info = json.loads((folder / "build.json").read_text())
    binary = folder / info["binary"]
    if (info["source_sha256"] != _digest(SOURCE) or info["binary_sha256"] != _digest(binary)
            or info["flags"] != _flags() or info["binary"] != "_kernel" + sysconfig.get_config_var("EXT_SUFFIX")):
        raise RuntimeError("PiPER native checker differs from its build manifest")
    spec = importlib.util.spec_from_file_location("_kernel", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, info


def require_native():
    native, info = _load()
    if not native.ordinary():
        raise RuntimeError("Expected binary64 round-to-nearest with gradual underflow")
    return dict(info, numeric_mode="binary64 round-to-nearest with gradual underflow")


def _constants_match():
    return ((planner.JOINTS, planner.POSITION_WEIGHT, planner.VELOCITY_WEIGHT, planner.TORQUE_WEIGHT,
             planner.TERMINAL_POSITION_WEIGHT, planner.TERMINAL_VELOCITY_WEIGHT, planner.TIME_PRICE)
            == (6, 80., 0.45, 0.003, 10., 0.06, 0.02)
            and screening._STATE_ERR == 2.**-27 and screening._TORQUE_ERR == 2.**-42
            and screening._GAMMA == 2.**-40 and screening._PAD == 2.**-970)


def _floor(native, k, base, sensitivity, ref):
    e = (base[:k] - ref[:k]).ravel()
    s = sensitivity[:k, :, :6*(k-1)].reshape(12*k, -1)
    try:
        y = screening._proposal(e, s, WEIGHTS[k])
    except (FloatingPointError, np.linalg.LinAlgError):
        return 0.0
    return native.prefix(k, e, s, y)


def _screen(native, horizons, args, gate_ns):
    base, sensitivity, ref, bias, joint, torque, dt = args
    start = perf_counter_ns()
    times = optimized._time_floors(horizons, dt, planner.TIME_PRICE)
    estimates = {}
    floors = {}
    supported = None
    candidates = []
    best = controls = upper = stop = lower_at_stop = upper_at_stop = None
    certificate_ns = gate_ns + perf_counter_ns() - start
    for n, time in zip(horizons, times, strict=True):
        if best is not None and supported is not False:
            start = perf_counter_ns()
            lower = time
            if lower <= best.objective:
                k = 4 if n < 8 else 8
                if k not in estimates:
                    estimates[k] = native.estimate(k, base, ref)
                request_prefix = lower + dt * estimates[k] >= best.objective
            else:
                request_prefix = False
            if request_prefix or lower > best.objective:
                if supported is None:
                    supported = native.supported(base, sensitivity, ref, bias, torque, dt)
                if supported and request_prefix:
                    if k not in floors:
                        floors[k] = _floor(native, k, base, sensitivity, ref)
                    combined = (lower + dt * floors[k]) * (1. - screening._GAMMA) - screening._PAD
                    lower = max(lower, float(np.nextafter(combined, -np.inf)))
                if supported and lower > best.objective:
                    if upper is None:
                        upper = native.upper(best.horizon, dt, best.objective, controls, base,
                                             sensitivity, ref, bias, joint, torque)
                    if lower > upper:
                        stop, lower_at_stop, upper_at_stop = int(n), lower, upper
            certificate_ns += perf_counter_ns() - start
            if stop is not None:
                break
        candidate, commands = planner._solve_horizon(n, *args)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, controls, upper = candidate, commands, None
    plan = planner.Plan(best.horizon, best.objective, controls, tuple(candidates))
    return plan, dict(solved=len(candidates), certificate_ns=certificate_ns, stop_before=stop,
                      upper_at_stop=upper_at_stop, lower_at_stop=lower_at_stop, gate_open=True,
                      gate_ns=gate_ns, native_dispatch=True)


def solve_native(inputs):
    """Use the built kernel, falling back to full enumeration outside its numerical scope."""
    start = perf_counter_ns()
    native = _load()[0]
    grid = inputs.get("horizons", planner.HORIZONS)
    native_dispatch = False
    gate_open = False
    if (isinstance(grid, (tuple, list)) and tuple(grid) == tuple(range(4, 13))
            and isinstance(inputs["dt"], (float, np.float64)) and _constants_match()):
        try:
            ratio = native.effort(inputs["mass"], inputs["q_ref"], inputs["dq_ref"], inputs["dt"])
            native_dispatch = True
            gate_open = 0 <= ratio <= gated.THRESHOLD
        except (TypeError, ValueError, BufferError):
            pass
    gate_ns = perf_counter_ns() - start
    if gate_open:
        return _screen(native, *screening._prepare(**inputs), gate_ns)
    plan = planner.scan(**inputs)
    return plan, dict(solved=len(plan.candidates), certificate_ns=gate_ns, gate_ns=gate_ns,
                      stop_before=None, upper_at_stop=None, lower_at_stop=None,
                      gate_open=False, native_dispatch=native_dispatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-native", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(build_native(), indent=2))

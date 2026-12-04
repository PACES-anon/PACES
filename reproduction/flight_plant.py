"""Optional forward step for the pinned motor-bounded HOP flight benchmark.

The original NumPy tanh motor map and four-by-four mixer feed a scalar C body
dynamics kernel. Dynamics are only substituted when the source, dt and actuator
parameters match the validated plant. The original callable handles an
unavailable compiler, a strided input or a guard boundary.
"""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import warnings

import numpy as np


SYSTEMS_SHA256 = "300037af8cefede1699101232e204366ec41221ac74056f26753a49ee00aea52"
DT = .05
MID = 9.81 / 4.


def _prepare(directory):
    if sys.platform not in ("darwin", "linux"):
        return None
    source = Path(__file__).with_suffix(".c")
    compiler = shlex.split(os.environ.get("CC") or "cc")
    flags = ["-O3", "-std=c11", "-fPIC", "-ffp-contract=off", "-I", sysconfig.get_paths()["include"],
             "-I", np.get_include()]
    flags += ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    signature = repr((platform.machine(), np.__version__, compiler, flags, suffix)).encode()
    key = sha256(source.read_bytes() + signature).hexdigest()[:20]
    path = Path(directory).resolve() / ("flight_" + key + suffix)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with TemporaryDirectory(dir=path.parent) as scratch:
                temporary = Path(scratch) / path.name
                subprocess.run([*compiler, *flags, str(source), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(path)
        spec = importlib.util.spec_from_file_location("_paces_flight", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.step
    except (ImportError, OSError, subprocess.CalledProcessError) as exc:
        warnings.warn(f"Compiled quadrotor plant unavailable: {getattr(exc, 'stderr', None) or exc}",
                      RuntimeWarning, stacklevel=2)
        return None


def make_bounded_flight_plant(hop, directory, *, dt, mixer, motor_mid):
    """Return F(state, raw_motor_command); F.backend names the chosen implementation."""
    source = Path(hop).resolve() / "systems.py"
    if sha256(source.read_bytes()).hexdigest() != SYSTEMS_SHA256:
        raise ValueError("The quadrotor must use the pinned HOP systems.py")
    arm = .20 / np.sqrt(2.)
    expected = np.array([[1, 1, 1, 1], [arm, arm, -arm, -arm],
                         [-arm, arm, arm, -arm], [.016, -.016, .016, -.016]])
    if dt != DT or motor_mid != MID or not np.array_equal(mixer, expected):
        raise ValueError("The flight kernel requires the bounded benchmark timestep and motor geometry")
    spec = importlib.util.spec_from_file_location("_paces_reference_systems", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    original = reference.make_quadrotor(dt=dt)[0]
    kernel = _prepare(directory)

    def step(x, q):
        wrench = expected @ (motor_mid * (1 + np.tanh(q)))
        if kernel is not None:
            value = kernel(np.asarray(x, dtype=float), wrench, dt)
            if value is not None:
                return value
        return original(x, wrench)

    step.dt = dt
    step.backend = "compiled" if kernel is not None else "numpy"
    return step

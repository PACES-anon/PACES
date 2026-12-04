"""Synthetic endpoint qualification for the independent CUDA lower probe.

This module performs no device work on import. The acquisition owner supplies
its initialized driver, original CPU reference and compiled admission guard.
All returned clocks are diagnostic and must not enter timing summaries.
"""
import ctypes as ct
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.hover_p95.kernel_probe import interval_inputs
from experiments.strict_latency.interval_bounds import _pointer
from .lower_transport import LowerTransport


def cases():
    """Registered CPU edge corpus plus explicit capacity/weight guard corners."""
    original = list(interval_inputs())
    result = [(label, model, witness) for label, model, witness, _ in original]
    _, model, witness, _ = original[0]
    for field in ("A", "B", "d", "x0", "goal", "umin", "umax"):
        for label, value in (("large_finite", 2.**600), ("guard_edge", 2.**128),
                             ("outside_guard", np.nextafter(2.**128, np.inf))):
            changed = np.array(getattr(model, field), copy=True)
            changed.flat[0] = -value if field == "umin" else value
            result.append((field + "_" + label, replace(model, **{field: changed}), witness))
    for field in ("q", "r", "qf"):
        for label, value in (("lower", 2.**-20), ("below_lower", np.nextafter(2.**-20, 0.)),
                             ("upper", 2.**20), ("above_upper", np.nextafter(2.**20, np.inf))):
            result.append((field + "_" + label,
                replace(model, **{field: np.full_like(getattr(model, field), value)}), witness))
    for h in (1, 2, 29, 30, 35, 40, 45, 50, 55, 60, 64, 65, 255, 256, 257):
        def resize(a):
            return np.resize(a, (h, *a.shape[1:]))
        result.append(("horizon_" + str(h), replace(model,
            A=resize(model.A), B=resize(model.B), d=resize(model.d)), resize(witness)))
    for label, value in (("nan", np.nan), ("inf", np.inf), ("minus_inf", -np.inf),
                         ("guard_edge", 2.**128), ("outside_guard", np.nextafter(2.**128, np.inf))):
        changed = witness.copy()
        changed.flat[0] = value
        result.append(("witness_" + label, model, changed))
    for sign in (-1., 1.):
        h, edge = 256, 2.**128
        changed = replace(model, A=np.full((h,12,12), sign*edge),
            B=np.full((h,12,4), -sign*edge), d=np.full((h,12), edge),
            x0=np.full(12, -edge), goal=np.full(12, edge), q=np.full(12, 2.**-20),
            qf=np.full(12, 2.**-20), r=np.full(4, 2.**-20),
            umin=np.full(4, -edge), umax=np.full(4, edge), price=edge)
        result.append(("admitted_corner_" + str(sign), changed, np.full((h,12), sign*edge)))
    return result


def _environment(scalar, generated):
    source = Path(__file__).parents[1] / "agx_arm_cert_20261122" / "probe_environment.c"
    output = generated / ("environment.dylib" if sys.platform == "darwin" else "environment.so")
    generated.mkdir(parents=True, exist_ok=True)
    flags = ["-O2", "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    subprocess.run([scalar.metadata["compiler"], *flags, str(source), "-lm", "-o", str(output)],
                   check=True, capture_output=True, text=True)
    library = ct.CDLL(str(output))
    for name in ("probe_get_round", "probe_upward", "probe_downward", "probe_towardzero"):
        getattr(library, name).argtypes = []
        getattr(library, name).restype = ct.c_int
    library.probe_restore_round.argtypes = [ct.c_int]
    library.probe_restore_round.restype = ct.c_int
    library.probe_get_fpcr.argtypes = []
    library.probe_get_fpcr.restype = ct.c_uint64
    library.probe_set_fpcr.argtypes = [ct.c_uint64]
    library.probe_set_fpcr.restype = None
    return library, {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                     "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                     "flags": flags}


def run(driver, functions, scalar, paired, native_library, generated):
    """Reject the candidate on any endpoint/status/path mismatch before timing."""
    generated = Path(generated)
    generated.mkdir(parents=True, exist_ok=True)
    transport = LowerTransport(driver, functions, scalar,
        native_library.paces_restore_lower_supported, paired.function)
    environment, environment_metadata = _environment(scalar, generated)
    original_round = environment.probe_get_round()
    original_fpcr = environment.probe_get_fpcr()
    rows = []

    def compare(label, model, witness, horizons=None, expected_fallback=False):
        bound = scalar.bind(model)
        witness = np.ascontiguousarray(witness, dtype=np.float64)
        horizons = [len(witness)] if horizons is None else horizons
        transport.begin_request(label)
        try:
            for index, h in enumerate(horizons):
                output = (ct.c_double * 2)()
                args = (h, *bound._fixed_args, _pointer(witness), output)
                reference_status = paired.function(*args)
                reference_hex = bytes(output).hex()
                admitted = bool(native_library.paces_restore_lower_supported(*args))
                # Repeated same-request calls deliberately validate device
                # residency and witness-only transfers as well as full copy.
                actual = transport.evaluate(bound, witness, h, resident=True)
                expected_path = "cuda" if admitted and bound._cap <= transport.max_h else "original_cpu_fallback"
                if (actual["status"] != reference_status or actual["endpoints_hex"] != reference_hex
                        or actual["path"] != expected_path):
                    raise AssertionError(dict(case=label, index=index, h=h, admitted=admitted,
                        reference_status=reference_status, reference_hex=reference_hex, actual=actual))
                if expected_fallback and (admitted or reference_status != 1):
                    raise AssertionError(("Unsupported environment was admitted", label, actual))
                if label.startswith("admitted_corner") and (not admitted or reference_status):
                    raise AssertionError(("Finite guard corner was not usable", label, actual))
                if expected_path == "cuda" and actual["model_uploaded"] != (index == 0):
                    raise AssertionError(("Request-local model residency incorrect", label, index, actual))
                rows.append(dict(case=label, index=index, horizon=h, model_h=bound._cap,
                    admitted=admitted, path=actual["path"], status=reference_status,
                    endpoints_hex=reference_hex, candidate_endpoints_hex=actual["endpoints_hex"],
                    model_uploaded=actual["model_uploaded"], match=True))
        finally:
            transport.end_request()

    corpus = cases()
    for label, model, witness in corpus:
        compare(label, model, witness)
    # Vary h in both directions while retaining the full model stride. Repeat
    # calls with a second descriptor to expose forbidden cross-request reuse.
    _, model, witness = corpus[0]
    horizons = sorted({1, min(2, model.cap), min(29, model.cap), model.cap})
    compare("resident_variable_prefix", model, witness, horizons + horizons[::-1])
    compare("new_request_same_descriptor", model, witness, [model.cap, 1])
    changed = witness.copy()
    changed.flat[0] = np.nextafter(changed.flat[0], np.inf)
    compare("new_request_changed_witness", model, changed, [model.cap, 1])
    try:
        for mode in ("upward", "downward", "towardzero", "flush_to_zero"):
            try:
                if mode == "flush_to_zero":
                    environment.probe_set_fpcr(original_fpcr | (1 << 24))
                elif getattr(environment, "probe_" + mode)() != 0:
                    raise RuntimeError("Could not set diagnostic floating-point environment")
                compare("environment_" + mode, model, witness, expected_fallback=True)
            finally:
                environment.probe_set_fpcr(original_fpcr)
                if environment.probe_restore_round(original_round) != 0:
                    raise RuntimeError("Could not restore floating-point rounding mode")
    finally:
        environment.probe_set_fpcr(original_fpcr)
        if environment.probe_restore_round(original_round) != 0:
            raise RuntimeError("Could not restore floating-point environment")
    if (environment.probe_get_round() != original_round or environment.probe_get_fpcr() != original_fpcr
            or not scalar.library.paces_interval_environment()):
        raise AssertionError("Floating-point environment was not restored")
    if not rows or not any(row["path"] == "cuda" for row in rows):
        raise AssertionError("Qualification exercised no CUDA path")
    return dict(passed=True, role="diagnostic CUDA synthetic endpoint qualification only",
        cases=rows, case_count=len(corpus), evaluation_count=len(rows),
        cuda_evaluations=sum(row["path"] == "cuda" for row in rows),
        fallback_evaluations=sum(row["path"] != "cuda" for row in rows),
        environment_restored=True, environment=environment_metadata,
        transport=transport.metadata,
        qualification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        timing_scope="No qualification timing is used in performance summaries")

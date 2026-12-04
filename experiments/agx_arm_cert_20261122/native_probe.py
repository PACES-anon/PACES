"""Independent endpoint gate, including every call from 144 frozen requests.

Diagnostic timings are never pooled into a formal campaign. Production source
hashes, original input bytes and full endpoint signatures are bound here before
the four-arm measurement is allowed to start.
"""
import argparse
from collections import Counter
import ctypes as ct
from dataclasses import replace
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import numpy as np

from experiments.hover_p95.kernel_probe import interval_inputs
from experiments.strict_latency.interval_bounds import IntervalBounds, FIELDS, _pointer
from experiments.strict_runtime.certificate import PairedBounds
from experiments.onboard_three_arm import replay as baseline
from experiments.onboard_hover_replay import runtime
from . import kernels, replay


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def native_case(reference, function, supported, label, model, values, kind="upper"):
    bound = reference.bind(model)
    values = np.ascontiguousarray(values, dtype=np.float64)
    args = (len(values), *bound._fixed_args, _pointer(values))
    original_out, candidate_out = (ct.c_double * 2)(), (ct.c_double * 2)()
    old_status = getattr(reference.library, "paces_interval_" + kind)(*args, original_out)
    new_status = function(*args, candidate_out)
    a, b = bytes(original_out), bytes(candidate_out)
    if old_status != new_status or a != b:
        raise AssertionError((label, old_status, new_status, a.hex(), b.hex()))
    return {"case": label, "kind": kind, "horizon": len(values),
            "status": old_status, "endpoints_hex": a.hex(),
            "candidate_endpoints_hex": b.hex(),
            "admitted": bool(supported(*args, candidate_out)) if supported else None,
            "match": True}


def synthetic(generated):
    reference = IntervalBounds(generated / "original", variant="neighbors")
    library, function, metadata = kernels.compile_upper(reference, generated / "candidate")
    supported = library.paces_arm_upper_supported
    supported.argtypes, supported.restype = function.argtypes, ct.c_int
    cases = list(interval_inputs())
    rows = [native_case(reference, function, supported, label, model, controls)
            for label, model, _, controls in cases]
    _, model, witness, controls = cases[0]
    for label, index, value in (("nan_control", 0, np.nan),
                                ("positive_inf_control", 1, np.inf),
                                ("negative_inf_control", 2, -np.inf)):
        changed = controls.copy(); changed.flat[index] = value
        rows.append(native_case(reference, function, supported, label, model, changed))
    for field in ("A", "B", "d", "x0", "goal"):
        for label, value in (("near_max", np.finfo(float).max),
                             ("large_finite", 2.**600)):
            changed = np.array(getattr(model, field), copy=True)
            changed.flat[0] = value
            changed_model = replace(model, **{field: changed})
            rows.append(native_case(reference, function, supported,
                                    field + "_" + label, changed_model, controls))
    for h in (1, 2, 29, 30, 35, 40, 45, 50, 55, 60, 64, 65, 256, 257):
        tiles = lambda a: np.resize(a, (h, *a.shape[1:]))
        changed_model = replace(model, A=tiles(model.A), B=tiles(model.B), d=tiles(model.d))
        rows.append(native_case(reference, function, supported, "horizon_" + str(h),
                                changed_model, tiles(controls)))
    for field in ("q", "r", "qf"):
        for label, value in (("lower", 2.**-20),
                             ("below_lower", np.nextafter(2.**-20, 0.)),
                             ("upper", 2.**20),
                             ("above_upper", np.nextafter(2.**20, np.inf))):
            changed = np.full_like(getattr(model, field), value)
            rows.append(native_case(reference, function, supported,
                                    "guard_" + field + "_" + label,
                                    replace(model, **{field: changed}), controls))
    for sign in (1., -1.):
        h = 64
        edge = replace(model, A=np.full((h, 12, 12), sign * 2.),
                       B=np.full((h, 12, 4), 2.**20), d=np.full((h, 12), 2.**20),
                       x0=np.full(12, 2.**20), goal=np.full(12, -2.**20),
                       q=np.full(12, 2.**20), qf=np.full(12, 2.**20),
                       r=np.full(4, 2.**20), umin=np.full(4, -2.**20),
                       umax=np.full(4, 2.**20), price=2.**20)
        values = np.full((h, 4), 2.**20)
        row = native_case(reference, function, supported, "max_guard_" + str(sign), edge, values)
        if not row["admitted"] or row["status"] != 0:
            raise AssertionError(("Finite guard corner not usable", row))
        rows.append(row)
        outside = np.array(edge.A); outside[0, 0, 0] = sign * np.nextafter(2., np.inf)
        row = native_case(reference, function, supported, "outside_A_guard_" + str(sign),
                          replace(edge, A=outside), values)
        if row["admitted"]:
            raise AssertionError("A guard failed to reject outside value")
        rows.append(row)

    # Always restore the caller's exact floating-point environment.
    environment_source = Path(__file__).with_name("probe_environment.c")
    environment_library = generated / "environment.so"
    subprocess.run([reference.metadata["compiler"], "-O2", "-fPIC", "-shared",
                    str(environment_source), "-lm", "-o", str(environment_library)], check=True)
    env = ct.CDLL(str(environment_library))
    env.probe_get_round.argtypes, env.probe_get_round.restype = [], ct.c_int
    env.probe_restore_round.argtypes, env.probe_restore_round.restype = [ct.c_int], ct.c_int
    env.probe_get_fpcr.argtypes, env.probe_get_fpcr.restype = [], ct.c_uint64
    env.probe_set_fpcr.argtypes, env.probe_set_fpcr.restype = [ct.c_uint64], None
    original_round, original_fpcr = env.probe_get_round(), env.probe_get_fpcr()
    for mode in ("upward", "downward", "towardzero", "flush_to_zero"):
        try:
            if mode == "flush_to_zero":
                env.probe_set_fpcr(original_fpcr | (1 << 24))
            elif getattr(env, "probe_" + mode)() != 0:
                raise RuntimeError("Could not set diagnostic rounding mode")
            row = native_case(reference, function, supported, "environment_" + mode,
                              model, controls)
            if row["status"] != 1 or row["admitted"]:
                raise AssertionError(("Unsupported fenv not rejected", row))
            rows.append(row)
        finally:
            env.probe_set_fpcr(original_fpcr)
            if env.probe_restore_round(original_round) != 0:
                raise RuntimeError("Could not restore floating-point rounding")
    if env.probe_get_fpcr() != original_fpcr or env.probe_get_round() != original_round:
        raise AssertionError("Floating-point environment not restored")

    # Small alternating diagnostic probe, with all calls retained; no planner claim.
    timings = []
    for label, model, _, controls in cases[:3]:
        bound = reference.bind(model)
        out = (ct.c_double * 2)()
        args = (len(controls), *bound._fixed_args, _pointer(controls), out)
        functions = {"original": reference.library.paces_interval_upper, "arm": function}
        for repeat in range(12):
            for name in (("original", "arm") if repeat % 2 == 0 else ("arm", "original")):
                start = perf_counter_ns()
                for _ in range(20):
                    status = functions[name](*args)
                    if status != 0:
                        raise AssertionError("Diagnostic finite upper failed")
                timings.append({"case": label, "horizon": len(controls), "repeat": repeat,
                                "arm": name, "calls": 20, "total_ns": perf_counter_ns() - start})
    return {"passed": True, "metadata": metadata, "cases": rows,
            "microbenchmark_role": "Native-call diagnostics, not complete-request latency",
            "microbenchmark": timings, "environment_restored": True}


class EndpointWorker(baseline.Worker):
    def __init__(self, spec, config, generated, hop, runtimes, endpoint_out):
        self.arm = "arm_cert_paces"
        generated.mkdir(parents=True, exist_ok=False)
        self.log = (generated / "worker.log").open("w")
        env = os.environ.copy() | spec["env"]
        env.update(DISPATCH_WORKER_RUNTIMES=str(runtimes.resolve()),
                   PYTHONPATH=str(replay.ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                   PACES_AGX_VARIANT="arm_cert", PACES_ARM_ENDPOINT_AUDIT=str(endpoint_out.resolve()),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m",
            "experiments.agx_arm_cert_20261122.endpoint_worker"], cwd=replay.ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        try:
            self.metadata = self.call({"action": "initialize", "mode": "paces", "config": config,
                                      "generated": str(generated.resolve()), "hop": str(hop.resolve())})
        except BaseException:
            self.close()
            raise


def run(args):
    from experiments.certificate_closed_loop.audit import decision_hash
    if (platform.machine() != "aarch64" or platform.system() != "Linux"
            or os.sched_getaffinity(0) != {4} or not gc.isenabled()):
        raise ValueError("Native AGX ARM64 CPU 4, ordinary GC required")
    if args.generated.exists() or args.out.exists():
        raise FileExistsError("Use fresh preflight paths")
    args.generated.mkdir(parents=True)
    before_gc = (gc.isenabled(), gc.get_threshold())
    sources = replay.source_manifest()
    native = synthetic(args.generated / "synthetic")
    if native["metadata"]["compiled_lanes"] != 2:
        raise AssertionError("ARM two-lane path was not compiled")
    samples, historical, hashes = baseline.archive()
    provenance = runtime.runtime_provenance(args.runtimes)
    endpoint_out = args.generated / "actual-endpoints.json"
    client = EndpointWorker(provenance["specification"]["current"], historical["provenance"]["config"],
                            args.generated / "worker", args.hop, args.runtimes, endpoint_out)
    records = []
    try:
        for i, sample in enumerate(samples):
            response = client.request(sample)
            record = response["record"]
            records.append({"fixture": i, "input_sha256": sample["input_sha256"],
                            "decision_sha256": decision_hash(record), "T": record.get("T")})
            if (i + 1) % 24 == 0:
                print(f"Shadow endpoint audit {i + 1}/144", flush=True)
    finally:
        closed = client.close()
    actual = json.loads(endpoint_out.read_text())
    if not actual["passed"] or len(records) != 144 or not all(actual["counts"].get(k, 0) > 0
                                                            for k in ("lower", "upper", "floor")):
        raise AssertionError("Incomplete real-input certificate audit")
    if before_gc != (gc.isenabled(), gc.get_threshold()) or sources != replay.source_manifest():
        raise AssertionError("Source or GC policy changed during preflight")
    result = {"passed": True, "variant": "arm_cert", "role": "diagnostic_endpoint_preflight",
              "source_manifest": sources, "records": len(records), "native_neon_lanes": 2,
              "endpoint_count": len(actual["calls"]), "input_hashes": hashes,
              "synthetic": native, "real_inputs": records, "real_endpoints": actual,
              "worker_setup": client.metadata, "worker_closed": closed,
              "affinity": sorted(os.sched_getaffinity(0)), "gc": before_gc,
              "timing_scope": "All shadow and microbenchmark results are diagnostic only; never pooled with formal timing"}
    dump(args.out, result)
    print(json.dumps({"passed": True, "records": 144, "endpoint_counts": actual["counts"],
                      "synthetic_cases": len(native["cases"])}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "generated", "runtimes", "hop"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())

"""Independent lower endpoint gate, including every call from 144 frozen requests.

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
    """Native paired-lower differential cases, with original ARM upper gate retained."""
    from experiments.agx_arm_cert_20261122 import native_probe as upper_probe
    reference = IntervalBounds(generated / "original", variant="neighbors")
    paired = PairedBounds(reference, generated / "original-paired")
    library, function, metadata = kernels.compile_lower(paired, generated / "candidate")
    supported = library.paces_restore_lower_supported
    source_cases = list(interval_inputs())
    cases = [(label, model, witness) for label, model, witness, controls in source_cases]
    _, model, witness, controls = source_cases[0]
    for field in ("A", "B", "d", "x0", "goal", "umin", "umax"):
        for label, value in (("large_finite", 2.**600), ("guard_edge", 2.**128),
                             ("outside_guard", np.nextafter(2.**128, np.inf))):
            changed = np.array(getattr(model, field), copy=True)
            if field == "umin": value = -value
            changed.flat[0] = value
            cases.append((field + "_" + label, replace(model, **{field: changed}), witness))
    for field in ("q", "r", "qf"):
        for label, value in (("lower", 2.**-20), ("below_lower", np.nextafter(2.**-20, 0.)),
                             ("upper", 2.**20), ("above_upper", np.nextafter(2.**20, np.inf))):
            cases.append((field + "_" + label,
                          replace(model, **{field: np.full_like(getattr(model, field), value)}), witness))
    for h in (1, 2, 29, 30, 35, 40, 45, 50, 55, 60, 64, 65, 255, 256, 257):
        resize = lambda a: np.resize(a, (h, *a.shape[1:]))
        cases.append(("horizon_" + str(h), replace(model, A=resize(model.A), B=resize(model.B), d=resize(model.d)), resize(witness)))
    for label, value in (("nan", np.nan), ("inf", np.inf), ("minus_inf", -np.inf),
                         ("guard_edge", 2.**128), ("outside_guard", np.nextafter(2.**128, np.inf))):
        changed = witness.copy(); changed.flat[0] = value
        cases.append(("witness_" + label, model, changed))
    # Finite admitted corner: independently bounded lower coefficients do not recur in h.
    for sign in (-1., 1.):
        h=256; edge=2.**128
        changed = replace(model, A=np.full((h,12,12), sign*edge), B=np.full((h,12,4), -sign*edge),
            d=np.full((h,12), edge), x0=np.full(12, -edge), goal=np.full(12, edge),
            q=np.full(12, 2.**-20), qf=np.full(12, 2.**-20), r=np.full(4, 2.**-20),
            umin=np.full(4,-edge), umax=np.full(4,edge), price=edge)
        cases.append(("admitted_corner_" + str(sign), changed, np.full((h,12),sign*edge)))

    def compare(label, model, values):
        bound=reference.bind(model)
        values=np.ascontiguousarray(values,dtype=np.float64)
        args=(len(values),*bound._fixed_args,_pointer(values))
        old_out,new_out=(ct.c_double*2)(),(ct.c_double*2)()
        old_status=paired.function(*args,old_out); new_status=function(*args,new_out)
        if old_status!=new_status or bytes(old_out)!=bytes(new_out):
            raise AssertionError((label,old_status,new_status,bytes(old_out).hex(),bytes(new_out).hex()))
        admitted=bool(supported(*args,new_out))
        if label.startswith("admitted_corner") and (not admitted or new_status):
            raise AssertionError(("Finite guard corner was not usable",label,admitted,new_status))
        return dict(case=label,kind="lower",horizon=len(values),status=old_status,
                    endpoints_hex=bytes(old_out).hex(),candidate_endpoints_hex=bytes(new_out).hex(),
                    admitted=admitted,match=True)
    rows=[compare(*entry) for entry in cases]
    environment_source=upper_probe.Path(upper_probe.__file__).with_name("probe_environment.c")
    environment_library=generated/"environment.so"
    subprocess.run([reference.metadata["compiler"],"-O2","-fPIC","-shared",str(environment_source),
                    "-lm","-o",str(environment_library)],check=True)
    env=ct.CDLL(str(environment_library))
    env.probe_get_round.argtypes,env.probe_get_round.restype=[],ct.c_int
    env.probe_restore_round.argtypes,env.probe_restore_round.restype=[ct.c_int],ct.c_int
    env.probe_get_fpcr.argtypes,env.probe_get_fpcr.restype=[],ct.c_uint64
    env.probe_set_fpcr.argtypes,env.probe_set_fpcr.restype=[ct.c_uint64],None
    original_round,original_fpcr=env.probe_get_round(),env.probe_get_fpcr()
    for mode in ("upward","downward","towardzero","flush_to_zero"):
        try:
            if mode=="flush_to_zero": env.probe_set_fpcr(original_fpcr | (1<<24))
            elif getattr(env,"probe_"+mode)()!=0: raise RuntimeError("Failed to set diagnostic rounding mode")
            row=compare("environment_"+mode,model,witness)
            if row["status"]!=1 or row["admitted"]: raise AssertionError(row)
            rows.append(row)
        finally:
            env.probe_set_fpcr(original_fpcr)
            if env.probe_restore_round(original_round)!=0: raise RuntimeError("Could not restore fenv")
    if env.probe_get_fpcr()!=original_fpcr or env.probe_get_round()!=original_round:
        raise AssertionError("Fenv was not restored")
    timings=[]
    for label,model,witness,controls in source_cases[:3]:
        bound=reference.bind(model); out=(ct.c_double*2)()
        args=(len(witness),*bound._fixed_args,_pointer(witness),out)
        functions={"original":paired.function,"arm_lower":function}
        for repeat in range(12):
            for name in (("original","arm_lower") if repeat%2==0 else ("arm_lower","original")):
                start=perf_counter_ns()
                for _ in range(20):
                    if functions[name](*args)!=0: raise AssertionError("Diagnostic lower failed")
                timings.append(dict(case=label,horizon=len(witness),repeat=repeat,arm=name,calls=20,total_ns=perf_counter_ns()-start))
    upper=upper_probe.synthetic(generated/"accepted-upper")
    return dict(passed=True,metadata=metadata,cases=rows,accepted_upper=upper,
                microbenchmark_role="Native-call diagnostic only; excluded from formal request latency",
                microbenchmark=timings,environment_restored=True)


class EndpointWorker(baseline.Worker):
    def __init__(self, spec, config, generated, hop, runtimes, endpoint_out):
        self.arm = "restore_paces"
        generated.mkdir(parents=True, exist_ok=False)
        self.log = (generated / "worker.log").open("w")
        env = os.environ.copy() | spec["env"]
        env.update(DISPATCH_WORKER_RUNTIMES=str(runtimes.resolve()),
                   PYTHONPATH=str(replay.ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                   PACES_AGX_VARIANT="restore_p95", PACES_RESTORE_ENDPOINT_AUDIT=str(endpoint_out.resolve()),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m",
            "experiments.agx_restore_p95_20261122.endpoint_worker"], cwd=replay.ROOT, env=env,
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
    result = {"passed": True, "variant": "restore_p95", "role": "diagnostic_endpoint_preflight",
              "source_manifest": sources, "records": len(records), "native_neon_lanes": 2,
              "endpoint_count": len(actual["calls"]), "input_hashes": hashes,
              "optimization_checks_passed": bool(native["passed"] and native["environment_restored"]
                  and all(row["match"] for row in native["cases"])
                  and actual["passed"] and actual["counts"].get("lower", 0) > 0
                  and all(row["match"] for row in actual["calls"])),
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

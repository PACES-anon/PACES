"""AGX history-restored follow-up; all 775 accepted predecessor sources are immutable."""
import argparse
from collections import Counter, defaultdict
import csv
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from experiments.onboard_three_arm import replay as baseline
from experiments.agx_arm_cert_20261122 import replay as predecessor

ROOT, REFERENCE = baseline.ROOT, baseline.REFERENCE
HERE = Path(__file__).resolve().parent
ARMS = ("full", "arm_cert_paces", "restore_paces", "fixed_refined")
ARM_VARIANTS = {"full": "reference", "arm_cert_paces": "arm_cert",
                "restore_paces": "restore_p95", "fixed_refined": "reference"}
PASSES = 8
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
VARIANTS = ("restore_p95",)
BASELINE_SOURCES_SHA256 = "88d462fdd358a216d04c4c42279f91bbd0ad7e76d67ca5ac982c6d8a27cc82f3"
read, write, digest, value_hash = baseline.read, baseline.write, baseline.digest, baseline.value_hash


def source_manifest():
    from . import kernels
    frozen = predecessor.source_manifest()
    if len(frozen) != 775 or value_hash(frozen) != BASELINE_SOURCES_SHA256:
        raise ValueError("Accepted ARM 775-source closure changed")
    for name in ("replay.py", "worker.py", "kernels.py",
                 "native_probe.py", "test_replay.py", "PROTOCOL.md"):
        if not (HERE / name).is_file():
            raise ValueError("Missing registered restored-request source: " + name)
    additions = kernels.source_manifest()
    paths = ([p for p in HERE.glob("*.py") if p.name != "report.py"]
             + list(HERE.glob("*.c")) + [HERE / "PROTOCOL.md"])
    for path in paths:
        additions[str(path.relative_to(ROOT))] = digest(path)
    if any(k in frozen and frozen[k] != v for k, v in additions.items()):
        raise ValueError("Restored-request adapter altered a frozen source")
    return dict(sorted((frozen | additions).items()))


def validate_preflight(record, sources):
    """Reject skipped, stale, foreign-source or non-ARM endpoint qualification."""
    if (record.get("passed") is not True
            or record.get("variant") != "restore_p95"
            or record.get("role") != "diagnostic_endpoint_preflight"
            or record.get("source_manifest") != sources
            or type(record.get("records")) is not int or record["records"] != 144
            or type(record.get("native_neon_lanes")) is not int
            or record["native_neon_lanes"] != 2
            or type(record.get("endpoint_count")) is not int
            or record["endpoint_count"] <= 0
            or record.get("optimization_checks_passed") is not True):
        raise ValueError("Restored-request endpoint/optimization preflight is incomplete or source binding differs")


def fixture_indices(samples, smoke=False):
    if not smoke:
        return list(range(len(samples)))
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[(sample["previous_controls"] is None, sample["cycle"])].append(i)
    if len(groups) != 3:
        raise ValueError("Smoke expects the frozen first/cycle-7/cycle-19 strata")
    selected = sorted(i for values in groups.values() for i in values[:3])
    if len(selected) != 9:
        raise ValueError("Incomplete smoke strata")
    return selected


def schedule(indices=None, smoke=False):
    indices = list(range(144)) if indices is None else list(indices)
    for p in range(1 if smoke else PASSES):
        for i in (indices if p % 2 == 0 else reversed(indices)):
            row = WILLIAMS[(p + i) % 4]
            yield p, i, tuple(ARMS[j] for j in row)


def policy(variant, smoke=False):
    if variant not in VARIANTS:
        raise ValueError("Unregistered optimization variant")
    return baseline.policy() | {
        "arms": list(ARMS), "passes": 1 if smoke else PASSES,
        "fixtures": 9 if smoke else 144, "unique_input_hashes": None if smoke else 120,
        "smoke": bool(smoke), "variant": variant,
        "schedule": "Four-row Williams design repeated twice; per fixture each arm occupies each position twice and each directed neighboring pair occurs twice; alternate ascending/descending fixtures",
        "smoke_schedule": "One pass, first three records from each of first/cycle-7/cycle-19 strata; diagnostic only, never pooled with formal timing",
        "first_per_pass": 3 if smoke else 48,
        "later_history_restored_per_pass": 6 if smoke else 96,
        "optimization_scope": "PACES-only complete two-lane lower cost on accepted proposal plus ARM upper; original ordered scalar fold, guarded fallback, Python binding, seven-horizon domain, canonical candidate solves, SQP, acceptance, recovery and timer unchanged",
        "within_board_comparison": "Full/accepted ARM PACES/restore_paces complete decisions bitwise; both PACES traces and seeds independently audited under original checks; fixed N=30 descriptive differences retained",
        "outside_timer": "Original native load/initialization, reset/history restoration, RPC, independent audit and identical explicit post-reply cleanup; no new online work relocated",
    }


class Worker(baseline.Worker):
    def __init__(self, spec, arm, config, generated, hop, runtimes, variant):
        self.arm = arm
        generated.mkdir(parents=True, exist_ok=False)
        self.log = (generated / "worker.log").open("w")
        env = os.environ.copy() | spec["env"]
        env.update(DISPATCH_WORKER_RUNTIMES=str(runtimes.resolve()),
                   PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                   PACES_AGX_VARIANT=ARM_VARIANTS[arm],
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.process = subprocess.Popen(
            [spec["python"], "-B", "-u", "-m", "experiments.agx_restore_p95_20261122.worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        try:
            self.metadata = self.call({"action": "initialize", "mode": "paces" if arm in ("arm_cert_paces", "restore_paces") else arm,
                "config": config, "generated": str(generated.resolve()), "hop": str(hop.resolve())})
        except BaseException:
            self.close()
            raise


def inspect_group(outputs, sample, config):
    from experiments.certificate_closed_loop.audit import compare
    accepted = baseline.inspect_pair({"full": outputs["full"], "paces": outputs["arm_cert_paces"],
                                     "fixed_refined": outputs["fixed_refined"]}, sample, config)
    candidate = baseline.inspect_pair({"full": outputs["full"], "paces": outputs["restore_paces"],
                                      "fixed_refined": outputs["fixed_refined"]}, sample, config)
    checks = {"accepted_" + k: v for k, v in accepted["checks"].items()}
    checks.update({"candidate_" + k: v for k, v in candidate["checks"].items()})
    equivalent = compare(outputs["arm_cert_paces"], outputs["restore_paces"])
    checks["accepted_restore_complete_bitwise_identity"] = equivalent["bitwise"]
    for arm in ARMS:
        source = candidate if arm == "restore_paces" else accepted
        name = "paces" if arm in ("arm_cert_paces", "restore_paces") else arm
        checks[arm + "_valid_return"] = source["checks"][name + "_valid_return"]
    return {"checks": checks, "passed": all(checks.values()),
            "accepted": accepted, "candidate": candidate, "accepted_restore": equivalent}


def worker_checks(setup, closed, registration):
    from . import kernels
    from experiments.agx_arm_cert_20261122 import kernels as arm_kernel
    from experiments.agx_proposal_only_20261122 import kernels as proposal
    checks = {}
    reference_cert = setup.get("full", {}).get("numerical_certificate", {})
    for arm in ("arm_cert_paces", "restore_paces"):
        mapped_setup = {"full": setup.get("full", {}), "paces": setup.get(arm, {}),
                        "fixed_refined": setup.get("fixed_refined", {})}
        mapped_closed = {"full": closed.get("full", {}), "paces": closed.get(arm, {}),
                         "fixed_refined": closed.get("fixed_refined", {})}
        checks.update({arm + "_" + k: v for k, v in
                       baseline.worker_checks(mapped_setup, mapped_closed, registration).items()})
        metadata = setup.get(arm, {})
        native = metadata.get("agx_arm_native", {})
        cert = metadata.get("numerical_certificate", {})
        checks[arm + "_accepted_arm_binding"] = metadata.get("agx_arm_cert") == arm_kernel.binding("arm_cert")
        checks[arm + "_accepted_proposal_binding"] = metadata.get("agx_hotspot") == proposal.binding("proposal_only")
        checks[arm + "_original_certificate_metadata_retained"] = bool(
            reference_cert and set(cert) == set(reference_cert) | {"arm_upper"} | ({"arm_lower"} if arm == "restore_paces" else set())
            and all(cert.get(k) == v for k, v in reference_cert.items())
            and cert.get("arm_upper") == native
            and (arm != "restore_paces" or cert.get("arm_lower") == metadata.get("agx_restore_native")))
        checks[arm + "_arm_upper_installation"] = bool(
            native.get("compiled_lanes") == 2 and native.get("architecture") == "aarch64"
            and native.get("entry") == "paces_arm_upper"
            and native.get("reference_entry") == "paces_arm_reference_upper"
            and native.get("admission_entry") == "paces_arm_upper_supported"
            and native.get("compiler") == reference_cert.get("compiler")
            and native.get("compiler_version") == reference_cert.get("compiler_version")
            and native.get("flags") == reference_cert.get("compiler_flags", []) + ["-O3"]
            and native.get("source_sha256") == {
                name: digest(ROOT / name) for name in arm_kernel.LOCAL_SOURCES if name.endswith(".c")}
            and native.get("original_binding_preserved") is True
            and native.get("lower_and_floor_unchanged") is True
            and native.get("timed_branch_counters") is False
            and isinstance(native.get("library_path"), str) and native["library_path"]
            and isinstance(native.get("library_sha256"), str)
            and len(native["library_sha256"]) == 64
            and all(c in "0123456789abcdef" for c in native["library_sha256"]))
    candidate_native = setup.get("restore_paces", {}).get("agx_restore_native", {})
    checks["candidate_lower_installation"] = bool(
        candidate_native.get("compiled_lanes") == 2
        and candidate_native.get("architecture") == "aarch64"
        and candidate_native.get("entry") == "paces_restore_lower"
        and candidate_native.get("reference_entry") == "paces_restore_reference_lower"
        and candidate_native.get("admission_entry") == "paces_restore_lower_supported"
        and candidate_native.get("compiler") == reference_cert.get("compiler")
        and candidate_native.get("compiler_version") == reference_cert.get("compiler_version")
        and candidate_native.get("flags") == reference_cert.get("compiler_flags", []) + ["-O3"]
        and candidate_native.get("source_sha256") == {
            name: digest(ROOT / name) for name in kernels.LOCAL_SOURCES if name.endswith(".c")}
        and candidate_native.get("original_binding_preserved") is True
        and candidate_native.get("upper_and_floor_unchanged") is True
        and candidate_native.get("timed_branch_counters") is False
        and isinstance(candidate_native.get("library_path"), str) and candidate_native["library_path"]
        and isinstance(candidate_native.get("library_sha256"), str)
        and len(candidate_native["library_sha256"]) == 64
        and all(c in "0123456789abcdef" for c in candidate_native["library_sha256"]))
    checks["candidate_binding"] = setup.get("restore_paces", {}).get("agx_restore_p95") == kernels.binding("restore_p95")
    checks["accepted_no_new_optimization"] = not any(
        k in setup.get("arm_cert_paces", {}) for k in ("agx_restore_p95", "agx_restore_native"))
    checks["reference_no_optimization"] = all(
        not any(key in setup.get(a, {}) for key in ("agx_hotspot", "agx_arm_cert", "agx_restore_p95", "agx_restore_native"))
        for a in ("full", "fixed_refined"))
    checks["ordinary_gc_thresholds"] = all(
        setup.get(a, {}).get("gc_threshold") == closed.get(a, {}).get("gc_threshold") == [700, 10, 10]
        for a in ARMS)
    return checks


def verify(out, save=False):
    from experiments.certificate_closed_loop.audit import decision_hash
    from . import worker
    samples, historical, hashes = baseline.archive()
    reg = read(out / "registration.json")
    variant, smoke = reg["variant"], reg["smoke"]
    if type(smoke) is not bool or reg["policy"] != policy(variant, smoke):
        raise ValueError("Registered protocol differs")
    indices = fixture_indices(samples, smoke)
    expected = list(schedule(indices, smoke))
    if (reg["inputs"] != hashes or reg["sources"] != source_manifest()
            or reg["config"] != historical["provenance"]["config"]
            or reg["selected_fixtures"] != indices
            or reg["worker_bindings"] != {v: worker.binding(v) for v in ("reference", "arm_cert", variant)}
            or reg["schedule_sha256"] != value_hash([[p, i, list(a)] for p, i, a in expected])
            or digest(out / "inputs.json") != hashes["inputs_sha256"]):
        raise ValueError("Input/source/configuration/worker/schedule binding changed")
    preflight = out / "kernel-preflight.json"
    if reg.get("kernel_preflight_sha256") != digest(preflight):
        raise ValueError("Endpoint preflight evidence changed")
    validate_preflight(read(preflight), reg["sources"])
    passes = 1 if smoke else PASSES
    wanted = [out / f"pairs-{p:03d}.jsonl.gz" for p in range(passes)]
    if sorted(out.glob("pairs-*.jsonl.gz")) != wanted:
        raise ValueError("Missing or extra raw pass shard")
    timing, diagnostics, failures, stable = [], [], Counter(), defaultdict(set)
    n = 0
    for path in wanted:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(expected):
                    raise ValueError("Extra return")
                p, i, order = expected[n]
                if ((row["pass"], row["fixture"], row["order"]) != (p, i, list(order))
                        or row["input_sha256"] != samples[i]["input_sha256"]
                        or set(row["outputs"]) != set(ARMS)):
                    raise ValueError("Raw order/input/arm mismatch")
                evidence = inspect_group(row["outputs"], samples[i], reg["config"])
                diagnostics.append({"pass": p, "fixture": i, **evidence})
                failures.update(k for k, ok in evidence["checks"].items() if not ok)
                for arm, plan in row["outputs"].items():
                    stable[arm, i].add(decision_hash(plan))
                    timing.append({"pass": p, "fixture": i, "arm": arm,
                        "cohort": "first" if samples[i]["previous_controls"] is None else "later_history_restored",
                        "wall_ms": plan["wall_ns"] / 1e6, "cpu_ms": plan["thread_cpu_ns"] / 1e6,
                        "certificate_ms": plan["certificate_ns"] / 1e6 if "certificate_ns" in plan else None,
                        "gc_ms": plan["gc_collection_ns"] / 1e6,
                        "proposal_qps": plan.get("proposal_qps"), "refinement_qps": plan.get("refinement_qps"),
                        "valid": evidence["checks"][arm + "_valid_return"]})
                n += 1
    checks = {"complete_census": n == len(expected), "all_same_input_checks": not failures,
              "cross_pass_identity": len(stable) == len(indices) * len(ARMS) and all(len(v) == 1 for v in stable.values()),
              "single_pinned_cpu": reg["affinity"] == [4],
              **worker_checks(read(out / "setup.json"), read(out / "closed.json"), reg)}
    summary = {"verified_within_board": all(checks.values()), "protocol_complete": n == len(expected),
        "smoke": smoke, "variant": variant, "checks": checks, "check_failures": dict(failures),
        "fixtures": len(indices), "unique_input_hashes": len({samples[i]["input_sha256"] for i in indices}),
        "passes": passes, "paired_groups": n, "returns": len(timing),
        "complete_matches": {"full_accepted_paces": sum(d["accepted"]["comparison"]["bitwise"] for d in diagnostics),
                             "full_restore_paces": sum(d["candidate"]["comparison"]["bitwise"] for d in diagnostics),
                             "accepted_restore_paces": sum(d["accepted_restore"]["bitwise"] for d in diagnostics)},
        "aggregate": [{"arm": a, "cohort": c, **baseline.statistics([r for r in timing if r["arm"] == a and r["cohort"] == c])}
                      for a in ARMS for c in ("first", "later_history_restored")],
        "per_pass": [{"pass": p, "arm": a, "cohort": c, **baseline.statistics([r for r in timing if r["pass"] == p and r["arm"] == a and r["cohort"] == c])}
                     for p in range(passes) for a in ARMS for c in ("first", "later_history_restored")],
        "raw_sha256": {p.name: digest(p) for p in (*wanted, out / "setup.json", out / "closed.json")},
        "registration_sha256": digest(out / "registration.json"), "scope": policy(variant, smoke)}
    if save:
        write(out / "summary.json", summary)
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(timing[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(timing)
        (out / "timing.csv").write_text(buf.getvalue())
        with gzip.open(out / "comparisons.jsonl.gz", "wt") as target:
            for row in diagnostics:
                target.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    elif summary != read(out / "summary.json"):
        raise ValueError("Fresh audit differs from saved summary")
    return summary


def measure(args):
    from experiments.onboard_hover_replay import runtime, worker as native_worker
    from . import worker
    samples, historical, hashes = baseline.archive()
    if (platform.system() != "Linux" or platform.machine() != "aarch64"
            or os.sched_getaffinity(0) != {4} or not gc.isenabled()):
        raise ValueError("Require native ARM64 Linux, CPU 4 and ordinary GC")
    if args.out.exists() or args.generated.exists():
        raise FileExistsError("Fresh output and generated directories required; preserve failures")
    native = runtime.runtime_provenance(args.runtimes)
    native_worker.validate_adapter(*runtime.native_target(), native)
    sources = source_manifest()
    preflight_bytes = args.kernel_preflight.read_bytes()
    validate_preflight(json.loads(preflight_bytes), sources)
    indices = fixture_indices(samples, args.smoke)
    order = list(schedule(indices, args.smoke))
    reg = {"schema": 1, "variant": args.variant, "smoke": args.smoke,
        "policy": policy(args.variant, args.smoke), "inputs": hashes, "sources": sources,
        "kernel_preflight_sha256": hashlib.sha256(preflight_bytes).hexdigest(),
        "selected_fixtures": indices, "config": historical["provenance"]["config"], "runtime": native,
        "worker_bindings": {v: worker.binding(v) for v in ("reference", "arm_cert", args.variant)},
        "software": native_worker.software_attestation(), "affinity": sorted(os.sched_getaffinity(0)),
        "python": sys.version, "schedule_sha256": value_hash([[p, i, list(a)] for p, i, a in order]),
        "wall_clock_note": "Client date 2026-11-22; request durations use inherited monotonic clocks"}
    args.out.mkdir(parents=True); args.generated.mkdir(parents=True)
    write(args.out / "registration.json", reg)
    (args.out / "kernel-preflight.json").write_bytes(preflight_bytes)
    (args.out / "inputs.json").write_bytes((REFERENCE / "inputs.json").read_bytes())
    live, setup, closed = {}, {}, {}
    outputs = {}
    try:
        for arm in ARMS:
            live[arm] = Worker(native["specification"]["current"], arm, reg["config"],
                               args.generated / arm, args.hop, args.runtimes, args.variant)
            setup[arm] = live[arm].metadata
            write(args.out / "setup.json", setup)
            print("Prepared " + arm, flush=True)
        for p in range(1 if args.smoke else PASSES):
            with gzip.open(args.out / f"pairs-{p:03d}.jsonl.gz", "xt", compresslevel=3) as stream:
                for phase, i, arms in order:
                    if phase != p:
                        continue
                    outputs, rpc = {}, {}
                    for arm in arms:
                        response = live[arm].request(samples[i])
                        outputs[arm], rpc[arm] = response["record"], response["rpc_roundtrip_ns"]
                    stream.write(json.dumps({"pass": p, "fixture": i, "order": list(arms),
                        "input_sha256": samples[i]["input_sha256"], "outputs": outputs,
                        "rpc_roundtrip_ns": rpc}, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"Completed frozen pass {p + 1}/{1 if args.smoke else PASSES}", flush=True)
    except BaseException:
        write(args.out / "failure.json", {"traceback": traceback.format_exc(), "partial_outputs": outputs})
        raise
    finally:
        for arm, client in live.items():
            try:
                closed[arm] = client.close()
            except Exception as exc:
                closed[arm] = {"error": str(exc)}
        write(args.out / "closed.json", closed)
    summary = verify(args.out, save=True)
    write(args.out / "completion.json", {"summary_sha256": digest(args.out / "summary.json"),
                                          "verified_within_board": summary["verified_within_board"]})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("manifest", "measure", "verify"))
    for key in ("out", "runtimes", "generated", "hop", "kernel-preflight"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="restore_p95")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "manifest":
        print(json.dumps(source_manifest(), indent=2)); return
    if args.out is None:
        parser.error("--out is required")
    if args.action == "measure":
        if any(getattr(args, k) is None for k in ("runtimes", "generated", "hop", "kernel_preflight")):
            parser.error("measure requires --runtimes, --generated, --hop and --kernel-preflight")
        result = measure(args)
    else:
        result = verify(args.out)
        completion = read(args.out / "completion.json")
        if (completion["summary_sha256"] != digest(args.out / "summary.json")
                or completion["verified_within_board"] != result["verified_within_board"]):
            raise ValueError("Completion hash or verdict differs")
    print(json.dumps({k: result[k] for k in ("verified_within_board", "protocol_complete", "smoke", "variant", "check_failures", "aggregate")}, indent=2))
    if not result["verified_within_board"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

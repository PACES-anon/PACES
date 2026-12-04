"""Registered four-arm AGX replay; historical sources and request timer stay intact."""
import argparse
from collections import Counter, defaultdict
import csv
import gc
import gzip
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from experiments.onboard_three_arm import replay as baseline

ROOT, REFERENCE = baseline.ROOT, baseline.REFERENCE
HERE = Path(__file__).resolve().parent
ARMS = ("full", "paces", "optimized", "fixed_refined")
PASSES = 8
WILLIAMS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
VARIANTS = ("interval", "proposal")
BASELINE_SOURCES_SHA256 = "266983c56fe5a5c6bfc88fb19d1ed63717a1bf373b2faaec2b37826d2711f01e"
read, write, digest, value_hash = baseline.read, baseline.write, baseline.digest, baseline.value_hash


def source_manifest():
    from . import kernels
    frozen = baseline.source_manifest()
    if len(frozen) != 742 or value_hash(frozen) != BASELINE_SOURCES_SHA256:
        raise ValueError("Historical 742-source closure changed")
    additions = kernels.source_manifest()
    paths = [p for p in HERE.glob("*.py") if p.name != "report.py"] + [HERE / "PROTOCOL.md"]
    paths += [ROOT / ("experiments/" + name) for name in (
        "hover_p95/kernel_probe.py", "hover_p95_acyclic/kernel_probe.py",
        "hover_p95_next/backend.py", "hover_p95_next/binding.py",
        "hover_p95_next/adjoints.c", "hover_p95_next/inverse.c")]
    for path in paths:
        additions[str(path.relative_to(ROOT))] = digest(path)
    if any(k in frozen and frozen[k] != v for k, v in additions.items()):
        raise ValueError("Optimization altered a historical source")
    return dict(sorted((frozen | additions).items()))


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
        "optimization_scope": "Only verified interval/proposal implementation and request-local buffers; original seven-horizon PACES domain, canonical candidate solves, SQP, acceptance, recovery and timer unchanged",
        "within_board_comparison": "Full/original PACES/optimized complete decisions bitwise; both PACES traces and seeds independently audited under original checks; fixed N=30 descriptive differences retained",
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
                   PACES_AGX_VARIANT=variant if arm == "optimized" else "reference",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.process = subprocess.Popen(
            [spec["python"], "-B", "-u", "-m", "experiments.agx_hotspot_20261122.worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        try:
            self.metadata = self.call({"action": "initialize", "mode": "paces" if arm == "optimized" else arm,
                "config": config, "generated": str(generated.resolve()), "hop": str(hop.resolve())})
        except BaseException:
            self.close()
            raise


def inspect_group(outputs, sample, config):
    from experiments.certificate_closed_loop.audit import compare
    old = baseline.inspect_pair({a: outputs[a] for a in baseline.ARMS}, sample, config)
    candidate = baseline.inspect_pair({"full": outputs["full"], "paces": outputs["optimized"],
                                      "fixed_refined": outputs["fixed_refined"]}, sample, config)
    checks = {"reference_" + k: v for k, v in old["checks"].items()}
    checks.update({"candidate_" + k: v for k, v in candidate["checks"].items()})
    equivalent = compare(outputs["paces"], outputs["optimized"])
    checks["old_optimized_complete_bitwise_identity"] = equivalent["bitwise"]
    for arm in ARMS:
        source = candidate if arm == "optimized" else old
        name = "paces" if arm == "optimized" else arm
        checks[arm + "_valid_return"] = source["checks"][name + "_valid_return"]
    return {"checks": checks, "passed": all(checks.values()),
            "reference": old, "candidate": candidate, "old_optimized": equivalent}


def worker_checks(setup, closed, registration):
    from . import worker
    original = baseline.worker_checks(setup, closed, registration)
    candidate_setup = {**setup, "paces": setup.get("optimized", {})}
    candidate_close = {**closed, "paces": closed.get("optimized", {})}
    candidate = baseline.worker_checks(candidate_setup, candidate_close, registration)
    checks = {"reference_" + k: v for k, v in original.items()}
    checks.update({"candidate_" + k: v for k, v in candidate.items()})
    checks["optimized_binding"] = setup.get("optimized", {}).get("agx_hotspot") == worker.binding(registration["variant"])
    checks["reference_no_optimization"] = all("agx_hotspot" not in setup.get(a, {}) for a in baseline.ARMS)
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
            or reg["worker_bindings"] != {v: worker.binding(v) for v in ("reference", variant)}
            or reg["schedule_sha256"] != value_hash([[p, i, list(a)] for p, i, a in expected])
            or digest(out / "inputs.json") != hashes["inputs_sha256"]):
        raise ValueError("Input/source/configuration/worker/schedule binding changed")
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
        "complete_matches": {"full_original_paces": sum(d["reference"]["comparison"]["bitwise"] for d in diagnostics),
                             "full_optimized": sum(d["candidate"]["comparison"]["bitwise"] for d in diagnostics),
                             "original_optimized": sum(d["old_optimized"]["bitwise"] for d in diagnostics)},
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
    indices = fixture_indices(samples, args.smoke)
    order = list(schedule(indices, args.smoke))
    reg = {"schema": 1, "variant": args.variant, "smoke": args.smoke,
        "policy": policy(args.variant, args.smoke), "inputs": hashes, "sources": source_manifest(),
        "selected_fixtures": indices, "config": historical["provenance"]["config"], "runtime": native,
        "worker_bindings": {v: worker.binding(v) for v in ("reference", args.variant)},
        "software": native_worker.software_attestation(), "affinity": sorted(os.sched_getaffinity(0)),
        "python": sys.version, "schedule_sha256": value_hash([[p, i, list(a)] for p, i, a in order]),
        "wall_clock_note": "Client date 2026-11-22; request durations use inherited monotonic clocks"}
    args.out.mkdir(parents=True); args.generated.mkdir(parents=True)
    write(args.out / "registration.json", reg)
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
    for key in ("out", "runtimes", "generated", "hop"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="proposal")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "manifest":
        print(json.dumps(source_manifest(), indent=2)); return
    if args.out is None:
        parser.error("--out is required")
    if args.action == "measure":
        if any(getattr(args, k) is None for k in ("runtimes", "generated", "hop")):
            parser.error("measure requires --runtimes, --generated and --hop")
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

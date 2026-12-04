"""Isolated 2x2 engineering audit on the original development observations."""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from experiments.refinement_latency.engineering.native_profile import (
    ROOT, digest, read, select, snapshot_sources, write,
)

ARMS = ("generic_original", "generic_columns", "avx_original", "avx_columns")
PASSES = 8


def schedule(count):
    # A Latin rotation and its reversal: each arm occupies each position twice
    # for every fixture. Reverse fixture traversal on alternate passes.
    rows = []
    for p in range(PASSES):
        for i in (range(count) if p % 2 == 0 else reversed(range(count))):
            k = (p % 4 + i) % 4
            order = ARMS[k:]+ARMS[:k]
            if p >= 4:
                order = tuple(reversed(order))
            rows.append({"pass": p+1, "fixture": i, "arms": order})
    return rows


class Client:
    def __init__(self, arm, spec, generated, mode="paces"):
        self.arm = arm
        environment = os.environ.copy() | spec["env"]
        environment["PYTHONPATH"] = str(ROOT)+os.pathsep+environment["PYTHONPATH"]
        generated.mkdir(parents=True, exist_ok=True)
        self.log = (generated/"worker.log").open("w")
        self.process = subprocess.Popen([spec["python"], "-u", "-m",
            "experiments.dispatch_latency.engineering.probe", "--worker"],
            cwd=ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        self.metadata = self.call({"action":"initialize", "arm":arm, "mode":mode,
                                  "generated":str(generated)})

    def call(self, message):
        before = time.perf_counter_ns()
        self.process.stdin.write(json.dumps(message, allow_nan=False, separators=(",", ":"))+"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Engineering worker exited; see "+self.log.name)
        result = json.loads(line)
        if not result["ok"]:
            raise RuntimeError(result["error"]+"\n"+result["traceback"])
        return result["result"] | {"roundtrip_ns":time.perf_counter_ns()-before}

    def request(self, source):
        return self.call({"action":"request", "source":source})

    def close(self):
        if self.process.poll() is None:
            self.call({"action":"close"})
        self.process.wait(timeout=10)
        self.log.close()


def worker():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import numpy as np
    from experiments.refinement_latency import controller as original
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot, solver_stats
    from experiments.dispatch_latency.runtime import verify_runtime
    active = None
    for line in sys.stdin:
        stop = False
        try:
            message = json.loads(line)
            if message["action"] == "initialize":
                arm = message["arm"]
                target = "GENERIC" if arm.startswith("generic_") else "AVX"
                verify_runtime(target)
                if arm.endswith("columns"):
                    from . import column_controller as implementation
                    config = implementation.DISPATCH_CONFIG
                else:
                    implementation = original
                    config = original.REFINEMENT_CONFIG
                active = implementation.Controller(message["mode"], config, Path(message["generated"]))
                result = {"metadata":active.metadata, "options":options_snapshot(active),
                          "runtime":verify_runtime(target, require_loaded=True),
                          "affinity":sorted(os.sched_getaffinity(0)),
                          "gc_enabled":gc.isenabled(), "gc_threshold":gc.get_threshold()}
            elif message["action"] == "request":
                source = message["source"]
                active.reset()
                active.previous = (None if source["previous_controls"] is None
                                   else np.array(source["previous_controls"],dtype=float))
                record = timer.timed_request(active, source["state"], source["elapsed_stages"])
                result = {"record":record, "stats":solver_stats(active,record,safe_json)}
            elif message["action"] == "close":
                result = {}; stop = True
            else:
                raise ValueError("Unknown engineering action")
            reply = {"ok":True, "result":safe_json(result)}
        except Exception as exc:
            reply = {"ok":False, "error":str(exc), "traceback":traceback.format_exc()}
        output.write(json.dumps(reply,allow_nan=False,separators=(",", ":"))+"\n")
        if stop:
            break


def source_output_projection(source, record):
    """Project archived episode metadata away while preserving fresh output keys.

    The source has simulator fields (cycle/state/delivery) absent from a fresh
    request. Timers and GC/OS observations may legitimately differ. Every other
    top-level fresh output must exist in the source; output_hash recursively
    removes only the previously declared timing fields from both projections.
    """
    keys = [key for key in record if not key.endswith("_ns") and not key.startswith("gc_")
            and key not in ("solver_time_s", "voluntary_context_switches", "involuntary_context_switches")]
    missing = sorted(set(keys)-set(source))
    return ({key:source[key] for key in keys if key in source},
            {key:record[key] for key in keys}, missing)


def summarize(out):
    from experiments.execution_tail import audit
    from experiments.refinement_latency.audit_policy import acceptance
    from experiments.refinement_latency.engineering.qp_dual_probe import quantiles
    compact, mismatches, qualities, differences = [], [], [], []
    first_hashes = {}
    observed_schedule, full_identities = [], []
    registration = read(out/"registration.json")
    declared_schedule = registration["schedule"]
    normalize_schedule = lambda rows: [{"pass":r["pass"], "fixture":r["fixture"],
                                       "arms":list(r["arms"])} for r in rows]
    with gzip.open(out/"observations.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            observed_schedule.append({key:row[key] for key in ("pass", "fixture", "arms")})
            if set(row["outputs"]) != set(ARMS):
                raise ValueError("Engineering row must contain exactly four registered arms")
            outputs = {arm:value["record"] for arm,value in row["outputs"].items()}
            ref = outputs["generic_original"]
            source_compare = audit.compare(row["sample"]["source_plan"], ref)
            if not source_compare["bitwise"]:
                mismatches.append({"kind":"source", "pass":row["pass"], "fixture":row["fixture"]})
            projected_source, projected_record, missing = source_output_projection(row["sample"]["source_plan"],ref)
            if missing or audit.output_hash(projected_source) != audit.output_hash(projected_record):
                mismatches.append({"kind":"source_complete", "pass":row["pass"], "fixture":row["fixture"],
                                   "missing_output_fields":missing})
            for target in ("generic", "avx"):
                check = audit.compare(outputs[target+"_original"], outputs[target+"_columns"])
                if (not check["bitwise"] or audit.output_hash(outputs[target+"_original"]) !=
                        audit.output_hash(outputs[target+"_columns"])):
                    mismatches.append({"kind":"column", "target":target, "pass":row["pass"], "fixture":row["fixture"]})
            for arm, record in outputs.items():
                fingerprint = audit.output_hash(record)
                key = (row["fixture"], arm)
                if key in first_hashes and first_hashes[key] != fingerprint:
                    mismatches.append({"kind":"repeat", "pass":row["pass"], "fixture":row["fixture"], "arm":arm})
                first_hashes.setdefault(key,fingerprint)
                quality = acceptance(record)
                qualities.append({"pass":row["pass"], "fixture":row["fixture"], "arm":arm,
                    "accepted":quality["contract_passed"], "converged":quality["native_kkt_converged"],
                    "horizon_equal":ref.get("T")==record.get("T"),
                    "lost_convergence":bool(ref.get("converged")) and not quality["native_kkt_converged"]})
                compact.append({"pass":row["pass"], "fixture":row["fixture"], "arm":arm,
                    "cycle":row["sample"]["cycle"], "case_id":row["sample"]["case_id"],
                    "wall_ms":record["wall_ns"]*1e-6, "cpu_ms":record["thread_cpu_ns"]*1e-6,
                    "gc_collections":record["gc_collections"], "stats":row["outputs"][arm]["stats"]})
            differences.append({"pass":row["pass"], "fixture":row["fixture"],
                "metrics":{field:audit.numeric_difference(ref[field],outputs["avx_original"][field])
                           for field in (*audit.FIELDS,"residuals") if field in ref and field in outputs["avx_original"]},
                "full_compare":audit.compare(ref,outputs["avx_original"])})
    groups = []
    for p in range(1,PASSES+1):
        for arm in ARMS:
            rows = [r for r in compact if r["pass"]==p and r["arm"]==arm]
            first = [r for r in rows if r["cycle"]==0]
            groups.append({"pass":p, "arm":arm, "wall_ms":quantiles([r["wall_ms"] for r in rows]),
                "cpu_ms":quantiles([r["cpu_ms"] for r in rows]),
                "first_ms":quantiles([r["wall_ms"] for r in first]),
                "first_above_5":sum(r["wall_ms"]>5 for r in first),
                "above_50":sum(r["wall_ms"]>50 for r in rows),
                "above_100":sum(r["wall_ms"]>100 for r in rows),
                "gc":[sum(r["gc_collections"][g] for r in rows) for g in range(3)]})
    full_checks = []
    with gzip.open(out/"full_audit.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            full_identities.append((row["target"],row["fixture"]))
            comparison = audit.compare(row["full"],row["paces"],full_reference=True)
            residual = audit.numeric_difference(row["full"]["residuals"],row["paces"]["residuals"])
            full_checks.append({"target":row["target"],"fixture":row["fixture"],
                                "comparison":comparison,"residuals_bitwise":residual["bitwise"]})
    expected_full = {(target,i) for target in ("generic","avx") for i in range(48)}
    checks = {"complete_population":len(compact)==48*4*PASSES and len(full_checks)==96,
              "registered_balanced_schedule":normalize_schedule(declared_schedule)==normalize_schedule(schedule(48)),
              "exact_observation_schedule":normalize_schedule(observed_schedule)==normalize_schedule(declared_schedule),
              "unique_complete_full_census":len(full_identities)==len(set(full_identities))==96 and set(full_identities)==expected_full,
              "source_column_repeat_identity":not mismatches,
              "original_quality":all(q["accepted"] and q["horizon_equal"] and not q["lost_convergence"] for q in qualities),
              "full_paces_bitwise":all(q["comparison"]["bitwise"] and q["residuals_bitwise"] for q in full_checks)}
    result = {"groups":groups,"checks":checks,"numerical_admission":all(checks.values()),
              "mismatches":mismatches,"quality":qualities,"cross_runtime_differences":differences,
              "full_audit":full_checks,"requests":compact,
              "registration_sha256":digest(out/"registration.json"),
              "raw_sha256":digest(out/"observations.jsonl.gz"),"full_raw_sha256":digest(out/"full_audit.jsonl.gz"),
              "scope":"original development inputs; offline component timing; no new physical trajectories"}
    write(out/"summary.json",result)
    return result


def run(args):
    from experiments.execution_tail import audit
    if args.out.exists():
        raise FileExistsError(args.out)
    sources = snapshot_sources(args.registration)
    samples, provenance = select(args.archive,"paces",(0,7,19))
    specification = read(args.runtimes)
    extras = {str(p.relative_to(ROOT)):digest(p) for p in Path(__file__).parents[1].rglob("*.py")}
    extras[str(Path(__file__).with_name("protocol.md").relative_to(ROOT))] = digest(Path(__file__).with_name("protocol.md"))
    tasks = schedule(len(samples))
    args.out.mkdir(parents=True)
    active = {}
    try:
        for arm in ARMS:
            spec = specification["previous" if arm.startswith("generic_") else "current"]
            active[arm] = Client(arm,spec,args.generated/arm)
        options = [active[arm].metadata["options"] for arm in ARMS]
        if any(item!=options[0] for item in options):
            raise ValueError("Numerical solver settings changed across engineering cells")
        write(args.out/"registration.json", {"sources":sources,"engineering_sources":extras,
            "source":provenance,"runtimes":specification,"runtime_spec_sha256":digest(args.runtimes),
            "schedule":tasks,"metadata":{a:c.metadata for a,c in active.items()},
            "timing_boundary":"Original complete timed_request within process; RPC roundtrip separate",
            "physical_episodes":0,"formal_candidate":"AVX/original prefixes pending numerical admission"})
        first_outputs = {}
        with gzip.open(args.out/"observations.jsonl.gz","wt",compresslevel=6) as stream:
            for number,task in enumerate(tasks):
                sample = samples[task["fixture"]]
                outputs = {arm:active[arm].request(sample["source_plan"]) for arm in task["arms"]}
                if task["pass"]==1:
                    first_outputs[task["fixture"]] = outputs
                stream.write(audit.canonical(task|{"sample":sample,"outputs":outputs})+"\n")
                if (number+1)%48==0:
                    print(f"dispatch engineering {number+1}/{len(tasks)}",flush=True)
        # Construct Full only after all measured cells, so it cannot warm timing.
        with gzip.open(args.out/"full_audit.jsonl.gz","wt",compresslevel=6) as stream:
            for target,role in (("generic","previous"),("avx","current")):
                arm=target+"_original"
                full = Client(arm,specification[role],args.generated/(target+"_full"),mode="full")
                try:
                    for i,sample in enumerate(samples):
                        result=full.request(sample["source_plan"])
                        stream.write(audit.canonical({"target":target,"fixture":i,
                            "full":result["record"],"paces":first_outputs[i][arm]["record"]})+"\n")
                finally:
                    full.close()
    finally:
        for client in active.values():
            client.close()
    unchanged = snapshot_sources(args.registration)==sources and all(digest(ROOT/p)==v for p,v in extras.items())
    result = summarize(args.out)
    result["sources_unchanged"]=unchanged
    write(args.out/"summary.json",result)
    print(json.dumps({"checks":result["checks"],"sources_unchanged":unchanged,"groups":result["groups"]},indent=2))
    if not unchanged or not result["numerical_admission"]:
        raise RuntimeError("Engineering numerical admission failed; all observations retained")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",action="store_true")
    for name in ("archive","registration","runtimes","generated","out"):
        parser.add_argument("--"+name,type=Path)
    arguments=parser.parse_args()
    if arguments.worker:
        worker()
    else:
        if any(getattr(arguments,name) is None for name in ("archive","registration","runtimes","generated","out")):
            parser.error("Supply all five paths")
        run(arguments)

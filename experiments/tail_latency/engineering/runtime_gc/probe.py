"""Fresh-process development audit of retained versus streamed Python rows.

The preceding numerical controller and timed_request body are unchanged. Only
that module's two wall-clock probes are wrapped to observe thread CPU time,
thread resource counters, and GC spans. GC remains enabled with its defaults;
there is no explicit collection. Serialization remains outside the original
request timer. Instrumentation overhead is included and separately calibrated.
"""
import argparse
import gc
import gzip
import hashlib
import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np

from experiments.horizon_policy import audit, controller, run


class ClockProbe:
    def __init__(self):
        self.active = False
        self.events = []
        self.last = None
        self.outside = {"count": 0, "wall_ns": 0, "by_generation": [0, 0, 0]}
        self.gc_start = None

    def gc_callback(self, phase, info):
        if phase == "start":
            self.gc_start = (time.perf_counter_ns(), time.thread_time_ns(),
                             int(info["generation"]), self.active)
        elif self.gc_start is not None:
            wall, cpu, generation, inside = self.gc_start
            ended_wall, ended_cpu = time.perf_counter_ns(), time.thread_time_ns()
            if inside and self.active:
                self.events.append({"generation": generation, "wall_ns": ended_wall-wall,
                                    "cpu_ns": ended_cpu-cpu, "collected": info.get("collected", 0),
                                    "uncollectable": info.get("uncollectable", 0)})
            else:
                self.outside["count"] += 1
                self.outside["wall_ns"] += ended_wall-wall
                self.outside["by_generation"][generation] += 1
            self.gc_start = None

    def __call__(self):
        if not self.active:
            self.events = []
            self.active = True
            self.wall_start = time.perf_counter_ns()
            self.cpu_start = time.thread_time_ns()
            self.usage_start = resource.getrusage(resource.RUSAGE_THREAD)
            return self.wall_start
        usage_end = resource.getrusage(resource.RUSAGE_THREAD)
        cpu_end = time.thread_time_ns()
        wall_end = time.perf_counter_ns()
        self.active = False
        # These compact records are allocated after the ending wall sample.
        self.last = {"wall_ns": wall_end-self.wall_start,
                     "thread_cpu_ns": cpu_end-self.cpu_start,
                     "off_cpu_estimate_ns": wall_end-self.wall_start-(cpu_end-self.cpu_start),
                     "voluntary_context_switches": usage_end.ru_nvcsw-self.usage_start.ru_nvcsw,
                     "involuntary_context_switches": usage_end.ru_nivcsw-self.usage_start.ru_nivcsw,
                     "minor_faults": usage_end.ru_minflt-self.usage_start.ru_minflt,
                     "major_faults": usage_end.ru_majflt-self.usage_start.ru_majflt,
                     "gc_events": self.events,
                     "gc_wall_ns": sum(e["wall_ns"] for e in self.events),
                     "gc_cpu_ns": sum(e["cpu_ns"] for e in self.events)}
        return wall_end


def samples_from_development(source):
    samples, starts, provenance = [], set(), {}
    for path in sorted(source.glob("episodes-*.jsonl.gz")):
        provenance[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path, "rt") as handle:
            for line in handle:
                episode = json.loads(line)
                if episode["phase"] != "primary":
                    continue
                if episode["cohort"] != "development" or episode["mode"] != "paces":
                    raise ValueError("Only primary development PACES inputs are permitted")
                starts.add(episode["start_id"])
                for plan in episode["plans"]:
                    if plan["cycle"] not in (0, 4, 10):
                        continue
                    sample = {key: episode[key] for key in ("phase", "cohort", "condition", "case_id", "start_id")}
                    sample.update(cycle=plan["cycle"], state=plan["state"],
                                  previous_controls=plan["previous_controls"],
                                  elapsed_stages=plan["elapsed_stages"], source_plan=plan)
                    sample["input_sha256"] = audit.value_hash({k:sample[k] for k in ("state", "previous_controls", "elapsed_stages")})
                    samples.append(sample)
    if len(starts) != 8 or len(samples) != 48:
        raise ValueError("Expected eight original starts, two conditions, and releases 0/4/10")
    return sorted(samples, key=lambda s:(s["case_id"],s["cycle"])), provenance


def identity(result):
    if "error" in result:
        raise AssertionError(result["error"])
    return {"T":result["T"], "J":result["J"], "local_QP_J":result["local_QP_J"],
            "raw_controls_sha256":hashlib.sha256(np.asarray(result["raw_controls"],dtype=np.float64).tobytes()).hexdigest(),
            "motor_queue_sha256":hashlib.sha256(np.asarray(result["queue"],dtype=np.float64).tobytes()).hexdigest()}


def summary(rows):
    groups = []
    for phase in range(4):
        for mode in ("full", "paces"):
            chosen = [r for r in rows if r["pass"] == phase and r["mode"] == mode]
            timed = ("wall_ns", "thread_cpu_ns", "off_cpu_estimate_ns", "gc_wall_ns", "certificate_ns")
            groups.append({"pass":phase, "mode":mode, "requests":len(chosen),
                **{k:{"p50_ms":float(np.percentile([r[k] for r in chosen],50))/1e6,
                       "p95_ms":float(np.percentile([r[k] for r in chosen],95))/1e6,
                       "total_ms":sum(r[k] for r in chosen)/1e6} for k in timed},
                "gc_requests":sum(bool(r["gc_events"]) for r in chosen),
                "gc_collections":sum(len(r["gc_events"]) for r in chosen),
                "gc_by_generation":[sum(e["generation"]==g for r in chosen for e in r["gc_events"]) for g in range(3)],
                "involuntary_context_switches":sum(r["involuntary_context_switches"] for r in chosen),
                "voluntary_context_switches":sum(r["voluntary_context_switches"] for r in chosen),
                "proposal_qps":sum(r["proposal_qps"] for r in chosen),
                "refinement_qps":sum(r["refinement_qps"] for r in chosen)})
    return groups


def measure(mode, generated, out):
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[3]/"horizon_policy/data/development/candidate_13"
    config = json.loads((source/"manifest.json").read_text())["config"]
    if config["arrival_price"] != 1. or config["screening_policy"] != "lazy":
        raise ValueError("Use the unchanged selected rho=1 lazy controller")
    samples, data_hashes = samples_from_development(source)
    source_hashes = run.sources()
    solvers = {name:controller.make_controller(name, config, generated) for name in ("full", "paces")}
    probe = ClockProbe()
    original_clock = run.perf_counter_ns
    gc.callbacks.append(probe.gc_callback)
    calibration = []
    for _ in range(1000):
        first = probe()
        calibration.append(probe()-first)
    calibration_gc_events = sum(e["collections"] for e in gc.get_stats())
    metadata = {"mode":mode, "purpose":"Engineering GC/CPU diagnosis, not formal timing",
                "python":platform.python_version(), "platform":platform.platform(),
                "pid":os.getpid(), "affinity":sorted(os.sched_getaffinity(0)),
                "gc_enabled":gc.isenabled(), "gc_threshold":gc.get_threshold(),
                "gc_stats_before":gc.get_stats(), "gc_count_before":gc.get_count(),
                "sources":source_hashes, "config":config, "data_sha256":data_hashes,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "controller_metadata":{k:v.metadata for k,v in solvers.items()},
                "probe_empty_pair_ns":{"median":float(np.median(calibration)),"p95":float(np.percentile(calibration,95))},
                "calibration_collection_count_snapshot":calibration_gc_events,
                "probe_scope":"Original timed_request start/end replaced with wall/thread-CPU/RUSAGE_THREAD probes. Counter sampling is inside wall time; compact record allocation is after the ending clock. safe_json remains outside. GC is never disabled or explicitly collected."}
    rows, small, hashes = [], [], {}
    archive = out/"pairs.jsonl.gz"
    stream = gzip.open(archive,"wt") if mode == "stream" else None
    run.perf_counter_ns = probe
    try:
        for pass_id in range(4):
            chosen = samples if pass_id % 2 == 0 else samples[::-1]
            solver_order = ("full", "paces") if pass_id % 2 == 0 else ("paces", "full")
            for sample in chosen:
                outputs, profiles = {}, {}
                for name in solver_order:
                    active = solvers[name]
                    active.reset()
                    active.previous = None if sample["previous_controls"] is None else np.array(sample["previous_controls"],dtype=float)
                    result = run.timed_request(active,sample["state"],sample["elapsed_stages"])
                    profile = probe.last
                    if result["wall_ns"] != profile["wall_ns"]:
                        raise AssertionError("Probe changed original timer boundaries")
                    fingerprint = identity(result)
                    key = (sample["case_id"],sample["cycle"])
                    if key in hashes and hashes[key] != fingerprint:
                        raise AssertionError("Canonical T/J/complete motor commands changed")
                    hashes[key] = fingerprint
                    outputs[name],profiles[name] = result,profile
                    small.append({"pass":pass_id,"mode":name,"case_id":sample["case_id"],"cycle":sample["cycle"],
                                  "identity":fingerprint,**profile,
                                  "certificate_ns":result["certificate_ns"],
                                  "policy_component_ns":result["policy_component_ns"],
                                  "proposal_qps":result["proposal_qps"],"refinement_qps":result["refinement_qps"]})
                row = {"pass":pass_id,"sample":sample,"full":outputs["full"],"paces":outputs["paces"],
                       "runtime":profiles,"comparison":audit.compare(outputs["full"],outputs["paces"],full_reference=True),
                       "source_replay":audit.compare(sample["source_plan"],outputs["paces"])}
                if not row["comparison"]["bitwise"] or not row["source_replay"]["bitwise"]:
                    raise AssertionError("Old audit comparison failed")
                if stream is None:
                    rows.append(row)
                else:
                    stream.write(audit.canonical(row)+"\n")
                    del row,outputs,profiles,result,profile
            print(f"{mode}: pass {pass_id+1}/4 completed",flush=True)
    finally:
        run.perf_counter_ns = original_clock
        if stream is not None:
            stream.close()
        metadata.update(gc_stats_after_timing=gc.get_stats(),gc_count_after_timing=gc.get_count(),
                        outside_request_gc=probe.outside, maximum_resident_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        gc.callbacks.remove(probe.gc_callback)
    if mode == "retained":
        audit.write_gzip(archive,rows)
    metadata.update(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                    sources_unchanged=run.sources()==source_hashes, requests=len(small),
                    samples=len(samples),all_outputs_bitwise_identical=True)
    (out/"manifest.json").write_text(json.dumps(metadata,indent=2)+"\n")
    (out/"summary.json").write_text(json.dumps({"groups":summary(small),"requests":small},indent=2)+"\n")
    print(json.dumps(summary(small),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("retained","stream"),required=True)
    parser.add_argument("--generated",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    measure(args.mode,args.generated,args.out)

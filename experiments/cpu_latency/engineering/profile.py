"""Engineering-only fixed-work CPU attribution, separate from formal latency."""
import argparse
from collections import Counter
import gc
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

from .perf import GROUPS, Group, difference

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
MODES = ("full", "previous_paces", "paces")
KINDS = ("plain", "instrumented")
PHASES = ("time_tot", "time_lin", "time_sim", "time_sim_ad", "time_sim_la", "time_qp",
          "time_qp_solver_call", "time_qp_xcond", "time_qpscaling", "time_glob")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def value_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def schedule(count=48):
    permutations = list(itertools.permutations(MODES))
    return [{"pass": p+1, "fixture": i, "modes": list(permutations[(i+p)%6]),
             "kinds": list(KINDS if (i+p)%2 == 0 else KINDS[::-1])}
            for p in range(6) for i in (range(count) if p%2 == 0 else reversed(range(count)))]


def fixtures(source):
    manifest = read(source/"same_input/manifest.json")
    summary = read(source/"same_input/summary.json")
    archive = source/"same_input"/manifest["archive"]
    if not summary["verified"] or not summary["strict_implementation_identity_verified"]:
        raise ValueError("Source same-runtime audit must be verified")
    if digest(archive) != manifest["archive_sha256"]:
        raise ValueError("Source raw archive hash changed")
    chosen, copies, passes = {}, Counter(), set()
    with gzip.open(archive, "rt") as f:
        for line in f:
            row = json.loads(line)
            if not all(row[k].get("bitwise") is True for k in ("comparison", "old_backend_regression", "source_replay")):
                raise ValueError("Source numerical comparison failed")
            sample = row["sample"]
            if sample["cycle"] != 0:
                continue
            restored = {k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")}
            if value_hash(restored) != sample["input_sha256"]:
                raise ValueError("Source complete input hash changed")
            key = sample["case_id"]
            passes.add(row["timing_order"])
            if key in chosen and chosen[key]["sample"]["input_sha256"] != sample["input_sha256"]:
                raise ValueError("Repeated input changed")
            if (key, row["timing_order"]) in copies:
                raise ValueError("Duplicate source copy")
            copies[(key, row["timing_order"])] += 1
            if row["timing_order"] == "primary_1":
                chosen[key] = {"sample": sample, "source": restored,
                               "reference": {mode: row[mode] for mode in MODES}}
    if len(chosen) != 48 or len(passes) != 6 or set(copies) != {(k,p) for k in chosen for p in passes}:
        raise ValueError("Expected complete 48 first observations × six source passes")
    starts = {v["sample"]["start_id"] for v in chosen.values()}
    if len(starts) != 24 or {(v["sample"]["start_id"], v["sample"]["condition"]) for v in chosen.values()} != {
            (s,c) for s in starts for c in ("nominal", "gust")}:
        raise ValueError("Expected 24 starts × both conditions")
    return [chosen[k] for k in sorted(chosen)], {"archive_sha256": digest(archive),
        "manifest_sha256": digest(source/"same_input/manifest.json"),
        "summary_sha256": digest(source/"same_input/summary.json")}


def point_telemetry(cpu):
    began = time.perf_counter_ns()
    cpu_began = time.thread_time_ns()
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
    files = [base/n for n in ("scaling_cur_freq", "cpuinfo_cur_freq", "scaling_governor",
        "scaling_driver", "scaling_min_freq", "scaling_max_freq", "energy_performance_preference")]
    files += [Path("/proc/sys/kernel/perf_event_paranoid"), Path("/proc/loadavg"),
              Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")]
    for device in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        try:
            if device.joinpath("name").read_text().strip() == "k10temp":
                files += [device/"name", *sorted(device.glob("temp*_input")), *sorted(device.glob("temp*_label"))]
        except OSError:
            pass
    values, errors = {}, {}
    for path in files:
        try:
            values[str(path)] = path.read_text().strip()
        except OSError as exc:
            values[str(path)] = None
            errors[str(path)] = str(exc)
    for name in ("/proc/stat", "/proc/self/schedstat"):
        try:
            data = Path(name).read_text().strip()
            if name == "/proc/stat":
                data = "\n".join(line for line in data.splitlines() if line.startswith(("cpu", "ctxt ", "procs_running ", "procs_blocked ")))
            values[name] = data
        except OSError as exc:
            values[name] = None
            errors[name] = str(exc)
    return {"start_ns": began, "end_ns": time.perf_counter_ns(), "values": values, "errors": errors,
            "read_overhead_ns": time.perf_counter_ns()-began,
            "read_thread_cpu_ns": time.thread_time_ns()-cpu_began,
            "proc_stat_clock_ticks_per_second": os.sysconf("SC_CLK_TCK") if hasattr(os,"sysconf") else None,
            "interpretation": "Read-only boundary frequency/temperature points, not interval averages or proof of throttling"}


class Trace:
    def __init__(self, pmu):
        self.pmu, self.rows, self.stack, self.active = pmu, [], [], False

    def call(self, label, fn, *args, phases=False, **kwargs):
        if not self.active:
            return fn(*args, **kwargs)
        index = len(self.rows)
        row = {"label": label, "parent": self.stack[-1] if self.stack else None,
               "error": None, "inclusive": True}
        self.rows.append(row)
        self.stack.append(index)
        counters_before = self.pmu.read()
        usage_before = resource.getrusage(resource.RUSAGE_THREAD)
        wall_before, cpu_before = time.perf_counter_ns(), time.thread_time_ns()
        try:
            return fn(*args, **kwargs)
        except BaseException as exc:
            row["error"] = type(exc).__name__+": "+str(exc)
            raise
        finally:
            cpu_after, wall_after = time.thread_time_ns(), time.perf_counter_ns()
            usage_after = resource.getrusage(resource.RUSAGE_THREAD)
            counters_after = self.pmu.read()
            row.update(start_ns=wall_before, end_ns=wall_after, wall_ns=wall_after-wall_before,
                thread_cpu_ns=cpu_after-cpu_before, pmu=difference(counters_before, counters_after),
                usage={k:getattr(usage_after,k)-getattr(usage_before,k)
                       for k in ("ru_minflt", "ru_majflt", "ru_nvcsw", "ru_nivcsw")})
            if phases:
                start = time.perf_counter_ns()
                cpu_start = time.thread_time_ns()
                stats, errors = {}, {}
                for field in PHASES:
                    try:
                        stats[field] = float(fn.__self__.get_stats(field))
                    except (AttributeError, TypeError, KeyError, ValueError, RuntimeError) as exc:
                        errors[field] = str(exc)
                row.update(native_phases_s=stats, native_phase_errors=errors,
                           native_phase_getters_ns=time.perf_counter_ns()-start,
                           native_phase_getters_cpu_ns=time.thread_time_ns()-cpu_start,
                           native_phase_clock_scope="Original acados reported timers; not thread CPU. Wrapper wall/thread CPU are separate.")
            self.stack.pop()


class Call:
    def __init__(self, fn, trace, label, phases=False):
        self.fn, self.trace, self.label, self.phases = fn, trace, label, phases

    def __getattr__(self, key):
        return getattr(self.fn, key)

    def __call__(self, *args, **kwargs):
        return self.trace.call(self.label, self.fn, *args, phases=self.phases, **kwargs)


class Proxy:
    def __init__(self, original, trace, label, operations, phases=False):
        self.original = original
        for name in operations:
            setattr(self, name, Call(getattr(original, name), trace, label+"."+name, phases and name == "solve"))

    def __getattr__(self, key):
        return getattr(self.original, key)


def instrument(active, trace):
    from experiments.tail_latency import screening
    screening.search = Call(screening.search, trace, "search")
    for name in ("ns_rollout", "ns_linearize", "ns_defect", "ns_affine", "ns_qp_update", "ns_qp_get"):
        setattr(active.native.lib, name, Call(getattr(active.native.lib,name), trace, "flight."+name))
    for n, solver in active.pool.solvers.items():
        active.pool.solvers[n] = Proxy(solver, trace, f"proposal.N{n}", ("solve",))
    for n, refiner in active.refiners.items():
        for backend, item in (("exact", refiner), ("fallback", refiner.fallback)):
            if item is not None:
                item.solver = Proxy(item.solver, trace, f"sqp.{backend}.N{n}",
                                    ("reset", "initialize", "solve", "recover"), phases=True)
    b = active.bounder
    if b is not None:
        b.evaluate = Call(b.evaluate, trace, "certificate.evaluate")
        for name in ("function", "specialized_function"):
            if getattr(b, name, None) is not None:
                setattr(b, name, Call(getattr(b,name), trace, "certificate.riccati."+name))
        if b.forward is not None:
            f = b.forward.engine
            f.function = Call(f.function, trace, "certificate.free_forward.native")
        if hasattr(b, "shared_face"):
            b.shared_face.function = Call(b.shared_face.function, trace, "certificate.shared_face.native")


def worker():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import numpy as np
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.shared_face.controller import make_controller, SHARED_FACE_CONFIG, PREVIOUS_CONFIG
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    active = None
    for line in sys.stdin:
        stop = False
        try:
            m = json.loads(line)
            if m["action"] == "initialize":
                if active is not None or m["mode"] not in MODES or m["kind"] not in KINDS:
                    raise ValueError("Invalid immutable worker initialization")
                if not gc.isenabled() or len(os.sched_getaffinity(0)) != 1:
                    raise ValueError("Normal GC and exactly one pinned CPU required")
                kind, cpu = m["kind"], next(iter(os.sched_getaffinity(0)))
                verify_runtime("AVX")
                config = PREVIOUS_CONFIG if m["mode"] == "previous_paces" else SHARED_FACE_CONFIG
                active = make_controller(m["mode"], config, Path(m["generated"]))
                pmu = Group(m["events"] if kind == "instrumented" else "none")
                trace = Trace(pmu)
                options = options_snapshot(active)
                calibration = []
                if kind == "instrumented":
                    instrument(active, trace)
                    trace.active = True
                    pmu.start()
                    for _ in range(32):
                        trace.call("empty_calibration", lambda: None)
                    pmu.stop()
                    calibration, trace.rows, trace.active = trace.rows, [], False
                result = {"metadata": active.metadata, "runtime": verify_runtime("AVX", require_loaded=True),
                    "options": options, "pmu": pmu.metadata, "pmu_errors": pmu.errors,
                    "calibration": calibration, "pid": os.getpid(), "affinity": sorted(os.sched_getaffinity(0)),
                    "gc_threshold": gc.get_threshold(), "telemetry": point_telemetry(cpu)}
            elif m["action"] == "request":
                s = m["source"]
                active.reset()
                active.previous = None if s["previous_controls"] is None else np.asarray(s["previous_controls"], dtype=float)
                before = point_telemetry(cpu)
                trace.rows, trace.active = [], kind == "instrumented"
                pmu.start()
                counters_before = pmu.read()
                usage_before = resource.getrusage(resource.RUSAGE_THREAD)
                began = time.perf_counter_ns()
                cpu_began = time.thread_time_ns()
                escaped = None
                try:
                    record = timer.timed_request(active, s["state"], s["elapsed_stages"])
                except Exception as exc:
                    escaped = traceback.format_exc()
                    record = {"error":str(exc), "escaped_timer_exception":True}
                cpu_ended = time.thread_time_ns()
                ended = time.perf_counter_ns()
                usage_after = resource.getrusage(resource.RUSAGE_THREAD)
                counters_after = pmu.read()
                pmu.stop()
                trace.active = False
                after = point_telemetry(cpu)
                result = {"record": record, "trace": trace.rows, "before": before, "after": after,
                    "outer_start_ns": began, "outer_end_ns": ended,
                    "outer_thread_cpu_ns":cpu_ended-cpu_began,"escaped_timer_traceback":escaped,
                    "outer_usage":{k:getattr(usage_after,k)-getattr(usage_before,k)
                                   for k in ("ru_minflt","ru_majflt","ru_nvcsw","ru_nivcsw")},
                    "pmu": difference(counters_before,counters_after), "pmu_errors": list(pmu.errors)}
            elif m["action"] == "close":
                result = {"runtime": verify_runtime("AVX", require_loaded=True),
                          "options": options_snapshot(active), "pmu_errors": pmu.errors}
                pmu.close()
                stop = True
            else:
                raise ValueError("Unknown worker action")
            reply = {"ok": True, "result": safe_json(result)}
        except Exception as exc:
            reply = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        output.write(json.dumps(reply, allow_nan=False, separators=(",", ":"))+"\n")
        if stop:
            break


class Client:
    def __init__(self, mode, kind, spec, generated, events):
        env = os.environ.copy() | spec["env"]
        env["PYTHONPATH"] = str(ROOT)+os.pathsep+env.get("PYTHONPATH", "")
        env.update({k:"1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
        generated.mkdir(parents=True, exist_ok=True)
        self.log = (generated/"worker.log").open("w")
        self.process = subprocess.Popen([spec["python"], "-u", "-m", "experiments.cpu_latency.engineering.profile", "--worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.metadata = self.call({"action":"initialize", "mode":mode, "kind":kind,
                                   "events":events, "generated":str(generated)})
        if not self.metadata["ok"]:
            self.process.terminate()
            self.process.wait(timeout=10)
            self.log.close()
            raise RuntimeError(str(self.metadata))

    def call(self, message):
        began = time.perf_counter_ns()
        self.process.stdin.write(canonical(message)+"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Worker exited; log "+self.log.name)
        return json.loads(line) | {"rpc_ns":time.perf_counter_ns()-began}

    def close(self):
        result = self.call({"action":"close"}) if self.process.poll() is None else {"ok":False}
        self.process.wait(timeout=10)
        self.log.close()
        return result


def run(args):
    from experiments.shared_face.workers import runtime_provenance
    from experiments.execution_tail import audit
    from experiments.refinement_latency.engineering.native_profile import snapshot_sources
    if args.out.exists():
        raise FileExistsError(args.out)
    if platform.system() != "Linux" or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Run serially on the registered pinned Linux core")
    source_hashes = snapshot_sources(args.source/"registration.json")
    samples, provenance = fixtures(args.source)
    runtime = runtime_provenance(args.runtimes)
    tasks = schedule(len(samples))
    args.out.mkdir(parents=True)
    write(args.out/"registration.json", {"scope":__doc__, "source":provenance, "sources":source_hashes,
        "engineering_sources":{p.name:digest(p) for p in (HERE/"profile.py",HERE/"perf.py",HERE/"protocol.md")},
        "samples":[s["sample"] for s in samples], "schedule":tasks, "runtime":runtime,
        "events":args.events, "expected_requests":1728, "platform":platform.platform(),
        "affinity":sorted(os.sched_getaffinity(0)), "normal_gc":gc.isenabled()})
    clients, after, failures, count = {}, {}, [], 0
    try:
        for mode in MODES:
            for kind in KINDS:
                clients[(mode,kind)] = Client(mode,kind,runtime["specification"]["current"],
                    args.generated/mode/kind,args.events)
        write(args.out/"setup.json", {m+"/"+k:c.metadata for (m,k),c in clients.items()})
        with gzip.open(args.out/"observations.jsonl.gz", "wt", compresslevel=6) as f:
            for task in tasks:
                sample = samples[task["fixture"]]
                for mode in task["modes"]:
                    pair = {}
                    for kind in task["kinds"]:
                        reply = clients[(mode,kind)].call({"action":"request", "source":sample["source"]})
                        comparison = audit.compare(sample["reference"][mode],reply["result"]["record"]) if reply["ok"] else None
                        complete_source_match = (audit.output_hash(sample["reference"][mode]) ==
                            audit.output_hash(reply["result"]["record"])) if reply["ok"] else False
                        row = task | {"mode":mode,"kind":kind,"sample":sample["sample"],
                                      "reply":reply,"source_comparison":comparison,
                                      "complete_source_nontiming_match":complete_source_match}
                        f.write(canonical(row)+"\n")
                        count += 1
                        if comparison is None or not comparison["bitwise"] or not complete_source_match:
                            failures.append({"pass":task["pass"],"fixture":task["fixture"],"mode":mode,"kind":kind})
                        pair[kind] = reply
                    if all(r["ok"] for r in pair.values()):
                        if audit.output_hash(pair["plain"]["result"]["record"]) != audit.output_hash(pair["instrumented"]["result"]["record"]):
                            failures.append({"pass":task["pass"],"fixture":task["fixture"],"mode":mode,"error":"instrumentation changed complete output"})
                if (task["fixture"]+1)%12 == 0:
                    print(f"profile pass={task['pass']} fixture={task['fixture']} retained_requests={count}", flush=True)
    finally:
        for (mode,kind),client in clients.items():
            try:
                after[mode+"/"+kind] = client.close()
            except Exception as exc:
                after[mode+"/"+kind] = {"ok":False,"error":str(exc),"traceback":traceback.format_exc()}
                if client.process.poll() is None:
                    client.process.terminate()
                    client.process.wait(timeout=10)
                client.log.close()
        write(args.out/"completion.json", {"submitted_requests":count,"workers":after,"failures":failures})
    unchanged = snapshot_sources(args.source/"registration.json") == source_hashes
    options_same = all(v["ok"] and v["result"]["options"] == clients[tuple(key.split("/"))].metadata["result"]["options"] for key,v in after.items())
    write(args.out/"summary.json", {"scope":__doc__, "requests":count,"expected_requests":1728,
        "numerically_valid":count == 1728 and not failures and unchanged and options_same,
        "numerical_failures":failures,"sources_unchanged":unchanged,"options_unchanged":options_same,
        "registration_sha256":digest(args.out/"registration.json"),
        "raw_sha256":digest(args.out/"observations.jsonl.gz"),
        "interpretation":"Instrumentation overhead remains included; no formal 5ms or performance admission claim"})


def self_test():
    rows = schedule()
    assert len(rows)*6 == 1728
    for i in range(48):
        seen = [r for r in rows if r["fixture"] == i]
        assert len({tuple(r["modes"]) for r in seen}) == 6
        assert Counter(tuple(r["kinds"]) for r in seen) == {KINDS:3,KINDS[::-1]:3}
    assert difference(None,None) is None
    before = {"enabled_ns":100,"running_ns":50,"raw":{"cycles":5}}
    after = {"enabled_ns":300,"running_ns":150,"raw":{"cycles":25}}
    d = difference(before,after)
    assert d["raw"]["cycles"] == 20 and d["scaled"]["cycles"] == 40 and not d["usable_fraction"]
    pmu = Group("none")
    trace = Trace(pmu)
    trace.active = True
    calls = []
    fn = Call(lambda value:calls.append(value) or value,trace,"test")
    # RUSAGE_THREAD is Linux-only; scheduling/PMU parsing tests work elsewhere.
    if hasattr(resource,"RUSAGE_THREAD"):
        assert fn(7) == 7 and calls == [7] and len(trace.rows) == 1
        try:
            trace.call("fail",lambda:1/0)
        except ZeroDivisionError:
            pass
        assert trace.rows[-1]["error"] and not trace.stack
    print("profile scheduling, explicit missing counters, multiplex accounting and call preservation passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--source",type=Path,default=ROOT/"experiments/shared_face/data")
    p.add_argument("--runtimes",type=Path)
    p.add_argument("--generated",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--events",choices=GROUPS,default="compute")
    args = p.parse_args()
    if args.worker:
        worker()
    elif args.self_test:
        self_test()
    else:
        if any(v is None for v in (args.runtimes,args.generated,args.out)):
            p.error("--runtimes, --generated and --out are required")
        run(args)


if __name__ == "__main__":
    main()

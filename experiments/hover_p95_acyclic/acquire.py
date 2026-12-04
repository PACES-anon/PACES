"""Interleave the optimized and reference second-release policies with unrestricted PACES and fixed SQP."""
import argparse
import gc
import gzip
import json
import os
from pathlib import Path
import subprocess
from time import time_ns

from experiments.fixed_nmpc import design
from experiments.hover_free_first import acquire as prior
from experiments.gc_lifetime_confirmation import run as native
from experiments.hover_install_tick import acquire as clock
from experiments.hover_transition_audit import design as cohort
from experiments.rental_hover_repeat.frozen_inputs import digest, read, write
from experiments.strict_runtime.bootstrap import LeanController


HERE = Path(__file__).resolve().parent
ARMS = ("paces", "second_30", "optimized", "fixed_refined")
STARTS_SHA256 = prior.STARTS_SHA256


def reference_arm(mode):
    return "fixed_refined" if mode == "fixed_refined" else "paces"


def worker(mode):
    from experiments.gc_lifetime_confirmation import factory
    if mode == "second_30":
        from experiments.hover_p95 import backend
    else:
        from . import backend
    original = factory.prior.make_controller

    def attach(mode, config, generated):
        controller = original(mode, config, generated)
        if mode != "paces" or type(controller) is not LeanController:
            raise ValueError("The single-release modification requires the registered strict PACES")
        controller.__class__ = prior.SecondReleaseController
        controller.metadata["restricted_release_tick"] = design.PERIOD
        replacement = backend.install(controller, generated)
        return controller if replacement is None else replacement

    factory.prior.make_controller = attach
    clock.worker()


class SecondPolicyWorker(native.Worker):
    def __init__(self, spec, generated, config, hop, mode):
        generated.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy() | spec["env"] | dict(PACES_INSTALL_POLICY="actual", PACES_INSTALL_PREDICT="1",
              PACES_INSTALL_FAST="0", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        self.log = (generated/"worker.log").open("w")
        self.process = subprocess.Popen([spec["python"], "-Bu", "-m", __package__+".acquire", "worker", "--mode", mode],
                  env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        self.metadata = self._result(dict(action="initialize", mode="paces", config=config,
                                         generated=str(generated), hop=str(hop)))


def schedule(starts):
    by_id = {s["start_id"]:s for s in starts}
    return [task | by_id[task["start_id"]] | dict(case_id=task["start_id"]+"_"+task["condition"],
                   horizon=30 if task["mode"] == "fixed_refined" else None)
            for task in cohort.task_order(starts, ARMS)]


def acquire(args):
    old = args.campaign/"data"
    source = native.check_registration(old)
    if (source["sources"] != native.source_map() or len(source["sources"]) != 721
            or set(os.sched_getaffinity(0)) != set(source["affinity"]) or not gc.isenabled()
            or digest(args.starts) != STARTS_SHA256):
        raise ValueError("Registered inputs, numerical sources or measurement runtime differ")
    tasks = schedule(read(args.starts)["starts"])
    if len(tasks) != 768:
        raise ValueError("Expected 768 flights")
    if args.smoke:
        tasks = [t for t in schedule(cohort.registered()["starts"][:1])
                 if t["phase"] == "primary" and t["budget_ms"] == 50 and t["condition"] == "nominal"]
    elif args.protocol is None:
        raise ValueError("Supply the predeclared study protocol")
    args.out.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), Path(prior.__file__), Path(clock.__file__), Path(cohort.__file__),
             Path(clock.__file__).with_name("prediction.py"), *sorted(HERE.glob("*.c")), HERE/"backend.py", HERE/"binding.py", HERE/"watch_cpu.py",
             *sorted(HERE.glob("*.h")), HERE.parent/"hover_p95/backend.py",
             HERE.parent/"hover_p95/forward.c", HERE.parent/"hover_p95/interval.c",
             *[HERE.parent/"hover_p95_next"/name for name in
               ("backend.py", "adjoints.c", "inverse.c", "binding.py")]]
    bindings = {str(p.relative_to(HERE.parents[1])):digest(p) for p in paths}
    reg = dict(policy="actual", prediction=True, modes=list(ARMS), tasks=tasks, expected_episodes=len(tasks),
               smoke=args.smoke, independent_inputs_sha256=digest(args.starts), release_sources=bindings,
               protocol_sha256=digest(args.protocol) if args.protocol else None,
               archived_registration_sha256=digest(old/"registration.json"), affinity=source["affinity"],
               service="measured forecast plus complete request, including restriction dispatch, certification and queue validation")
    write(args.out/"registration.json",reg)
    baseline = read(old/"immediate/setup.json")
    reference = source["runtime"]["specification"]["current"]
    config = source["declaration"]["config"]
    active, setup, closed, archives = {}, {}, {}, []
    try:
        for mode in ARMS:
            cache = args.generated/mode
            if mode in ("second_30", "optimized"):
                active[mode] = SecondPolicyWorker(reference,cache,config,args.hop,mode)
            else:
                active[mode] = clock.Worker(reference,cache,mode,config,args.hop,"actual",True)
            setup[mode] = active[mode].metadata
            numerical_arm = reference_arm(mode)
            for key in ("affinity","actual_options","gc_threshold","worker_dependency_sha256"):
                if setup[mode][key] != baseline[numerical_arm][key]:
                    raise ValueError(f"Changed {mode} {key}")
        write(args.out/"host-context.json", {
            "parent_pid": os.getpid(),
            "parent_cgroup": Path("/proc/self/cgroup").read_text(),
            "worker_cgroups": {mode: {"pid": client.process.pid,
                "cgroup": Path(f"/proc/{client.process.pid}/cgroup").read_text()}
                for mode, client in active.items()},
        })
        write(args.out/"setup.json",setup)
        start_ns = time_ns()
        print(f"First flight window opens at Unix ns {start_ns}", flush=True)
        for i in range(0,len(tasks),8):
            group = tasks[i:i+8]
            path = args.out/f"episodes-{i//8:03}.jsonl.gz"
            with gzip.open(path,"xt",compresslevel=3) as stream:
                for task in group:
                    ep = active[task["mode"]].episode(task["x0"],task["condition"],task["budget_ms"])
                    stream.write(json.dumps(ep | task,allow_nan=False,separators=(",",":"))+"\n")
            archives.append(dict(file=path.name,episodes=len(group),sha256=digest(path)))
            print(f"{i+len(group)}/{len(tasks)}",flush=True)
        end_ns = time_ns()
        print(f"Last flight window closes at Unix ns {end_ns}", flush=True)
    finally:
        for mode, client in active.items():
            closed[mode] = client.close()
            client.log.close()
        write(args.out/"close.json",closed)
    for mode in ARMS:
        if setup[mode]["actual_options"] != closed[mode]["actual_options"]:
            raise ValueError("Solver options changed during measurement")
    if any(digest(HERE.parents[1]/k) != v for k,v in bindings.items()):
        raise ValueError("Measurement source changed during capture")
    write(args.out/"manifest.json",dict(episodes=len(tasks),archives=archives,
          flight_window_unix_ns=[start_ns, end_ns], host_context_sha256=digest(args.out/"host-context.json"),
          registration_sha256=digest(args.out/"registration.json"),setup_sha256=digest(args.out/"setup.json"),
          close_sha256=digest(args.out/"close.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="action", required=True)
    worker_command = modes.add_parser("worker")
    worker_command.add_argument("--mode", choices=("second_30", "optimized"), required=True)
    command = modes.add_parser("measure")
    for key in ("campaign","starts","hop","generated","out"):
        command.add_argument("--"+key,type=Path,required=True)
    command.add_argument("--protocol",type=Path)
    command.add_argument("--smoke",action="store_true")
    a = p.parse_args()
    if a.action == "worker":
        worker(a.mode)
    else:
        acquire(a)

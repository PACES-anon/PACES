"""Serial, persistent isolated runtimes; complete episodes execute in workers.

All four arms use the same attested AVX dependency in separate processes.
The prior arm is frozen shared-face PACES, not its GENERIC comparator. No IPC occurs between a physical release and its motor
installation: a worker runs the unchanged complete simulation and returns the
whole episode. Offline same-input requests separately retain round-trip timing.
"""
import atexit
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = "ALGORITHM_LATENCY_WORKER_RUNTIMES"
LIVE = []


def process_state():
    """Outside timing: record the worker's actual GC and scheduling state."""
    return {"pid":os.getpid(),
            "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
            "gc_enabled":gc.isenabled(), "gc_threshold":list(gc.get_threshold()),
            "thread_environment":{key:os.environ.get(key) for key in
                ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_provenance(path=None):
    """Bind all four arms to the same already-attested AVX runtime."""
    from experiments.dispatch_latency.workers import runtime_provenance as previous
    selected = path or os.environ.get(ENVIRONMENT) or os.environ["DISPATCH_WORKER_RUNTIMES"]
    recorded = previous(selected)
    current = recorded["dependencies"]["current"]
    if current["runtime"].get("hpipm_target") != "AVX":
        raise ValueError("Algorithm-latency comparisons require the current AVX runtime")
    return {"schema":1, "specification_sha256":recorded["specification_sha256"],
            "specification":{"current":recorded["specification"]["current"]},
            "dependencies":{"current":current},
            "timing_scope":"All arms share AVX; complete episodes execute inside separate workers without within-episode IPC",
            "runtime_selection":"Only current AVX is used; the GENERIC entry of the build specification is never loaded"}


def role_for(mode):
    if mode not in ("full", "paces", "previous_paces", "fixed_refined"):
        raise ValueError("Unregistered worker arm")
    return "current"


class Worker:
    def __init__(self, mode, config, generated, hop=None, provenance=None):
        self.mode = mode
        self.provenance = runtime_provenance() if provenance is None else provenance
        role = role_for(mode)
        spec = self.provenance["specification"][role]
        environment = os.environ.copy()
        environment.update(spec["env"])
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment["PYTHONPATH"]
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[key] = "1"
        directory = Path(generated)/"worker_logs"
        directory.mkdir(parents=True, exist_ok=True)
        self.log = (directory/(mode+".log")).open("a")
        self.process = subprocess.Popen([spec["python"], "-u", "-m", "experiments.algorithm_latency.workers"],
            cwd=ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        self.restore_pending = False
        self.close_metadata = None
        LIVE.append(self)
        try:
            result = self._rpc({"action":"initialize", "mode":mode, "config":config,
                "generated":str((Path(generated)/"isolated"/role/mode).resolve()), "hop":str(Path(hop).resolve()) if hop else None,
                "runtime_role":role, "dependency_sha256":self.provenance["dependencies"][role]["sha256"]})
            self.metadata = result["metadata"]
        except BaseException:
            self.close()
            raise

    def _rpc(self, message):
        from experiments.fixed_nmpc.run import safe_json
        before = perf_counter_ns()
        self.process.stdin.write(json.dumps(safe_json(message), allow_nan=False, separators=(",", ":"))+"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        roundtrip = perf_counter_ns()-before
        if not line:
            raise RuntimeError(f"{self.mode} worker exited ({self.process.poll()}); see {self.log.name}")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f"{self.mode} worker: {reply.get('error')}\n{reply.get('traceback','')}")
        return reply["result"] | {"worker_roundtrip_ns":roundtrip}

    def reset(self):
        self.restore_pending = False
        return self._rpc({"action":"reset"})

    @property
    def previous(self):
        raise AttributeError("Only explicit offline fixture restoration is supported")

    @previous.setter
    def previous(self, value):
        self.previous_value = None if value is None else np.asarray(value).tolist()
        self.restore_pending = True

    def timed_request(self, state, elapsed):
        message = {"action":"request", "state":state, "elapsed":elapsed,
                   "restore_previous":self.restore_pending}
        if self.restore_pending:
            message["previous"] = self.previous_value
        self.restore_pending = False
        return self._rpc(message)

    def episode(self, state, condition, budget_ms, immediate=False):
        return self._rpc({"action":"episode", "state":state, "condition":condition,
                          "budget_ms":budget_ms, "immediate":immediate})

    def close(self):
        if self.log.closed:
            return self.close_metadata
        if self.process.poll() is None:
            try:
                self.close_metadata = self._rpc({"action":"close"})
            except (BrokenPipeError, OSError, RuntimeError):
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()
        if self in LIVE:
            LIVE.remove(self)
        return self.close_metadata


def close_all():
    for worker in list(LIVE):
        worker.close()


atexit.register(close_all)


def main():
    # Keep a dedicated protocol descriptor; C/Fortran solver stdout and Python
    # diagnostics are redirected to stderr so they cannot corrupt JSON frames.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc import run as physical
    from .controller import make_controller
    from experiments.dispatch_latency.runtime import verify_runtime
    active = None
    plant = None
    for line in sys.stdin:
        stop = False
        message = None
        try:
            message = json.loads(line)
            action = message["action"]
            if action == "initialize":
                if active is not None:
                    raise RuntimeError("Cannot change a worker runtime after initialization")
                dependency = os.environ["FIXED_NMPC_DEPENDENCIES"]
                if digest(dependency) != message["dependency_sha256"]:
                    raise ValueError("Worker dependency manifest differs from registration")
                if message["runtime_role"] != "current":
                    raise ValueError("Every algorithm-latency arm must use the same AVX runtime")
                target = "AVX"
                verify_runtime(target, require_loaded=False)
                active = make_controller(message["mode"], message["config"], Path(message["generated"]))
                runtime = verify_runtime(target, require_loaded=True)
                if message["hop"]:
                    plant = physical.physical.plant(Path(message["hop"]))
                result = {"metadata": active.metadata | {"worker_runtime_role":message["runtime_role"],
                    "worker_dependency_sha256":digest(dependency), "worker_pid":os.getpid(),
                    "worker_affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                    "worker_threads":{key:os.environ.get(key) for key in
                                      ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                    "worker_isolation":"Dedicated process; no other runtime dynamically loaded",
                    "worker_process_state":process_state(),
                    "worker_runtime_attestation":runtime}}
            elif action == "reset":
                active.reset()
                result = {}
            elif action == "request":
                if message["restore_previous"]:
                    active.previous = None if message["previous"] is None else np.asarray(message["previous"],dtype=float)
                result = timer.timed_request(active, message["state"], message["elapsed"])
            elif action == "episode":
                if plant is None:
                    raise RuntimeError("Physical worker was initialized without a plant")
                active.reset()
                result = physical.simulate(plant, lambda state,elapsed:timer.timed_request(active,state,elapsed),
                    np.asarray(message["state"],dtype=float), message["condition"], message["budget_ms"],
                    immediate=message["immediate"])
            elif action == "close":
                stop = True
                result = {"process_state":process_state(),
                          "runtime_attestation":verify_runtime("AVX",require_loaded=True),
                          "dependency_sha256":digest(os.environ["FIXED_NMPC_DEPENDENCIES"])}
            else:
                raise ValueError("Unknown worker operation")
            reply = {"ok":True, "result":physical.safe_json(result)}
        except Exception as exc:
            reply = {"ok":False, "error":str(exc), "traceback":traceback.format_exc()}
        output.write(json.dumps(reply, allow_nan=False, separators=(",", ":"))+"\n")
        # Do not retain the preceding complete physical trace during the next
        # episode. This releases references only; normal GC is not invoked.
        if "result" in locals():
            del result
        del reply, message
        if stop:
            break


if __name__ == "__main__":
    main()

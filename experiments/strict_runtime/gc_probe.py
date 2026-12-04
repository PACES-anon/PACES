"""Recover the historical GC interval; trace naturally occurring GC in engineering replays."""

import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "experiments/strict_latency/rental/data"
CASE = dict(case_id="new_18_nominal", mode="paces", phase="primary", budget_ms=100)


def read(path):
    return json.loads(path.read_text())


def load_incident(data):
    """Bind the input to the registered schedule and hashed shard, rather than a row number alone."""
    registered = read(data / "registration.json")
    manifest = read(data / "measured/manifest.json")
    reg_hash = hashlib.sha256((data / "registration.json").read_bytes()).hexdigest()
    if manifest["registration_sha256"] != reg_hash or not manifest["run_completed"]:
        raise ValueError("Unverified measured registration")
    indexes = [
        i
        for i, t in enumerate(registered["schedules"]["measured"])
        if all(t[k] == val for k, val in CASE.items())
    ]
    (index,) = indexes
    offset = index
    for shard in manifest["archives"]:
        if offset < shard["episodes"]:
            break
        offset -= shard["episodes"]
    else:
        raise ValueError("Registered case has no shard")
    path = data / "measured" / shard["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != shard["sha256"]:
        raise ValueError("Wrong physical replay shard hash")
    with gzip.open(path, "rt") as stream:
        episode = next(row for i, row in enumerate(map(json.loads, stream)) if i == offset)
    if any(episode[k] != val for k, val in CASE.items()):
        raise ValueError("Wrong episode")
    (plan,) = [p for p in episode["plans"] if p["cycle"] == 2]
    (trace,) = plan["search_trace"]
    bootstrap = trace["certification_scheduler"]["bootstrap_ns"]
    elapsed = plan["wall_ns"]
    pause = plan["gc_generation_ns"][2]
    if (
        plan["gc_collections"] != [0, 0, 1]
        or trace["free_attempts"] != 1
        or trace["certification_scheduler"]["cold_start"]
    ):
        raise ValueError("Unexpected archive trace")
    partial = dict(
        case=CASE,
        cycle=2,
        registered_schedule_index=index,
        shard=shard["file"],
        sha256=shard["sha256"],
        delivery_status=plan["delivery_status"],
        free_bootstrap_targets=[h for h in trace["horizons"] if h != trace["order"][0]],
        wall_ns=elapsed,
        gc_generation_ns=plan["gc_generation_ns"],
        collected=plan["gc_collected_objects"],
        thread_cpu_ns=plan["thread_cpu_ns"],
        context_switches=[
            plan["voluntary_context_switches"],
            plan["involuntary_context_switches"],
        ],
        search_ns=plan["policy_component_ns"]["search"],
        sqp_refine_ns=plan["policy_component_ns"]["refine"],
        witness_ns=trace["certificate_components_ns"]["witness_generation_ns"],
        free_bootstrap_ns=bootstrap,
        free_bootstrap_gc_overlap_at_least_ns=max(0, bootstrap + pause - elapsed),
        free_bootstrap_gc_overlap_at_most_ns=min(bootstrap, pause),
        scope="Archived aggregate timers identify the single free-proposal bootstrap. No historical Python stack or allocator event was recorded.",
    )
    return registered, episode, plan, partial


class Observer:
    """Bounded stack samples in a diagnostic process only. Never retain frame objects."""

    def __init__(self, generation):
        self.generation = generation
        self.current = None
        self.began = None
        self.samples = []
        self.counts = Counter()
        self.unsampled = 0

    def __call__(self, phase, info):
        if self.current is None or info["generation"] < self.generation:
            return
        generation = info["generation"]
        if phase == "start":
            self.counts[generation] += 1
            if len(self.samples) >= 256:
                self.unsampled += 1
                return
            began = perf_counter_ns()
            frames = []
            f = sys._getframe(1)
            while f is not None and len(frames) < 30:
                code = f.f_code
                frames.append(
                    (
                        f.f_globals.get("__name__", ""),
                        code.co_name,
                        f.f_lineno,
                        f.f_lasti,
                    )
                )
                f = f.f_back
            self.began = (began, generation, self.current, frames)
        elif phase == "stop" and self.began is not None:
            began, gen, label, frames = self.began
            self.samples.append(
                dict(
                    phase=label,
                    generation=gen,
                    duration_ns=perf_counter_ns() - began,
                    collected=info["collected"],
                    uncollectable=info["uncollectable"],
                    frames_inner_first=frames,
                )
            )
            self.began = None

    def __enter__(self):
        if not gc.isenabled():
            raise RuntimeError("Ordinary enabled GC required")
        self.thresholds = gc.get_threshold()
        gc.callbacks.append(self)
        return self

    def __exit__(self, *_):
        gc.callbacks.remove(self)
        if not gc.isenabled() or gc.get_threshold() != self.thresholds:
            raise RuntimeError("GC configuration changed during engineering run")

    def report(self):
        return dict(
            observations=dict(self.counts),
            unsampled=self.unsampled,
            samples=self.samples,
            gc_threshold=self.thresholds,
            stack_fields=["module", "function", "source_line", "instruction_offset"],
        )


def replay_bootstrap(args, registered, plan, observer):
    """Build the same model and run only the warm free-proposal batch at the incident input."""
    import numpy as np
    from experiments.certificate_budget.witness import (
        install_native_witnesses,
        release_native_witnesses,
    )
    from experiments.fixed_nmpc import backend as physical
    from experiments.nonlinear_screen import bounds, controller
    from experiments.runtime_tail.native_backend import NativeFlight
    from experiments.shared_face.engineering.bounder import NativeBounds

    native = NativeFlight(args.generated, pointer_mode="address", output_mode="arrays")
    bounder = NativeBounds(
        args.generated,
        bound_engine="multirhs",
        stop_on_exclusion=True,
        pointer_mode="address",
    )
    if not install_native_witnesses(bounder):
        raise RuntimeError("Frozen forward multiplier capture missing")
    config = registered["declaration"]["config"]
    if config["nominal_tail"] != "zero":
        raise ValueError("Unsupported nominal policy")
    observed = physical.relative(np.array(plan["state"], dtype=float)) + physical.GOAL
    nominal = controller.extend_controls(
        np.asarray(plan["previous_controls"]), config["n_max"], plan["elapsed_stages"]
    )
    if not np.array_equal(nominal, np.asarray(plan["initial_controls"])):
        raise ValueError("Input preparation differs from archived warm shift")
    nominal_x = native.rollout(observed, nominal)
    a, b, d = native.linearize(nominal_x, nominal)
    case = native.case
    trace = plan["search_trace"][0]
    horizons = [n for n in trace["horizons"] if n != trace["order"][0]]
    if len(horizons) != trace["certification_scheduler"]["initial_free_targets"]:
        raise ValueError("Cannot recover warm bootstrap target set")
    recorded_lowers = {
        row["horizon"]: row["lower"]
        for row in trace["bound_evaluations"]
        if row["kind"] == "verified_free_dual"
    }
    from experiments.certificate_reuse.controller import RequestVerifier
    from experiments.strict_latency.interval_bounds import prepare

    verifier = RequestVerifier(prepare(args.generated / "interval", variant="neighbors"))
    digest = None
    discrepancies = {}
    with observer:
        for repeat in range(args.repeats):
            model = bounds.LocalQuadraticModel(
                a,
                b,
                d,
                observed,
                physical.GOAL,
                case.q,
                case.r,
                case.qf,
                case.umin,
                case.umax,
                config["arrival_price"],
            )
            observer.current = ("archived_free_batch", repeat)
            try:
                result = bounder.evaluate(model, horizons, face_passes=0)
                proxies = [float(bounder._free_cache[n][1]) for n in horizons]
            finally:
                observer.current = None
            if not np.isfinite(proxies).all() or any(result["status"]):
                raise ArithmeticError("Failed free batch")
            current = hashlib.sha256(np.asarray(proxies, dtype="<f8").tobytes()).hexdigest()
            if repeat == 0:
                digest = current
                verifier.begin()
                try:
                    for n, expected in recorded_lowers.items():
                        v = verifier.lower(model, bounder.forward.multipliers[n], horizon=n)
                        if not v.usable:
                            raise ArithmeticError(f"Unknown interval at horizon {n}")
                        discrepancies[n] = float(v.lower) - expected
                finally:
                    verifier.finish()
            elif current != digest:
                raise ValueError("Free-proposal replay is not deterministic")
            release_native_witnesses(bounder)
    return dict(
        targets=horizons,
        repeats=args.repeats,
        proposal_sha256=digest,
        replay_minus_rental_lower_bounds=discrepancies,
        collector=observer.report(),
        scope="Engineering bootstrap replay at the archived state, warm input sequence, shift and target set. Process heap history differs from the original. Stack snapshots record this replay only.",
    )


def replay_worker(args, registered, plan, observer):
    """Run same scheduled prior PACES episodes in sequence, then restore the exact incident input."""
    import numpy as np
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc import run as physical
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.strict_latency.factory import make_controller
    import experiments.strict_latency.run  # same inherited worker module graph

    os.sched_setaffinity(0, {args.cpu})
    verify_runtime("AVX", require_loaded=False)
    ctl = make_controller("paces", registered["declaration"]["config"], args.generated)
    f = physical.physical.plant(args.deployment / "hop")
    verify_runtime("AVX", require_loaded=True)
    sequence = [t for t in registered["schedules"]["measured"] if t["mode"] == "paces"]

    def run_task(task):
        ctl.reset()
        call_number = 0

        def call(state, elapsed):
            nonlocal call_number
            observer.current = (
                "simulated_request",
                task["case_id"],
                task["phase"],
                task["budget_ms"],
                call_number,
            )
            call_number += 1
            try:
                return timer.timed_request(ctl, state, elapsed)
            finally:
                observer.current = None

        # Simulate the complete episode. A delayed trajectory can differ when its measured timings change.
        return physical.simulate(
            f,
            call,
            np.asarray(task["x0"], dtype=float),
            task["condition"],
            task["budget_ms"],
        )

    count = 0
    output_counts = Counter()
    with observer:
        for task in sequence:
            result = run_task(task)
            count += 1
            # Mirror the large transient heap used to serialize each complete reply.
            reply = {"ok": True, "result": physical.safe_json(result)}
            json.dumps(reply, allow_nan=False, separators=(",", ":"))
            del reply, result
            if all(task[k] == v for k, v in CASE.items()):
                break
        for repeat in range(args.repeats):
            ctl.reset()
            ctl.previous = np.asarray(plan["previous_controls"], dtype=float)
            observer.current = ("restored_exact_incident", repeat)
            try:
                r = timer.timed_request(ctl, plan["state"], plan["elapsed_stages"])
            finally:
                observer.current = None
            for key in ("T", "J", "queue", "raw_queue", "raw_controls"):
                if not np.array_equal(np.asarray(r[key]), np.asarray(plan[key])):
                    raise ValueError(f"Archived {key} differs on restored input")
            output_counts[r["T"]] += 1
    return dict(
        preceding_and_target_episodes=count,
        complete_output_matches=sum(output_counts.values()),
        collector=observer.report(),
        scope="Engineering instrumentation in a native worker. Previous workload uses the registered episode order; IPC and random heap history are not reconstructed. Actual trigger stacks pertain only to this invocation.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["incident", "free-batch", "worker", "worker-child"])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--generated", type=Path)
    p.add_argument("--deployment", type=Path)
    p.add_argument("--cpu", type=int, default=23)
    p.add_argument("--repeats", type=int, default=128)
    p.add_argument("--min-generation", type=int, choices=[0, 1, 2], default=2)
    a = p.parse_args()
    if a.out.exists() or a.repeats < 1:
        raise ValueError("Use a fresh output path and at least one repeat")
    if a.mode != "incident" and not a.generated:
        p.error("A preparation directory is required for native kernels")
    if a.mode.startswith("worker") and not a.deployment:
        p.error("Native worker mode requires the rental deployment root")
    if a.mode == "worker":
        spec = read(a.deployment / "native-avx/worker_runtimes.json")["current"]
        env = os.environ.copy() | spec["env"]
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[name] = "1"
        subprocess.run(
            [
                spec["python"],
                "-B",
                "-m",
                "experiments.strict_runtime.gc_probe",
                "worker-child",
                *sys.argv[2:],
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        return
    registered, episode, plan, incident = load_incident(a.data)
    # Release the large archival objects before probe construction; preserve read-only inputs.
    registered = {
        "declaration": registered["declaration"],
        "schedules": {"measured": [t for t in registered["schedules"]["measured"] if t["mode"] == "paces"]},
    }
    del episode
    report = dict(
        incident=incident,
        mode=a.mode,
        python=sys.version,
        platform=platform.platform(),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    observer = Observer(a.min_generation)
    if a.mode == "free-batch":
        report["replay"] = replay_bootstrap(a, registered, plan, observer)
    if a.mode == "worker-child":
        report["replay"] = replay_worker(a, registered, plan, observer)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

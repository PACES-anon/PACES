"""Replay the original episode stream through the native frozen worker entry point."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
TARGET = dict(case_id="new_18_nominal", phase="primary", budget_ms=100)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument(
        "--package",
        choices=("experiments.strict_runtime", "experiments.strict_latency"),
        default="experiments.strict_runtime",
    )
    parser.add_argument(
        "--modes", nargs="+", default=["paces", "previous_paces"], choices=("paces", "previous_paces")
    )
    a = parser.parse_args()
    os.sched_setaffinity(0, {a.cpu})
    a.root = a.root.resolve()
    a.data = a.data.resolve()
    a.out = a.out.resolve()
    a.generated = a.generated.resolve()
    if a.out.exists() or a.generated.exists() or len(set(a.modes)) != len(a.modes):
        raise ValueError("Fresh destinations and distinct modes required")
    registration = json.loads((a.data / "registration.json").read_text())
    runner = importlib.import_module(a.package + ".run")
    if (
        registration["sources"] != runner.source_map()
        or registration["declaration"]["factory"] != a.package + ".factory:make_controller"
        or registration["smoke"]
    ):
        raise ValueError("Controller package, source closure or original formal registration mismatch")
    spec = json.loads((a.root / "native-avx/worker_runtimes.json").read_text())["current"]
    if spec != registration["runtime"]["specification"]["current"]:
        raise ValueError("Native worker runtime specification differs from the measured registration")
    cutoff = max(
        i
        for i, t in enumerate(registration["schedules"]["measured"])
        if t["mode"] in a.modes and all(t[k] == v for k, v in TARGET.items())
    )
    tasks = [t for t in registration["schedules"]["measured"][: cutoff + 1] if t["mode"] in a.modes]
    counts = {m: sum(t["mode"] == m for t in tasks) for m in a.modes}
    if any(n != 74 for n in counts.values()):
        raise ValueError(f"Expected the original 74 episodes for each selected worker, got {counts}")
    a.out.mkdir(parents=True)
    a.generated.mkdir(parents=True)
    startup = a.out / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text(
        "from experiments.strict_runtime.engineering.gc_native_observer import install\ninstall()\n"
    )
    observer = Path(__file__).with_name("gc_native_observer.py")
    metadata = dict(
        engineering_only=True,
        original_data=str(a.data),
        source_registration_sha256=digest(a.data / "registration.json"),
        original_package=a.package,
        modes=a.modes,
        episode_counts=counts,
        cpu=a.cpu,
        additional_callback_source_sha256=digest(observer),
        driver_sha256=digest(__file__),
        change="Child startup imports the observer through sitecustomize. Full episode message and worker code are unchanged.",
        captured_stacks="Only natural generation-2 starts. Original callback presence locates the measured interval. Sampling begins after start, with overhead included in engineering timings.",
    )
    newreg = registration | {
        "schedules": {"measured": tasks},
        "expected_episodes": len(tasks),
        "engineering_gc_stream": metadata,
    }
    runner.write(a.out / "registration.json", newreg)
    # The unchanged parent cohort routine constructs the original Worker, invokes
    # all episode RPCs, streams full JSON replies and writes original raw archives.
    # Only per-child startup environment and the captured setup metadata change.
    original_worker = runner.Worker

    class ObservedWorker(original_worker):
        def __init__(self, spec, generated, mode, config, hop):
            env = spec["env"] | {
                "PACES_GC_STREAM_CAPTURE": str(a.out / f"{mode}-gc.json"),
                "PACES_GC_WORKER_MODULE": a.package + ".run",
                "PYTHONPATH": str(startup) + os.pathsep + spec["env"].get("PYTHONPATH", ""),
            }
            super().__init__(spec | {"env": env}, generated, mode, config, hop)
            self.metadata["engineering_generation2_observer"] = str(observer.relative_to(ROOT))

    engine = runner._engine
    saved_worker, saved_modes = engine.Worker, engine.MODES
    engine.Worker = ObservedWorker
    engine.MODES = tuple(a.modes)
    try:
        runner.measure_cohort(
            SimpleNamespace(out=a.out, generated=a.generated, hop=a.root / "hop"), newreg, "measured"
        )
    finally:
        engine.Worker = saved_worker
        engine.MODES = saved_modes
    mapped = {}
    for mode in a.modes:
        captures = json.loads((a.out / f"{mode}-gc.json").read_text())
        scheduled = [t for t in tasks if t["mode"] == mode]
        for event in captures["events"]:
            matched = [
                i
                for i, t in enumerate(scheduled)
                if event["mode"] == mode
                and event["budget_ms"] == t["budget_ms"]
                and event["condition"] == t["condition"]
                and event["initial_state"] == t["x0"]
            ]
            event["stream_episode_indices"] = matched
            event["stream_cases"] = [scheduled[i]["case_id"] for i in matched]
        mapped[mode] = captures
    runner.write(
        a.out / "gc_stack_summary.json",
        dict(
            metadata=metadata,
            workers=mapped,
            sources_unchanged=registration["sources"] == runner.source_map(),
            episode_archive="measured/manifest.json",
            timing_scope="Instrumented diagnostic. The formal result archive remains the original data directory.",
        ),
    )
    print(
        json.dumps(
            {
                "out": str(a.out),
                "episodes_per_worker": counts,
                "events": {m: len(v["events"]) for m, v in mapped.items()},
            }
        )
    )


if __name__ == "__main__":
    main()

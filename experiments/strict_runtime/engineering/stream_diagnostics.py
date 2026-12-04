"""Verify a streamed GC recurrence against its original registered formal request."""

import argparse
from pathlib import Path

from experiments.strict_runtime import audit, run
from .diagnostics import gc_event
from .gc_stream import TARGET


def require(condition, message):
    if not condition:
        raise ValueError(message)


def target_episode(directory, registration):
    """Exhaust the original loader so every shard hash and census is checked."""
    manifest = run.read(directory / "manifest.json")
    tasks = registration["schedules"]["measured"]
    require(manifest["registration_sha256"] == run.digest(directory.parent / "registration.json"),
            "Episode manifest registration mismatch")
    require(manifest["run_completed"] and manifest["error"] is None and not manifest["close_errors"],
            "Incomplete episode stream")
    require(manifest["episodes"] == manifest["expected_episodes"] == len(tasks),
            "Episode denominator mismatch")
    selected = []
    for index, (episode, task) in enumerate(zip(run.load_episodes(directory), tasks, strict=True)):
        require(all(episode.get(k) == v for k, v in task.items()), "Episode schedule mismatch")
        if episode["mode"] == "paces" and all(episode[k] == v for k, v in TARGET.items()):
            selected.append((index, episode))
    require(len(selected) == 1, "Expected one PACES target episode")
    index, episode = selected[0]
    plans = [p for p in episode["plans"] if p["cycle"] == 2]
    require(len(plans) == 1 and plans[0]["delivery_status"] == "on_time", "Target return unavailable")
    files = {"manifest.json": run.digest(directory / "manifest.json")}
    files.update({s["file"]: s["sha256"] for s in manifest["archives"]})
    return episode, plans[0], {"episode_index": index, "episode_sha256": audit.value_hash(episode),
                              "plan_sha256": audit.value_hash(plans[0]), "files": files}


def build(formal, stream):
    formal, stream = Path(formal), Path(stream)
    original = run.check_registration(formal)
    registration = run.read(stream / "registration.json")
    summary = run.read(stream / "gc_stack_summary.json")
    metadata = registration["engineering_gc_stream"]
    require(summary["metadata"] == metadata and summary["sources_unchanged"] is True,
            "Streaming summary metadata differs")
    require(metadata["source_registration_sha256"] == run.digest(formal / "registration.json")
            and metadata["original_package"] == "experiments.strict_runtime"
            and metadata["engineering_only"] is True, "Wrong source campaign")
    modes = metadata["modes"]
    require(set(modes) == {"paces", "previous_paces"}, "Expected both streaming workers")
    scheduled = original["schedules"]["measured"]
    cutoff = max(i for i, t in enumerate(scheduled)
                 if t["mode"] in modes and all(t[k] == v for k, v in TARGET.items()))
    tasks = [t for t in scheduled[:cutoff + 1] if t["mode"] in modes]
    expected = original | {"schedules": {"measured": tasks}, "expected_episodes": len(tasks),
                           "engineering_gc_stream": metadata}
    require(registration == expected and len(tasks) == 148, "Streaming registration changed")
    sources = {}
    for name, field in (("gc_stream.py", "driver_sha256"),
                        ("gc_native_observer.py", "additional_callback_source_sha256")):
        path = Path(__file__).with_name(name)
        sources[str(path.relative_to(run.ROOT))] = run.digest(path)
        require(sources[str(path.relative_to(run.ROOT))] == metadata[field], "Observer source mismatch")
    for mode in modes:
        raw = run.read(stream / f"{mode}-gc.json")
        require(raw["source_sha256"] == metadata["additional_callback_source_sha256"],
                "Captured observer source differs")
        worker_tasks = [t for t in tasks if t["mode"] == mode]
        require(len(worker_tasks) == metadata["episode_counts"][mode] == 74, "Worker census mismatch")
        for event in raw["events"]:
            indices = [i for i, t in enumerate(worker_tasks) if event["mode"] == mode
                       and event["budget_ms"] == t["budget_ms"]
                       and event["condition"] == t["condition"] and event["initial_state"] == t["x0"]]
            event["stream_episode_indices"] = indices
            event["stream_cases"] = [worker_tasks[i]["case_id"] for i in indices]
        require(raw == summary["workers"][mode], "Raw GC capture and mapped summary differ")

    original_episode, original_plan, original_binding = target_episode(formal / "measured", original)
    episode, plan, binding = target_episode(stream / "measured", registration)
    input_checks = {k: audit.same_numeric(original_plan[k], plan[k])
                    for k in ("state", "previous_controls")}
    input_checks["elapsed_stages"] = original_plan["elapsed_stages"] == plan["elapsed_stages"]
    input_checks["release_tick"] = original_plan["release_tick"] == plan["release_tick"]
    require(all(input_checks.values()), "Formal and instrumented target inputs differ")
    comparison = audit.compare(original_plan, plan)
    require(comparison["bitwise"], "Complete target output identity failed")
    events = [e for e in summary["workers"]["paces"]["events"]
              if e["stream_cases"] == [TARGET["case_id"]] and e["cycle"] == 2]
    require(len(events) == 1, "Expected one captured target collection")
    event = events[0]
    require(event["phase"] == "inside_original_gc_observation" and event["original_timer_callback_active"]
            and event["timed_request_frame"] and not event["assigned_wall_field"]
            and event["initial_state"] == episode["x0"] == original_episode["x0"]
            and event["budget_ms"] == TARGET["budget_ms"], "Target event timing window differs")
    require(plan["gc_collections"][2] == 1 and event["collected"] == plan["gc_collected_objects"][2]
            and event["uncollectable"] == plan["gc_uncollectable_objects"][2], "Collector counters differ")
    observed, original_gc = event["observed_ns"], plan["gc_generation_ns"][2]
    require(0 <= original_gc <= observed <= plan["wall_ns"], "Invalid nested GC durations")
    key = [TARGET["case_id"], 2]
    inputs = {k: plan[k] for k in ("state", "previous_controls", "elapsed_stages")}
    files = {name: run.digest(stream / name) for name in
             ("registration.json", "gc_stack_summary.json", "paces-gc.json", "previous_paces-gc.json")}
    return {"schema": 1, "verified": True, "target": TARGET | {"mode": "paces", "cycle": 2},
            "source_registration_sha256": run.digest(formal / "registration.json"),
            "formal": original_binding, "stream": binding, "stream_files": files,
            "input_checks": input_checks, "complete_input_sha256": audit.value_hash(inputs),
            "complete_output_comparison": comparison,
            "formal_timing": gc_event(original_plan, key), "stream_timing": gc_event(plan, key),
            "captured_event": event, "observer_minus_original_gc_ns": observed - original_gc,
            "diagnostic_sources": sources | {str(Path(__file__).relative_to(run.ROOT)): run.digest(__file__),
                str(Path(audit._core.__file__).relative_to(run.ROOT)): run.digest(audit._core.__file__),
                str(Path(__file__).with_name("diagnostics.py").relative_to(run.ROOT)):
                    run.digest(Path(__file__).with_name("diagnostics.py"))},
            "scope": "Recorded input/output identity and natural-event location. No native solver rerun. "
                "The observer window includes stack capture and f_locals access before the original GC callback. "
                "Frame-local synchronization may change object lifetimes and later collection timing. "
                "The window difference includes callback boundaries and cannot establish uninstrumented GC duration. "
                "Formal measurement statistics are unchanged."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=run.HERE / "rental/data")
    parser.add_argument("--stream", type=Path, default=Path(__file__).parent / "rental/gc-stream")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh diagnostic output")
    result = build(args.formal, args.stream)
    run.write(args.out, result)
    print({"verified": result["verified"], "input_checks": result["input_checks"],
           "complete_output_bitwise": result["complete_output_comparison"]["bitwise"],
           "observer_minus_original_gc_ns": result["observer_minus_original_gc_ns"]})

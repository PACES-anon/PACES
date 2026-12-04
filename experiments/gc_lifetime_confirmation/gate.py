"""Admit cleanup confirmation from native lifetime and complete engineering data."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.strict_runtime.engineering import gc_lifetime
from . import _reuse

digest = gc_lifetime.digest
RULE = {
    "lifetime": "Native CPython 3.12 reproduces cached locals retention and explicit clearing releases it",
    "stream": "Two reversed A/B passes, every original 74-episode PACES stream, ordinary GC and original timers",
    "identity": "All 144 frozen inputs preserve full outputs, original source outputs and seeds with valid complete queues",
    "benefit": "Pooled on-clock generation-2 nanoseconds and maximum complete request latency both strictly decrease",
    "scope": "Conditional engineering admission; same 24 retained starts supply separate full confirmation",
}


def read(path):
    return json.loads(Path(path).read_text())


def data_path(value):
    path = Path(value)
    return path if path.is_absolute() else _reuse.ROOT / path


def decision(stats, pairs, passed, lifetime):
    return {
        "native_lifetime_proven": lifetime,
        "all_144_inputs_identical": pairs == passed == 144,
        "less_on_clock_gc": stats["explicit_clear"]["generation2_ns"] < stats["original"]["generation2_ns"],
        "lower_maximum": stats["explicit_clear"]["maximum_ns"] < stats["original"]["maximum_ns"],
    }


def native_pair(setup, closed, arm, config):
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    proof = setup.get("engineering_worker_cleanup", {})
    expected_explicit = arm == "explicit_clear"
    if (proof.get("arm") != arm or proof.get("source_sha256") != digest(gc_lifetime.__file__)
            or proof.get("original_worker_sha256") != gc_lifetime.WORKER_SHA256
            or proof.get("selected_explicit_clear") is not expected_explicit
            or proof.get("selected_calls_locals") is not (arm == "original")
            or proof.get("gc_enabled") is not True):
        raise ValueError("Missing actual child cleanup attestation")
    runtime = runtime_identity(setup["runtime"])
    if (runtime.get("target") != "AVX" or runtime_identity(closed["runtime"]) != runtime
            or setup["options"] != closed["options"]
            or setup["affinity"] != closed["affinity"] or len(setup["affinity"]) != 1
            or setup["gc_enabled"] is not True or closed["gc_enabled"] is not True
            or setup["gc_threshold"] != closed["gc_threshold"]
            or setup.get("closed_loop_config") != config
            or setup.get("closed_loop_factory") != "experiments.strict_runtime.factory:make_controller"
            or setup.get("declared_mode") != "paces"):
        raise ValueError("Native runtime/options/GC/control configuration differs")
    return runtime, setup["options"], setup["affinity"], setup["gc_threshold"]


def evaluate(directory):
    from experiments.strict_runtime import run as current, audit
    from experiments.algorithm_latency.engineering.costate_development import check_queue, seed_contract
    from experiments.first_tick.run import timing_valid
    directory = Path(directory).resolve()
    registration = read(directory / "registration.json")
    summary = read(directory / "summary.json")
    if (registration.get("engineering_only") is not True or registration.get("passes") != 2
            or registration.get("episodes_per_arm_pass") != 74
            or registration.get("source_sha256") != digest(gc_lifetime.__file__)
            or registration.get("original_worker_sha256") != gc_lifetime.WORKER_SHA256
            or summary.get("metadata") != registration or summary.get("sources_unchanged") is not True):
        raise ValueError("Incomplete or changed native lifetime A/B")
    base = read(_reuse.HERE / "base_sources.json")
    if current.source_map() != base or len(base) != 704:
        raise ValueError("Immutable 704-source closure differs")
    proof = read(directory / "weakref-proof.json")
    lifetime = (proof.get("version", [])[:2] == [3, 12]
                and proof.get("original_alive_at_iteration_start") == [[], [True], [False, True]]
                and proof.get("explicit_clear_alive_at_iteration_start") == [[], [False], [False, False]]
                and all(proof.get(k) is True for k in ("original_retains_previous", "explicit_clear_releases_previous",
                                                       "all_released_after_worker_return", "gc_policy_unchanged", "gc_enabled")))
    tasks = []
    for task in current.tasks_for(current.read(current.INPUTS), "measured", False):
        if task["mode"] == "paces":
            tasks.append(task)
            if task["case_id"] == "new_18_nominal" and task["phase"] == "primary" and task["budget_ms"] == 100:
                break
    if len(tasks) != 74:
        raise ValueError("Frozen task prefix differs")
    config = current.declaration()["config"]
    collected = {arm: [] for arm in gc_lifetime.ARMS}
    rebuilt, reference = [], None
    for p in range(2):
        order = gc_lifetime.ARMS if p == 0 else gc_lifetime.ARMS[::-1]
        for arm in order:
            tree = directory / f"pass-{p:02d}-{arm}"
            reg = read(tree / "registration.json")
            if (reg["sources"] != base or reg["declaration"] != current.declaration()
                    or reg["schedules"] != {"measured": tasks}
                    or reg["engineering_gc_lifetime"] != registration | {"arm": arm, "pass": p}):
                raise ValueError("Unbound episode schedule or numerical settings")
            setup, closed = read(tree / "measured/setup.json"), read(tree / "measured/close_metadata.json")
            if set(setup) != {"paces"} or set(closed) != {"paces"}:
                raise ValueError("Wrong stream worker census")
            bound = native_pair(setup["paces"], closed["paces"], arm, config)
            reference = bound if reference is None else reference
            if bound != reference:
                raise ValueError("A/B workers differ in numerical options, runtime or GC")
            manifest = read(tree / "measured/manifest.json")
            if (manifest.get("run_completed") is not True or manifest.get("close_errors") != {}
                    or manifest["registration_sha256"] != digest(tree / "registration.json")):
                raise ValueError("Incomplete engineering stream")
            episodes = list(current.load_episodes(tree / "measured"))
            if len(episodes) != 74 or any(any(episode.get(k) != v for k, v in task.items())
                                          for episode, task in zip(episodes, tasks, strict=True)):
                raise ValueError("Changed stream start, disturbance or task order")
            plans = [plan for episode in episodes for plan in episode["plans"] if "wall_ns" in plan]
            if not plans or not all(timing_valid(plan) for plan in plans):
                raise ValueError("Missing original complete-request/GC clocks")
            collected[arm].extend(plans)
            stats = gc_lifetime.summarize(tree, current) | {"arm": arm, "pass": p}
            if stats != read(tree / "summary.json"):
                raise ValueError("Per-stream summary differs from complete raw data")
            rebuilt.append(stats)
    if rebuilt != summary["stream_results"]:
        raise ValueError("A/B result order or statistics differ")
    samples = read(directory / "inputs.json")
    if len(samples) != 144 or digest(directory / "inputs.json") != summary.get("inputs_sha256"):
        raise ValueError("Copy the unchanged source audit/inputs.json into the development archive")
    if any(audit.identity.input_hash(sample) != sample["input_sha256"]
           or audit.value_hash(sample["source_plan"]) != sample["source_plan_sha256"] for sample in samples):
        raise ValueError("Input or source-plan identity hash differs")
    setup, closed = read(directory / "identity-setup.json"), read(directory / "identity-closed.json")
    if set(setup) != set(gc_lifetime.ARMS) or set(closed) != set(gc_lifetime.ARMS):
        raise ValueError("Identity worker census differs")
    for arm in gc_lifetime.ARMS:
        if native_pair(setup[arm], closed[arm], arm, config) != reference:
            raise ValueError("Identity worker settings differ from engineering streams")
    returns = directory / "identity-returns.jsonl.gz"
    if digest(returns) != summary["identity_returns_sha256"]:
        raise ValueError("Identity return archive changed")
    passed, details = 0, []
    with gzip.open(returns, "rt") as stream:
        for i, line in enumerate(stream):
            if i >= 144:
                raise ValueError("Extra identity row")
            row, sample = json.loads(line), samples[i]
            if row["index"] != i or row["input"] != {k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")}:
                raise ValueError("Frozen identity inputs differ")
            outputs = row["outputs"]
            if set(outputs) != set(gc_lifetime.ARMS):
                raise ValueError("Wrong identity arms")
            checks = {"pair": audit.compare(outputs["original"], outputs["explicit_clear"])["bitwise"]}
            for arm, plan in outputs.items():
                checks[arm + "_source"] = audit.compare(sample["source_plan"], plan)["bitwise"]
                checks[arm + "_seed"] = seed_contract(config, sample, plan)["passed"]
                check_queue(sample["state"], plan, "paces")
                checks[arm + "_queue"] = "error" not in plan and plan.get("independent_queue_check") is True
                checks[arm + "_timing"] = timing_valid(plan)
            passed += int(all(checks.values()))
            details.append({"index": i, "checks": checks})
    if (len(details) != 144 or summary["identity_pairs"] != 144 or summary["identity_passes"] != passed
            or summary["identity_all_passed"] != (passed == 144)):
        raise ValueError("Incomplete or misreported identity census")
    stats = {arm: {"attempts": len(plans), "generation2_ns": sum(p["gc_generation_ns"][2] for p in plans),
                  "generation2_events": sum(p["gc_collections"][2] for p in plans),
                  "maximum_ns": max(p["wall_ns"] for p in plans),
                  "p95_ms": float(np.percentile([p["wall_ns"] for p in plans], 95) / 1e6)}
             for arm, plans in collected.items()}
    criteria = decision(stats, len(details), passed, lifetime)
    files = {str(path.relative_to(directory)): digest(path) for path in sorted(directory.rglob("*")) if path.is_file()}
    location = directory.relative_to(_reuse.ROOT) if directory.is_relative_to(_reuse.ROOT) else directory
    return {"schema": 1, "study": "gc_lifetime_confirmation", "go": all(criteria.values()),
            "rule": RULE, "criteria": criteria, "stats": stats, "pairs": len(details), "valid_pairs": passed,
            "native_lifetime": lifetime, "details": details, "development_directory": str(location), "files": files,
            "gate_sha256": digest(__file__), "engineering_source_sha256": digest(gc_lifetime.__file__)}


def load_admission(path):
    if not Path(path).exists():
        raise ValueError("Cleanup confirmation is not admitted")
    value = read(path)
    if (value.get("go") is not True or value.get("rule") != RULE
            or value.get("gate_sha256") != digest(__file__)
            or value.get("engineering_source_sha256") != digest(gc_lifetime.__file__)
            or value.get("criteria") != decision(value["stats"], value["pairs"], value["valid_pairs"], value["native_lifetime"])
            or not all(value["criteria"].values())):
        raise ValueError("Unadmitted or stale cleanup confirmation")
    required = {"registration.json", "summary.json", "weakref-proof.json", "inputs.json",
                "identity-returns.jsonl.gz", "identity-setup.json", "identity-closed.json"}
    for p in range(2):
        for arm in gc_lifetime.ARMS:
            prefix = f"pass-{p:02d}-{arm}/"
            required.update(prefix + name for name in ("registration.json", "summary.json",
                             "measured/manifest.json", "measured/setup.json", "measured/close_metadata.json"))
            required.update(prefix + f"measured/episodes-{i:03d}.jsonl.gz" for i in range(10))
    if not required <= set(value.get("files", {})):
        raise ValueError("Admission lacks complete engineering raw archives")
    directory = data_path(value["development_directory"])
    present = {str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()}
    if present != set(value["files"]) or any(digest(directory / name) != expected for name, expected in value["files"].items()):
        raise ValueError("Raw engineering admission archive changed")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = evaluate(args.data)
    with args.out.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"go": value["go"], "criteria": value["criteria"], "stats": value["stats"]}, indent=2))
    if not value["go"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

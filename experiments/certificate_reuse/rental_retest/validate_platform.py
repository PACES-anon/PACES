"""Read-only, relocation-safe audit of the rental campaign's resource bindings.

This complements, and never replaces, certificate_reuse.validate. It imports no
solver and never resolves recorded remote paths. Its CLI optionally saves a new
report, including failures; input artifacts are never rewritten.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from . import campaign as launcher

ROOT = Path(__file__).resolve().parents[3]
ARMS = ["baseline_full", "baseline_paces", "full", "paces"]
ARTIFACTS = ("platform_addendum.json", "resources_before.json", "resources_after.json",
    "launch.json", "launch_status.json", "measure.log", "data/registration.json",
    "data/candidate_manifest.json", "data/inputs.json", "data/selection.json",
    "data/setup.json", "data/closed.json", "data/summary.json", "data/completion.json",
    "data/pairs.jsonl.gz", "runtime/worker_runtimes.json",
    "runtime/current_dependency_manifest.json", "runtime/current_runtime_manifest.json",
    "runtime/previous_dependency_manifest.json", "runtime/previous_runtime_manifest.json")


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON constant: "+value)
    return json.loads(Path(path).read_text(), parse_constant=reject)


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Resource timestamps must include a timezone")
    return result


def cpu_set(value):
    found = set()
    for part in value.split(","):
        ends = [int(v) for v in part.split("-")]
        if len(ends) == 1:
            found.add(ends[0])
        elif len(ends) == 2 and 0 <= ends[0] <= ends[1]:
            found.update(range(ends[0], ends[1]+1))
        else:
            raise ValueError("Invalid CPU set")
    return found


def quota(value):
    capacity, period = value.split()
    period = int(period)
    if period <= 0:
        raise ValueError("Invalid cgroup CPU period")
    if capacity == "max":
        return {"quota_us": None, "period_us": period, "equivalent_cpus": None}
    capacity = int(capacity)
    if capacity <= 0:
        raise ValueError("Invalid cgroup CPU quota")
    return {"quota_us": capacity, "period_us": period, "equivalent_cpus": capacity/period}


def counters(value):
    pairs = [line.split() for line in value.splitlines() if line.strip()]
    result = {}
    for name, number in pairs:
        if name in result:
            raise ValueError("Duplicate cgroup counter")
        result[name] = int(number)
        if result[name] < 0:
            raise ValueError("Negative cgroup counter")
    return result


def option(command, name):
    if command.count(name) != 1:
        raise ValueError("Missing or duplicate command option: "+name)
    return command[command.index(name)+1]


def audit(campaign, repo=None):
    campaign = Path(campaign).resolve()
    repo = Path(repo or ROOT).resolve()
    checks, failures, bindings, observed = {}, [], {}, {}
    def check(name, passed, detail=None):
        checks[name] = bool(passed)
        if not passed:
            failures.append({"check": name, "detail": detail})
    try:
        for name in ARTIFACTS:
            bindings[name] = launcher.sha(campaign/name)
        add = read(campaign/"platform_addendum.json")
        support = campaign/"supplemental_sources.json"
        if "supplemental_sources_manifest" in add:
            bindings["supplemental_sources.json"] = launcher.sha(support)
            declaration = add["supplemental_sources_manifest"]
            expected = launcher.supplemental_identity(repo, support)
            check("supplemental_sources", all(declaration.get(k) == v for k, v in expected.items())
                  and declaration["sha256"] == bindings["supplemental_sources.json"])
        else:
            check("no_undeclared_supplemental_registry", not support.exists())
        before, after = [read(campaign/("resources_"+v+".json")) for v in ("before", "after")]
        launch, status = [read(campaign/name) for name in ("launch.json", "launch_status.json")]
        reg, manifest, setup, closed, summary, completion = [read(campaign/"data"/name) for name in
            ("registration.json", "candidate_manifest.json", "setup.json", "closed.json",
             "summary.json", "completion.json")]
        identity = launcher.frozen_identity(repo)
        check("addendum_kind", add["schema"] == 1 and add["kind"] == "premeasurement_platform_substitution")
        check("frozen_identity", add["frozen_identity"] == launch["frozen_identity"] == identity)
        check("frozen_197_sources", reg["sources"] == manifest["sources"]
              == read(repo/launcher.CANDIDATE)["sources"] and len(reg["sources"]) == 197)
        check("candidate_manifest_hash", bindings["data/candidate_manifest.json"]
              == reg["candidate_manifest_sha256"] == identity["candidate_manifest_sha256"])
        check("baseline_registry", reg["baseline_registration_sha256"] == identity["baseline_registration_sha256"])
        check("frozen_input_values", read(campaign/"data/inputs.json") == read(repo/launcher.BASE/"inputs.json"))
        check("input_hashes", reg["frozen_inputs_sha256"] == identity["inputs_sha256"]
              and reg["inputs_sha256"] == bindings["data/inputs.json"])
        check("selection_hashes", reg["selection_sha256"] == bindings["data/selection.json"]
              == identity["selection_sha256"])
        check("launcher_hash", add["launcher_sha256"] == launcher.sha(repo/"experiments/certificate_reuse/rental_retest/campaign.py"))
        addsha = bindings["platform_addendum.json"]
        check("addendum_links", launch["platform_addendum_sha256"] == status["platform_addendum_sha256"] == addsha)
        check("before_links", add["resources_before_sha256"] == status["resources_before_sha256"] == bindings["resources_before.json"])
        check("after_link", status["resources_after_sha256"] == bindings["resources_after.json"])
        check("launch_link", status["launch_sha256"] == bindings["launch.json"])
        check("log_link", status["measure_log_sha256"] == bindings["measure.log"])
        check("successful_launch", status["started"] is True and type(status["returncode"]) is int and status["returncode"] == 0)
        check("premeasurement_order", timestamp(before["utc"]) <= timestamp(add["created_utc"])
              <= timestamp(launch["utc"]) <= timestamp(after["utc"]) <= timestamp(status["utc"]))
        check("instance_idle_declaration", reg["resource_declaration"]["idle_confirmed"] is True
              and reg["resource_declaration"]["exclusive_isolation_verified"] is False)
        check("no_host_exclusive_claim", before["exclusive_physical_host_verified"] is False
              and after["exclusive_physical_host_verified"] is False
              and add["resource_observation"]["exclusive_isolation_verified"] is False)
        check("resource_scope_explicit", "allocated rented instance" in add["legacy_idle_flag_semantics"]
              and "not verified" in add["legacy_idle_flag_semantics"]
              and "separate" in add["scope"] and "soar" in add["reporting"])
        command = launch["command"]
        check("runner_entry", command[1:6] == ["-B", "-u", "-m", "experiments.certificate_reuse.run", "measure"])
        check("formal_protocol", option(command, "--passes") == "6" and "--limit" not in command
              and command.count("--idle-confirmed") == 1 and reg["passes"] == 6 and reg["arms"] == ARMS)
        note = reg["resource_declaration"]["note"]
        bound = re.findall(r"platform_addendum\.json SHA256=([0-9a-f]{64})", note)
        check("note_binds_addendum", bound == [addsha] and option(command, "--idle-note") == note)
        check("note_scope", "allocated instance only" in note and "physical host isolation unverified" in note)
        cpu = add["resource_observation"]["cpu"]
        check("single_cpu", type(cpu) is int and cpu >= 0 and launch["affinity"]
              == before["affinity"] == after["affinity"] == reg["affinity"] == [cpu])
        check("allocated_cpu", cpu in before["allocation_affinity_before_pinning"]
              and cpu in cpu_set(before["readings"]["cpuset_cpus"]))
        check("unchanged_allocation", before["readings"]["cpu_max"] == after["readings"]["cpu_max"]
              == add["resource_observation"]["cpu_max"] and before["readings"]["cpuset_cpus"]
              == after["readings"]["cpuset_cpus"] == add["resource_observation"]["cpuset"])
        check("same_machine", before["cpu_model"] == after["cpu_model"] == add["resource_observation"]["cpu_model"]
              and before["hostname"] == after["hostname"] == reg["host"]
              and before["machine"] == after["machine"] == "x86_64")
        check("quiet_probe", before["quiet_probe"]["unexpected_active_processes"] == []
              and before["quiet_probe"]["sample_seconds"] >= 1
              and before["quiet_probe"]["threshold_cpu_seconds"] == .05)
        check("serial_threads", launch["threads"] == {k: "1" for k in
              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
        old, new = counters(before["readings"]["cpu_stat"]), counters(after["readings"]["cpu_stat"])
        required = {"usage_usec", "nr_periods", "nr_throttled", "throttled_usec"}
        check("throttle_counters", required <= old.keys() and required <= new.keys())
        delta = {key: new[key]-value for key, value in old.items() if key in new}
        check("monotonic_cpu_counters", all(v >= 0 for v in delta.values()))
        observed = {"cpu_model": before["cpu_model"], "cpu": cpu,
            "quota": quota(before["readings"]["cpu_max"]), "cpuset": before["readings"]["cpuset_cpus"],
            "cpu_stat_delta": delta,
            "counter_scope": "Whole campaign, including preparation and code generation outside request timers; not request-only counters.",
            "load_before": before["loadavg"], "load_after": after["loadavg"],
            "pressure_before": {k: v for k, v in before["readings"].items() if "pressure" in k},
            "pressure_after": {k: v for k, v in after["readings"].items() if "pressure" in k},
            "resource_scope": "Allocated rented instance. Host isolation is unverified; cross-host timings are a separate condition."}
        runtime_files = {name: value for name, value in bindings.items() if name.startswith("runtime/")}
        check("runtime_archive_bindings", add["runtime_archive_sha256"] == runtime_files)
        specs = read(campaign/"runtime/worker_runtimes.json")
        check("runtime_roles", set(specs) == {"current", "previous"})
        check("runtime_specification_hash", bindings["runtime/worker_runtimes.json"]
              == add["runtime_specification_sha256"] == reg["runtime"]["specification_sha256"])
        for role in ("current", "previous"):
            for kind in ("dependency_manifest", "runtime_manifest"):
                declaration = add["native_runtime_manifests"][role][kind]
                check(role+"_"+kind+"_binding", declaration["sha256"]
                      == bindings["runtime/"+role+"_"+kind+".json"] and declaration["path"] == specs[role][kind])
        active = read(campaign/"runtime/current_runtime_manifest.json")
        reference = read(campaign/"runtime/previous_runtime_manifest.json")
        deps = reg["runtime"]["dependencies"]["current"]
        check("only_current_avx", set(reg["runtime"]["specification"]) == {"current"}
              and reg["runtime"]["specification"]["current"] == specs["current"]
              and active["hpipm_target"] == "AVX" and reference["hpipm_target"] == "GENERIC")
        check("registered_runtime_contents", deps["contents"] == read(campaign/"runtime/current_dependency_manifest.json")
              and deps["runtime"] == active and deps["sha256"] == bindings["runtime/current_dependency_manifest.json"]
              and deps["runtime_sha256"] == bindings["runtime/current_runtime_manifest.json"])
        check("recorded_python", command[0] == specs["current"]["python"] == active["python"]
              and add["tool_versions"]["python"]["command"] == [command[0], "--version"])
        check("tool_versions_collected", all(v["returncode"] == 0 and isinstance(v["output"], str)
              and v["output"] for v in add["tool_versions"].values())
              and set(add["tool_versions"]) == {"python", "gcc", "cmake"})
        check("runtime_path_argument", option(command, "--runtimes")
              == add["runtime_specification_path"])
        check("worker_census", set(setup) == set(closed) == set(ARMS))
        for arm in ARMS:
            for phase, metadata in (("setup", setup[arm]), ("closed", closed[arm])):
                value = metadata["runtime"]
                check(arm+"_"+phase+"_runtime", value["target"] == "AVX"
                      and value["manifest_sha256"] == bindings["runtime/current_runtime_manifest.json"]
                      and value["library_hashes"] == active["library_hashes"] and metadata["affinity"] == [cpu])
        check("raw_and_summary_binding", summary["raw_sha256"] == bindings["data/pairs.jsonl.gz"]
              and completion["summary_sha256"] == bindings["data/summary.json"])
        check("numerical_gate_recorded", summary["verified"] is True and summary["protocol_complete"] is True
              and completion["verified"] is True)
        check("archive_unchanged_during_audit", bindings == {name: launcher.sha(campaign/name) for name in bindings})
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        failures.append({"check": "read_or_structure", "detail": str(error)})
    return {"schema": 1, "passed": not failures, "checks": checks, "failures": failures,
        "archive_sha256": bindings, "observed_resources": observed,
        "auditor_sha256": launcher.sha(__file__),
        "scope": "Read-only relocated resource/addendum audit. Original absolute paths are compared as recorded strings, never opened. This does not replace the independent numerical and timing audit or prove physical-host isolation.",
        "time_order_scope": "Recorded before/addendum/launch/after timestamps only; no independent timestamp authority or per-request start-clock proof."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.campaign, args.repo)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            stream.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps({"passed": result["passed"], "checks": len(result["checks"]),
        "failures": result["failures"], "observed_resources": result["observed_resources"]}, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()

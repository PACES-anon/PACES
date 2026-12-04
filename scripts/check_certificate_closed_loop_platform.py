"""Audit closed-loop launch, resource and archive bindings without new timing.

Only a fresh requested JSON is written. Historical smoke runs bind their own
source snapshots; formal runs additionally require the current 661-source
closure. This is an archive/platform audit, not another numerical experiment.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODES = ("fixed_refined", "previous_paces", "full", "paces")
NUMERICAL = ("__init__.py", "factory.py", "run.py", "audit.py", "protocol.md", "campaign.py")
RUNTIME_FILES = {"worker_runtimes.json", "current_dependency_manifest.json", "current_runtime_manifest.json",
                 "previous_dependency_manifest.json", "previous_runtime_manifest.json"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def child(base, name):
    base = Path(base).resolve()
    path = (base/name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(base):
        raise ValueError("Archive path escapes its declared root: "+name)
    return path


def cpu_set(value):
    result = set()
    for entry in value.strip().split(","):
        bounds = entry.split("-")
        if len(bounds) not in (1, 2):
            raise ValueError("Malformed CPU set")
        lo, hi = int(bounds[0]), int(bounds[-1])
        if lo < 0 or hi < lo:
            raise ValueError("Malformed CPU interval")
        result.update(range(lo, hi+1))
    return sorted(result)


def cpu_stat(value):
    return {line.split()[0]: int(line.split()[1]) for line in value.splitlines()}


def steal_counts(value):
    """Expose host-visible jiffies; absence never becomes an assumed zero."""
    result = {}
    for line in value.splitlines():
        fields = line.split()
        if fields and (fields[0] == "cpu" or fields[0].startswith("cpu") and fields[0][3:].isdigit()):
            if len(fields) < 9:
                raise ValueError("Missing Linux CPU steal column")
            numbers = [int(v) for v in fields[1:]]
            result[fields[0]] = {"steal_jiffies": numbers[7], "total_jiffies": sum(numbers[:8])}
    return result


class Evidence:
    def __init__(self):
        self.checks, self.files, self.sections = [], {}, []

    def check(self, name, condition, **details):
        self.checks.append({"check": name, "passed": bool(condition), **details})

    def bind(self, path):
        path = Path(path).resolve()
        value = digest(path)
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        self.files[key] = value
        return value

    def read(self, path):
        self.bind(path)
        return json.loads(Path(path).read_text())

    def bindings(self, base, values, name):
        for relative, expected in sorted(values.items()):
            try:
                actual = self.bind(child(base, relative))
                self.check(name, actual == expected, file=relative, expected=expected, observed=actual)
            except (OSError, ValueError) as exc:
                self.check(name, False, file=relative, error=str(exc))

    def section(self, name, callback):
        try:
            callback()
            self.sections.append({"name": name, "completed": True})
        except Exception as exc:
            self.check(name+"_schema_or_file_error", False, error=str(exc), traceback=traceback.format_exc())
            self.sections.append({"name": name, "completed": False})


def audit(campaign, hop=None, supplemental=None):
    campaign = Path(campaign).resolve()
    hop = Path(hop).resolve() if hop is not None else ROOT.parents[1]/"work/hop"
    supplemental = Path(supplemental).resolve() if supplemental is not None else None
    e = Evidence()
    state, deltas, steals = {}, {}, {}

    def header():
        state.update(launch=e.read(campaign/"launch_status.json"),
                     addendum=e.read(campaign/"platform_addendum.json"),
                     reg=e.read(campaign/"data/registration.json"),
                     completion=e.read(campaign/"data/completion.json"),
                     validation=e.read(campaign/"data/validation.json"))
        launch, add, reg = state["launch"], state["addendum"], state["reg"]
        smoke = reg["smoke"]
        state["smoke"] = smoke
        e.check("declared_smoke_boolean", type(smoke) is bool and add["smoke"] is smoke)
        state["kinds"] = ("smoke",) if smoke else ("immediate", "measured")
        state["phases"] = ("closed_loop",) if smoke else ("closed_loop", "same_input")
        state["continued"] = supplemental is not None
        if supplemental is None:
            e.check("launch_completed", launch.get("started") is True and launch.get("exit_code") == 0
                    and not launch.get("error"))
            e.check("launch_phase_census", set(launch["phases"]) == set(state["phases"]))
            e.check("launch_phase_success", all(launch["phases"][p].get("exit_code") == 0 for p in state["phases"]))
        else:
            continuation = e.read(campaign/"identity_continuation.json")
            state["identity_continuation"] = continuation
            state["supplemental_summary"] = e.read(supplemental/"summary.json")
            e.check("original_failed_launch_retained", not smoke and launch.get("started") is True
                    and launch.get("exit_code") == 1 and launch.get("error")
                    and set(launch["phases"]) == {"closed_loop"}
                    and launch["phases"]["closed_loop"]["exit_code"] == 1
                    and state["validation"]["verified"] is False)
            e.check("identity_continuation_bound", continuation["exit_code"] == 0
                    and continuation["original_launch_sha256"] == e.bind(campaign/"launch_status.json")
                    and continuation["original_validation_sha256"] == e.bind(campaign/"data/validation.json")
                    and continuation["source_sha256"] == e.bind(campaign/"identity_continuation_source.py"))
            e.bindings(campaign, continuation["files"], "identity_continuation_evidence")
        expected = {"platform_addendum.json", "resources_before.json", "resources_after.json"}
        for phase in launch["phases"]:
            expected.update({phase+".log", "resources_before_"+phase+".json", "resources_after_"+phase+".json"})
        e.check("launch_evidence_census", set(launch["evidence_sha256"]) == expected)
        e.bindings(campaign, launch["evidence_sha256"], "launch_evidence_hash")
        e.check("physical_host_exclusivity_unverified", add["physical_host_exclusive"] is None
                and add["exclusive_physical_host_verified"] is False)
        e.check("registered_cpu_gc", reg["affinity"] == [23] and reg["normal_gc"] is True and add["cpu"] == 23)
        expected_total = 32 if smoke else 960
        e.check("registered_population", reg["expected_episodes"] == expected_total
                and reg["expected_scheduled_releases"] == expected_total*20
                and set(reg["schedules"]) == set(state["kinds"]) and reg["modes"] == list(MODES)
                and reg["selection_performed"] is False)
        done = state["completion"]
        e.check("physical_completion", done["run_completed"] is True and done["error"] is None
                and done["sources_unchanged"] is True and done["runtime_unchanged"] is True)
        e.check("physical_registration_binding", done["registration_sha256"] == e.bind(campaign/"data/registration.json"))
        e.bindings(campaign/"data", done["files"], "completed_physical_file_hash")

    def sources():
        reg, add = state["reg"], state["addendum"]
        previous_path = ROOT/"experiments/certificate_budget/rental/data/candidate_manifest.json"
        previous = e.read(previous_path)
        e.check("preceding_manifest_binding", reg["preceding_manifest_sha256"] == e.bind(previous_path))
        e.check("source_census_655_plus_six", len(previous["sources"]) == 655 and len(reg["sources"]) == 661
                and all(reg["sources"].get(n) == v for n, v in previous["sources"].items())
                and set(reg["sources"])-set(previous["sources"]) == {
                    "experiments/certificate_closed_loop/"+name for name in NUMERICAL})
        e.bindings(ROOT, previous["sources"], "original_655_source_hash")
        snapshot = add["source_snapshot"]
        e.check("source_snapshot_census", set(NUMERICAL) <= set(snapshot)
                and set(snapshot) == {p.name for p in (campaign/"source").iterdir() if p.is_file()})
        e.bindings(campaign/"source", snapshot, "source_snapshot_hash")
        for name in NUMERICAL:
            registered = reg["sources"]["experiments/certificate_closed_loop/"+name]
            e.check("new_numerical_source_snapshot", snapshot[name] == registered, file=name)
            if not state["smoke"]:
                e.check("formal_current_numerical_source", e.bind(ROOT/"experiments/certificate_closed_loop"/name) == registered, file=name)
        e.check("launcher_source_snapshot", snapshot["campaign.py"] == add["launcher_sha256"])
        e.check("source_inputs_binding", reg["inputs_sha256"] == e.bind(ROOT/"experiments/shared_face/inputs.json")
                and reg["inputs"] == e.read(ROOT/"experiments/shared_face/inputs.json"))
        e.check("source_selection_binding", reg["selection_sha256"] == e.bind(ROOT/"experiments/numerical_certification/data/selection.json"))
        historical = e.read(ROOT/"experiments/first_tick/data/immediate/manifest.json")
        e.check("hop_historical_commit", add["hop_commit"] == historical["hop_revision"])
        e.check("hop_historical_systems_hash", add["hop_systems_sha256"] == historical["plant_sha256"])
        e.check("hop_local_systems_hash", e.bind(hop/"systems.py") == add["hop_systems_sha256"])
        commit = subprocess.check_output(["git", "-C", str(hop), "rev-parse", "HEAD"], text=True).strip()
        e.check("hop_local_commit", commit == add["hop_commit"], observed=commit)

    def runtime():
        reg, add = state["reg"], state["addendum"]
        root = campaign/"runtime"
        e.check("runtime_copy_census", set(add["runtime_files"]) == RUNTIME_FILES
                and {p.name for p in root.iterdir() if p.is_file()} == RUNTIME_FILES)
        e.bindings(root, add["runtime_files"], "runtime_archived_hash")
        spec = e.read(root/"worker_runtimes.json")
        current = e.read(root/"current_runtime_manifest.json")
        dep = e.read(root/"current_dependency_manifest.json")
        old = e.read(root/"previous_runtime_manifest.json")
        old_dep = e.read(root/"previous_dependency_manifest.json")
        recorded = reg["runtime"]
        state.update(spec=spec, current=current)
        e.check("runtime_spec_binding", recorded["specification_sha256"] == e.bind(root/"worker_runtimes.json")
                and recorded["specification"] == {"current": spec["current"]})
        e.check("runtime_current_dependency_binding", recorded["dependencies"]["current"]["sha256"] == e.bind(root/"current_dependency_manifest.json")
                and recorded["dependencies"]["current"]["contents"] == dep)
        e.check("runtime_current_alias", spec["current"]["dependency_manifest"] == spec["current"]["runtime_manifest"]
                and current == dep and e.bind(root/"current_runtime_manifest.json") == e.bind(root/"current_dependency_manifest.json"))
        e.check("runtime_reference_copy", current["reference_runtime"] == old)
        e.check("runtime_previous_dependency_fields", all(old_dep[k] == old[k] for k in
                ("acados_commit", "casadi_version", "python", "source", "openmp")))
        for name, sha in old["library_hashes"].items():
            e.check("runtime_previous_library_binding", old_dep["library_hashes"].get("deps/acados/lib/"+name) == sha, library=name)
        e.check("runtime_previous_renderer_binding", old_dep["library_hashes"]["deps/acados/bin/t_renderer"] == old["renderer_sha256"])
        e.check("runtime_avx_no_openmp", current["hpipm_target"] == "AVX" and current["openmp"] is False)
        e.check("runtime_single_thread_blas", all(spec["current"]["env"][k] == "1" for k in
                ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")))
        commands = dict(add["commands"])
        e.check("launch_command_census", list(commands) == list(state["phases"]))
        for phase, command in commands.items():
            expected_module = "experiments.certificate_closed_loop."+("run" if phase == "closed_loop" else "audit")
            e.check("launch_runtime_and_module", command[0] == spec["current"]["python"]
                    and command[command.index("-m")+1] == expected_module
                    and command[command.index("--runtimes")+1].endswith("/native-avx/worker_runtimes.json")
                    and "--limit" not in command, phase=phase)
        e.check("launch_smoke_flag", ("--smoke" in commands["closed_loop"]) is state["smoke"])
        if not state["smoke"]:
            command = commands["same_input"]
            e.check("launch_six_identity_passes", command[command.index("--passes")+1] == "6")

    def workers(kind, directory, arms):
        setup = e.read(directory/"setup.json")
        closed = e.read(directory/("closed.json" if kind == "same_input" else "close_metadata.json"))
        e.check("worker_census", set(setup) == set(closed) == set(arms), cohort=kind)
        reference = setup["full"]["options"]
        e.check("worker_full_horizon_options", set(reference) == {str(n) for n in range(30, 61, 5)}, cohort=kind)
        current_sha = e.bind(campaign/"runtime/current_runtime_manifest.json")
        for arm in arms:
            pre, post = setup[arm], closed[arm]
            options = {"30": reference["30"]} if arm == "fixed_refined" else reference
            e.check("worker_options_preserved", pre["options"] == post["options"] == options, cohort=kind, arm=arm)
            e.check("worker_gc_threshold_preserved", pre["gc_threshold"] == post["gc_threshold"] == setup["full"]["gc_threshold"], cohort=kind, arm=arm)
            e.check("worker_runtime_lifetime", pre["runtime"] == post["runtime"], cohort=kind, arm=arm)
            e.check("worker_factory_configuration", pre["declared_factory"] == state["reg"]["declaration"]["factory"]
                    and pre["declared_mode"] == arm and pre["closed_loop_config"] == state["reg"]["declaration"]["config"]
                    and pre["audit_observer_installed"] is False, cohort=kind, arm=arm)
            for boundary, item in (("setup", pre), ("close", post)):
                actual = item["runtime"]
                e.check("worker_runtime_attestation", actual["target"] == "AVX" and actual["manifest_sha256"] == current_sha
                        and actual["library_hashes"] == state["current"]["library_hashes"], cohort=kind, arm=arm, boundary=boundary)
                e.check("worker_cpu_gc", item["affinity"] == [23] and item["gc_enabled"] is True,
                        cohort=kind, arm=arm, boundary=boundary)

    def physical():
        from experiments.certificate_closed_loop import run
        reg = state["reg"]
        validation = state.get("supplemental_summary", state["validation"])
        if supplemental is None:
            e.check("physical_saved_validation", validation["verified"] is True
                    and validation["complete_physical_validation"] is True and validation["completion_bindings"] is True
                    and validation["smoke"] is state["smoke"] and set(validation["cohorts"]) == set(state["kinds"])
                    and validation["registration_sha256"] == e.bind(campaign/"data/registration.json"))
        else:
            e.check("supplementary_physical_validation", validation["verified"] is True
                    and validation["complete_physical_validation"] is True and all(validation["checks"].values())
                    and validation["legacy_validation_verified"] is False and validation["legacy_validation_preserved"] is True
                    and validation["legacy_validation_sha256"] == e.bind(campaign/"data/validation.json")
                    and validation["original_registration_sha256"] == e.bind(campaign/"data/registration.json"))
        for kind in state["kinds"]:
            directory = campaign/"data"/kind
            manifest = e.read(directory/"manifest.json")
            saved_replay = (e.read(directory/"verification.json") if supplemental is None else
                            validation["cohorts"][kind]["physical_replay"])
            expected_count = {"smoke": 32, "immediate": 192, "measured": 768}[kind]
            e.check("physical_kind_complete", manifest["kind"] == kind and manifest["episodes"] == manifest["expected_episodes"] == expected_count
                    and manifest["run_completed"] is True and manifest["error"] is None and not manifest["close_errors"], cohort=kind)
            e.check("physical_schedule_unchanged", reg["schedules"][kind] == run.tasks_for(reg["inputs"], kind, state["smoke"]), cohort=kind)
            e.bindings(directory, {a["file"]: a["sha256"] for a in manifest["archives"]}, "physical_raw_shard_hash")
            census = run.check_episode_census(directory, reg, kind)
            e.check("physical_raw_census_rebuilt", census == validation["cohorts"][kind]["census"], cohort=kind)
            e.check("physical_saved_replay_bound", saved_replay == validation["cohorts"][kind]["physical_replay"]
                    and saved_replay["verified"] is True and saved_replay["complete"] is True
                    and saved_replay["episodes"] == expected_count
                    and saved_replay["manifest_sha256"] == e.bind(directory/"manifest.json"), cohort=kind)
            workers(kind, directory, MODES)
        logs = e.read(campaign/"data/worker_logs.json")
        e.bindings(campaign/"data", logs["files"], "physical_worker_log_hash")
        e.check("physical_worker_log_census", set(logs["files"]) == {
            f"worker_logs/{kind}/{arm}/worker.log" for kind in state["kinds"] for arm in MODES})

    def supplementary():
        if supplemental is None:
            return
        summary = state["supplemental_summary"]
        reg = e.read(supplemental/"registration.json")
        done = e.read(supplemental/"completion.json")
        launch = e.read(campaign/"supplemental_continuation.json")
        e.check("supplementary_completion_binding", done["verified"] is True
                and done["original_artifacts_unchanged"] is True
                and done["summary_sha256"] == e.bind(supplemental/"summary.json")
                and summary["registration_sha256"] == e.bind(supplemental/"registration.json"))
        e.check("supplementary_untimed_launch_complete", launch["exit_code"] == 0
                and launch["original_evidence_unchanged"] is True and launch["numerical_sources_unchanged"] is True
                and launch["numerical_sources"] == state["reg"]["sources"]
                and launch["physical_host_exclusive"] is None and launch["exclusive_physical_host_verified"] is False)
        e.bindings(campaign, launch["original_evidence"], "supplementary_original_evidence_retained")
        e.bindings(campaign, launch["evidence_sha256"], "supplementary_launch_evidence")
        e.bindings(campaign/"supplemental_source", launch["supplemental_source_snapshot"], "supplementary_source_snapshot")
        e.bindings(ROOT, reg["supplemental_source_hashes"], "supplementary_current_sources")
        e.check("supplementary_sources_separate", reg["supplemental_source_hashes"] == summary["supplemental_source_hashes"]
                and set(reg["supplemental_source_hashes"]).isdisjoint(state["reg"]["sources"])
                and reg["original_sources"] == state["reg"]["sources"])
        e.bindings(campaign/"data", reg["source_evidence"]["files"], "supplementary_original_file_binding")
        for name in reg["source_evidence"]["absent"]:
            e.check("legacy_missing_proof_remains_missing", not child(campaign/"data", name).exists(), file=name)
        e.check("supplementary_original_thresholds", reg["thresholds"] == summary["thresholds"]
                and summary["thresholds"]["python_local_rtol"] == 2e-11
                and summary["thresholds"]["python_local_atol"] == 5e-10
                and summary["thresholds"]["physical_state_atol"] == 2e-10
                and summary["thresholds"]["physical_cost_rtol"] == 2e-13
                and summary["thresholds"]["physical_cost_atol"] == 2e-8)
        e.check("supplementary_single_thread_environment", set(reg["thread_environment"].values()) == {"1"})
        e.bindings(supplemental, summary["raw_files"], "supplementary_request_ledger_hash")
        e.check("supplementary_native_and_requests_complete", all(summary["native_binding_checks"].values())
                and all(summary["cohorts"][k]["queue_audit"]["verified"]
                    and summary["records_counts"][k] == summary["cohorts"][k]["physical_replay"]["requests"]
                    for k in ("immediate", "measured")))
        for kind in ("immediate", "measured"):
            setup = e.read(campaign/"data"/kind/"setup.json")
            for arm in MODES:
                e.check("supplementary_native_metadata_binding", reg["native_metadata"] == setup[arm]["native"],
                        cohort=kind, arm=arm)
        state["supplemental_continuation"] = launch

    def same_input():
        if state["smoke"]:
            e.check("smoke_has_no_formal_identity_claim", not (campaign/"audit").exists()
                    and state["validation"]["same_input_audit_required"] is False)
            return
        from experiments.certificate_closed_loop import audit as numerical
        directory = campaign/"audit"
        reg = e.read(directory/"registration.json")
        summary = e.read(directory/"summary.json")
        done = e.read(directory/"completion.json")
        provenance = reg["provenance"]
        e.check("identity_complete", summary["verified"] is True and summary["protocol_complete"] is True
                and summary["observations"] == 144 and summary["comparison_groups"] == 864 and summary["returns"] == 2592
                and all(summary["checks"].values()) and summary["check_failures"] == {})
        e.check("identity_completion_binding", done["verified"] is True and done["protocol_complete"] is True
                and done["summary_sha256"] == e.bind(directory/"summary.json")
                and summary["registration_sha256"] == e.bind(directory/"registration.json"))
        e.check("identity_protocol_binding", reg["passes"] == 6 and reg["arms"] == list(numerical.ARMS)
                and reg["inputs_sha256"] == e.bind(directory/"inputs.json")
                and reg["schedule_sha256"] == numerical.value_hash([[p, i, list(a)] for p, i, a in numerical.schedule(144)]))
        samples = e.read(directory/"inputs.json")
        e.check("identity_sample_census_hash", len(samples) == 144 and numerical.value_hash(samples) == provenance["samples_sha256"]
                and all(numerical.identity.input_hash(s) == s["input_sha256"] for s in samples))
        e.check("identity_same_physical_sources", provenance["sources"] == state["reg"]["sources"]
                and provenance["runtime"] == state["reg"]["runtime"] and provenance["affinity"] == [23]
                and provenance["campaign_registration_sha256"] == e.bind(campaign/"data/registration.json"))
        e.bindings(campaign/"data/immediate", provenance["source_files"], "identity_source_file_binding")
        paths = numerical.raw_paths(directory)
        observed = {p.name: e.bind(p) for p in paths}
        e.check("identity_raw_shards", observed == summary["raw_files"] and numerical.value_hash(observed) == summary["raw_sha256"])
        e.check("identity_same_solution_counts", summary["identity_counts"] == {"previous_paces": 864, "paces": 864, "source_replay": 864})
        for name in ("timing_rows.json", "comparison.jsonl.gz"):
            e.bind(directory/name)
        workers("same_input", directory, numerical.ARMS)

    def resources():
        add = state["addendum"]
        pairs = [("launcher", "resources_before.json", "resources_after.json")]
        pairs += [(phase, "resources_before_"+phase+".json", "resources_after_"+phase+".json") for phase in state["phases"]]
        if supplemental is not None:
            pairs.append(("supplemental_untimed", "resources_before_supplemental.json", "resources_after_supplemental.json"))
        snapshots = {name: e.read(campaign/name) for _, a, b in pairs for name in (a, b)}
        e.check("pre_resource_binding", e.bind(campaign/"resources_before.json") == add["resources_before_sha256"])
        for name, value in snapshots.items():
            r = value["readings"]
            quota, period = r["cpu_max"].split()
            e.check("resource_cpu23", value["affinity"] == [23], file=name)
            e.check("resource_8cpu_quota", quota != "max" and int(quota) == 8*int(period), file=name, observed=r["cpu_max"])
            e.check("resource_cpuset", cpu_set(r["cpuset_cpus"]) == list(range(80)), file=name)
            e.check("resource_smt", cpu_set(r["thread_siblings"]) == [23, 63], file=name)
            e.check("resource_no_exclusivity_claim", value["exclusive_physical_host_verified"] is False, file=name)
        for name in (n for n, value in snapshots.items() if "quiet_probe" in value):
            probe = snapshots[name]["quiet_probe"]
            e.check("quiet_probe_no_unexpected_activity", probe["unexpected_active_processes"] == [], file=name,
                    observed=probe["unexpected_active_processes"], scope=probe["scope"], sample_seconds=probe["sample_seconds"])
        for label, before, after in pairs:
            a, b = snapshots[before], snapshots[after]
            initial, final = cpu_stat(a["readings"]["cpu_stat"]), cpu_stat(b["readings"]["cpu_stat"])
            delta = {k: final[k]-initial[k] for k in sorted(set(initial) & set(final))}
            deltas[label] = {"before": initial, "after": final, "delta": delta}
            e.check("cgroup_counters_monotonic", set(initial) == set(final) and all(v >= 0 for v in delta.values()), phase=label)
            e.check("cgroup_no_throttling_increment", delta["nr_throttled"] == 0 and delta["throttled_usec"] == 0,
                    phase=label, nr_throttled_delta=delta["nr_throttled"], throttled_usec_delta=delta["throttled_usec"])
            initial_s = steal_counts(a["readings"].get("proc_stat", ""))
            final_s = steal_counts(b["readings"].get("proc_stat", ""))
            if all(n in initial_s and n in final_s for n in ("cpu", "cpu23", "cpu63")):
                values = {n: {"before": initial_s[n], "after": final_s[n],
                    "delta": {k: final_s[n][k]-initial_s[n][k] for k in initial_s[n]}}
                    for n in ("cpu", "cpu23", "cpu63")}
                steals[label] = {"available": True, "counters": values, "unit": "kernel jiffies; clock tick rate not archived"}
                e.check("host_visible_steal_monotonic", all(v["delta"]["steal_jiffies"] >= 0 for v in values.values()), phase=label)
            else:
                steals[label] = {"available": False, "reason": "Required /proc/stat CPU columns are absent; no zero inferred"}
            e.check("resource_pair_timestamp_order", datetime.fromisoformat(a["utc"]) <= datetime.fromisoformat(b["utc"]), phase=label)
        times = [snapshots["resources_before.json"]["utc"], add["created_utc"], state["launch"]["started_utc"]]
        for phase in state["launch"]["phases"]:
            entry = state["launch"]["phases"][phase]
            times += [snapshots["resources_before_"+phase+".json"]["utc"], entry["started_utc"], entry["finished_utc"],
                      snapshots["resources_after_"+phase+".json"]["utc"]]
        times += [snapshots["resources_after.json"]["utc"], state["launch"]["finished_utc"]]
        parsed = [datetime.fromisoformat(t) for t in times]
        e.check("launch_timestamp_order", parsed == sorted(parsed), observed=times)
        if supplemental is not None:
            for label, value, key in (("identity", state["identity_continuation"], "same_input"),
                                      ("supplemental", state["supplemental_continuation"], "supplemental")):
                stamps = [state["launch"]["finished_utc"], snapshots["resources_before_"+key+".json"]["utc"],
                          value["started_utc"], snapshots["resources_after_"+key+".json"]["utc"], value["finished_utc"]]
                parsed = [datetime.fromisoformat(t) for t in stamps]
                e.check("continuation_timestamp_order", parsed == sorted(parsed), phase=label, observed=stamps)

    for name, callback in (("header", header), ("sources", sources), ("runtime", runtime),
                           ("physical", physical), ("same_input", same_input),
                           ("supplementary", supplementary), ("resources", resources)):
        e.section(name, callback)
    for path, sha in list(e.files.items()):
        actual_path = Path(path) if Path(path).is_absolute() else ROOT/path
        try:
            e.check("read_artifact_stable", digest(actual_path) == sha, file=path)
        except OSError as exc:
            e.check("read_artifact_stable", False, file=path, error=str(exc))
    return {"schema": 1, "checked_utc": datetime.now(timezone.utc).isoformat(),
        "passed": all(c["passed"] for c in e.checks), "smoke": state.get("smoke"),
        "formal_evidence": state.get("smoke") is False,
        "supplemental_route": supplemental is not None,
        "original_launch_exit_code": state.get("launch", {}).get("exit_code"),
        "original_physical_validation_verified": state.get("validation", {}).get("verified"),
        "checks": e.checks, "failures": [c for c in e.checks if not c["passed"]],
        "sections": e.sections, "files": dict(sorted(e.files.items())), "audit_source_sha256": digest(__file__),
        "cgroup_cpu_stat": deltas, "steal": steals,
        "physical_host_exclusive": None, "exclusive_physical_host_verified": False,
        "scope": "Read-only platform, source/native manifest, physical archive census and recorded validation bindings; no new solver or request timing. Independent numerical replays remain separate run/audit publication gates.",
        "limitations": ["Container quietness and an eight-CPU quota do not establish exclusive physical cores, SMT siblings or shared cache.",
            "Zero throttling or host-visible steal deltas do not prove absence of per-request scheduler interference.",
            "Remote binaries are checked through archived manifests and loaded-library attestations, not reopened locally.",
            "Smoke binds its launch-time source snapshot and is never promoted to a formal experiment.",
            "Recorded validation hashes do not replace the independent raw numerical replay performed by the publication gate."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hop", type=Path)
    parser.add_argument("--supplemental-validation", type=Path,
                        help="Explicit additive route; never hides the failed original launch or accumulated-rollout verdict")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a fresh platform-audit output; preserve failed checks")
    value = audit(args.campaign, args.hop, args.supplemental_validation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": value["passed"], "checks": len(value["checks"]), "failures": value["failures"]}))
    if not value["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

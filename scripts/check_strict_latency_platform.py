"""Independent source/platform/raw-archive gate for the strict-latency retest.

Unchanged runtime/resource/worker checks and raw identity/ledger checks are
compiled from hash-pinned prior validators into private globals. The only
redirects are the declared study imports and prior-PACES trace-arm label.
Workflow/source/selection/ownership admission are checked explicitly here.
No native solve, new timing, GC intervention or physical reintegration runs.
"""
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import check_certificate_closed_loop_platform as prior
from scripts import check_certificate_closed_loop_statistics as raw
from experiments.strict_latency import run, audit as numerical, backend, _reuse
from experiments.strict_latency.ownership_probe import attempt_comparison
from experiments.algorithm_confirmation.engineering.runtime_ocp_probe import identity as owner_identity

HERE = ROOT/"experiments/strict_latency"
MODES = prior.MODES
PINNED = {
    "check_certificate_closed_loop_platform.py":"9f4e2c681ee0c1e19c71a65d91143a981fcc10008f917ab02c80da1f1f782d89",
    "check_certificate_closed_loop_statistics.py":"deb4d009dcd5cb3c6304f4c26e49f4ee1b9bac28fe30151ffa769c39d4ce05c3",
}


class StudyImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module and node.module.startswith("experiments.certificate_closed_loop"):
            node.module = node.module.replace("experiments.certificate_closed_loop",
                                            "experiments.strict_latency",1)
        return node

    def visit_Dict(self, node):
        self.generic_visit(node)
        keys = [k.value if isinstance(k,ast.Constant) else None for k in node.keys]
        values = [v.value if isinstance(v,ast.Constant) else None for v in node.values]
        if keys == ["full","previous_paces","paces"] and values == ["full","paces","combined"]:
            node.values[1] = ast.copy_location(ast.Constant("combined"),node.values[1])
        return node


def inherited(name, context, *, statistics=False, manifest_only=False):
    """Extract one reviewed function; never mutate old module globals/code."""
    module = raw if statistics else prior
    path = Path(module.__file__)
    if prior.digest(path) != PINNED[path.name]:
        raise ValueError("Pinned independent validator changed: "+path.name)
    tree = ast.parse(path.read_text(),filename=str(path))
    container = tree.body if statistics else next(n for n in tree.body
        if isinstance(n,ast.FunctionDef) and n.name == "audit").body
    function = deepcopy(next(n for n in container if isinstance(n,ast.FunctionDef) and n.name == name))
    if manifest_only:
        cuts = [i for i,n in enumerate(function.body) if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id == "commands" for t in n.targets)]
        # All native manifest checks precede this one, hash-pinned boundary;
        # only the old campaign commands are replaced for the new workflow.
        if statistics or name != "runtime" or len(cuts) != 1:
            raise ValueError("Runtime manifest extraction boundary changed")
        function.body = function.body[:cuts[0]]
    function = StudyImports().visit(function)
    isolated = module.__dict__ | context
    compiled = ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    exec(compile(compiled,str(path),"exec"),isolated)
    return isolated[name]


def selection_evidence(e, selection):
    e.check("implementation_selection_contract", selection["control_parameter_retuning"] is False
        and selection["constraint_or_precision_change"] is False
        and selection["selected_interval_variant"] == "neighbors"
        and selection["cold_ordering_enabled"] is True
        and selection["development_starts"] == 8 and selection["cold_comparison_groups"] == 48)
    e.bindings(HERE,selection["evidence_sha256"],"selected_development_evidence_hash")
    source_starts = [s for s in e.read(ROOT/"experiments/shared_face/inputs.json")["starts"]
                     if s["cohort"] == "development"]
    wanted = [{"state":s["x0"],"previous_controls":None,"elapsed_stages":0,
               "start_id":s["start_id"]} for s in source_starts]
    for stage in ("cold_initial","cold_order"):
        directory = HERE/"engineering"/stage
        reg, summary = e.read(directory/"registration.json"),e.read(directory/"summary.json")
        e.bind(directory/"returns.jsonl.gz")
        e.check("development_population",reg["samples"] == wanted and reg["passes"] == 6
                and reg["modes"] == list(MODES),stage=stage)
        expected = [(p,i) for p in range(6) for i in
                    (range(8) if p%2 == 0 else reversed(range(8)))]
        seen, timings, same = [],{m:[] for m in MODES},True
        for record in raw.rows(directory/"returns.jsonl.gz"):
            p,i = record["pass_index"],record["fixture"]
            seen.append((p,i))
            shift = (p+i)%4
            order = MODES[shift:]+MODES[:shift]
            same &= record["sample"] == wanted[i] and record["order"] == list(order)
            same &= set(record["outputs"]) == set(MODES)
            for m in MODES:
                plan = record["outputs"][m]
                timings[m].append(plan["wall_ns"]*1e-6)
                if m != "fixed_refined":
                    same &= raw.decision_equal(record["outputs"]["full"],plan)
        e.check("development_raw_decisions",seen == expected and same
                and summary["groups"] == 48 and summary["bitwise"] is True
                and summary["unchanged_sources"] is True,stage=stage)
        for m in MODES:
            e.check("development_raw_p95",float(np.quantile(timings[m],.95)) ==
                    summary["statistics"][m]["wall_ms"]["p95"],stage=stage,arm=m)
        if stage == "cold_order":
            e.check("selection_p95_reconstructed",selection["cold_identity_passed"] is True
                and selection["cold_candidate_p95_ms"] == float(np.quantile(timings["paces"],.95))
                and selection["cold_prior_p95_ms"] == float(np.quantile(timings["previous_paces"],.95)))


def ownership_evidence(e):
    scope = {}
    for mode,count in (("full",11),("paces",11),("fixed_refined",3)):
        directory = HERE/"validation/ownership_native"/mode
        summary = e.read(directory/"summary.json")
        # Full scan and PACES deliberately use the exact same input file.
        input_path = HERE/f"validation/ownership_inputs_{'fixed_refined' if mode == 'fixed_refined' else 'full'}.json"
        inputs = e.read(input_path)
        e.check("ownership_source_runtime_binding",summary["source_bindings"] == backend.source_binding()
                and summary["probe_source_sha256"] == e.bind(HERE/"ownership_probe.py")
                and summary["inputs_sha256"] == e.bind(input_path)
                and summary["pairs_sha256"] == e.bind(directory/"pairs.jsonl.gz")
                and summary["affinity"] == [23] and summary["runtime"]["target"] == "AVX",arm=mode)
        pairs = list(raw.rows(directory/"pairs.jsonl.gz"))
        exact = len(pairs) == len(inputs) == count
        natural = 0
        for row,sample in zip(pairs,inputs,strict=True):
            decision = owner_identity(row["before"],row["after"])
            attempts = attempt_comparison(row["before"],row["after"])
            exact &= (row["input"] == sample and decision["bitwise"] and attempts["passed"]
                      and row["comparison"] == {"decision":decision,"attempts":attempts})
            natural += bool(row["before"].get("refinement_fallback"))
        synthetic = mode == "fixed_refined"
        e.check("ownership_native_raw_identity",exact and summary["passed"] is True
                and all(v is True for v in summary["checks"].values()) and summary["pairs"] == count
                and summary["synthetic_exact_status_injection"] is synthetic
                and summary["native_gn_fallback_pairs"] == natural
                and summary["natural_fallback_pairs"] == (0 if synthetic else natural)
                and natural >= 1,arm=mode)
        e.check("ownership_options_capsules_preserved",summary["metadata"]["native_owner_and_options_identity_preserved"] is True
                and summary["metadata"]["gc_policy_unchanged"] is True,arm=mode)
        scope[mode] = {"pairs":count,"native_retry_pairs":natural,"synthetic_status_injection":synthetic}
    return scope


def audit(campaign,hop=None,supplemental=None):
    campaign = Path(campaign).resolve()
    hop = Path(hop).resolve() if hop else ROOT.parents[1]/"work/hop"
    supplemental = Path(supplemental).resolve() if supplemental else None
    e,state,deltas,steals = prior.Evidence(),{},{},{}
    context = dict(e=e,state=state,deltas=deltas,steals=steals,campaign=campaign,hop=hop,supplemental=None)
    original_workers = inherited("workers",context)

    def header():
        state.update(launch=e.read(campaign/"launch_status.json"),
            addendum=e.read(campaign/"platform_addendum.json"),reg=e.read(campaign/"data/registration.json"),
            completion=e.read(campaign/"data/completion.json"),validation=e.read(campaign/"data/validation.json"))
        launch,add,reg = state["launch"],state["addendum"],state["reg"]
        smoke = reg["smoke"]
        state.update(smoke=smoke,kinds=("smoke",) if smoke else ("immediate","measured"),
                     phases=("smoke",) if smoke else ("closed_loop","same_input"))
        e.check("declared_study_population",type(smoke) is bool and add["smoke"] is smoke
            and reg["study"] == "strict_latency" and reg["expected_episodes"] == (32 if smoke else 960)
            and reg["expected_scheduled_releases"] == 20*reg["expected_episodes"]
            and set(reg["schedules"]) == set(state["kinds"]) and reg["modes"] == list(MODES)
            and reg["selection_performed"] is False)
        e.check("launch_completed",launch["started"] is True and launch.get("exit_code") == 0
            and not launch.get("error") and set(launch["phases"]) == set(state["phases"])
            and all(p["exit_code"] == 0 for p in launch["phases"].values()))
        expected = {"platform_addendum.json","resources_before.json","resources_after.json"}
        for phase in state["phases"]:
            expected.update({phase+".log","resources_before_"+phase+".json","resources_after_"+phase+".json"})
        if not smoke: expected.add("measurement_workflow.json")
        e.check("launch_evidence_census",set(launch["evidence_sha256"]) == expected)
        e.bindings(campaign,launch["evidence_sha256"],"launch_evidence_hash")
        e.check("no_physical_exclusivity_inferred",add["physical_host_exclusive"] is None
                and add["exclusive_physical_host_verified"] is False)
        e.check("registered_cpu_gc",reg["affinity"] == [23] and reg["normal_gc"] is True and add["cpu"] == 23)
        done = state["completion"]
        e.check("physical_completion",done["run_completed"] is True and done["error"] is None
            and done["sources_unchanged"] is True and done["runtime_unchanged"] is True
            and done["registration_sha256"] == e.bind(campaign/"data/registration.json"))
        e.bindings(campaign/"data",done["files"],"completed_physical_file_hash")
        if not smoke:
            work = e.read(campaign/"measurement_workflow.json")
            state["workflow"] = work
            verdict = state["validation"]["verified"]
            e.check("legacy_verdict_retained_by_workflow",work["original_validation_verified"] is verdict
                and work["original_validation_sha256"] == e.bind(campaign/"data/validation.json")
                and work["original_exception"] == (None if verdict else "Physical integrity validation incomplete; evidence retained")
                and work["supplementary_requested"] is True and work["supplementary_complete"] is True
                and work["source_sha256"] == e.bind(ROOT/"experiments/certificate_closed_loop/workflow.py"))

    def sources():
        reg,add = state["reg"],state["addendum"]
        previous_path = ROOT/"experiments/certificate_closed_loop/rental/data/registration.json"
        old = e.read(previous_path)
        e.check("original_661_sources_retained",len(old["sources"]) == 661
            and all(reg["sources"].get(k) == v for k,v in old["sources"].items())
            and reg["preceding_manifest_sha256"] == e.bind(previous_path))
        e.bindings(ROOT,old["sources"],"original_661_source_hash")
        e.check("registered_all_source_census",reg["sources"] == add["source_map"]
                and reg["engine_bindings"] == add["engine_bindings"] == _reuse.bindings())
        snapshot = add["source_snapshot"]
        e.check("source_snapshot_census",set(snapshot) == {p.name for p in (campaign/"source").iterdir() if p.is_file()})
        e.bindings(campaign/"source",snapshot,"source_snapshot_hash")
        for name,sha in reg["sources"].items():
            if name.startswith("experiments/strict_latency/"):
                e.check("additive_source_snapshot_bound",snapshot.get(Path(name).name) == sha,file=name)
        if not state["smoke"]:
            e.check("formal_all_sources_exact",reg["sources"] == run.source_map())
            e.bindings(ROOT,reg["sources"],"formal_current_source_hash")
        e.check("launcher_snapshot_bound",snapshot["campaign.py"] == add["launcher_sha256"])
        selection = e.read(HERE/"selection.json")
        e.check("actual_selection_bound",selection == reg["implementation_selection"]
            and e.bind(HERE/"selection.json") == snapshot["selection.json"]
            == reg["sources"]["experiments/strict_latency/selection.json"])
        selection_evidence(e,selection)
        e.check("frozen_inputs_and_control_selection",reg["inputs_sha256"] == e.bind(ROOT/"experiments/shared_face/inputs.json")
            and reg["inputs"] == e.read(ROOT/"experiments/shared_face/inputs.json")
            and reg["selection_sha256"] == e.bind(ROOT/"experiments/numerical_certification/data/selection.json"))
        historical = e.read(ROOT/"experiments/first_tick/data/immediate/manifest.json")
        e.check("hop_source_unchanged",add["hop_commit"] == historical["hop_revision"]
            and add["hop_systems_sha256"] == historical["plant_sha256"] == e.bind(hop/"systems.py")
            and subprocess.check_output(["git","-C",str(hop),"rev-parse","HEAD"],text=True).strip() == add["hop_commit"])

    def runtime():
        inherited("runtime",context,manifest_only=True)()
        commands = dict(state["addendum"]["commands"])
        e.check("command_phase_census",list(commands) == list(state["phases"]))
        for phase,command in commands.items():
            module = {"smoke":"run","closed_loop":"workflow","same_input":"audit"}[phase]
            e.check("command_uses_declared_native_workflow",command[0] == state["spec"]["current"]["python"]
                and command[command.index("-m")+1] == "experiments.strict_latency."+module
                and command[command.index("--runtimes")+1].endswith("/native-avx/worker_runtimes.json")
                and "--limit" not in command and ("--smoke" in command) == (phase == "smoke"),phase=phase)
        if not state["smoke"]:
            command = commands["same_input"]
            e.check("six_balanced_identity_passes",command[command.index("--passes")+1] == "6")

    def workers(kind,directory,arms):
        original_workers(kind,directory,arms)
        setup = e.read(directory/"setup.json")
        for arm in arms:
            item = setup[arm]
            if arm in ("full","paces"):
                certificate = item["numerical_certificate"]
                e.check("selected_interval_attestation",certificate["variant"] == "neighbors"
                    and certificate["source_sha256"] == state["reg"]["sources"]["experiments/strict_latency/interval_bounds.c"]
                    and certificate["python_source_sha256"] == state["reg"]["sources"]["experiments/strict_latency/interval_bounds.py"]
                    and certificate["environment_supported"] is True,cohort=kind,arm=arm)
            e.check("cold_schedule_selected_only_for_paces",item["strict_latency_cold_ordering"] is (arm == "paces"),cohort=kind,arm=arm)
            if arm == "previous_paces":
                e.check("previous_controller_unmodified","strict_latency_ownership" not in item
                    and item["closed_loop_frozen_backend"] == "combined",cohort=kind)
            else:
                ownership = item["strict_latency_ownership"]
                e.check("common_ownership_implementation",all(ownership.get(k) == v for k,v in backend.source_binding().items())
                    and ownership["gc_policy_unchanged"] is True
                    and ownership["native_owner_and_options_identity_preserved"] is True,cohort=kind,arm=arm)
                probe = e.read(HERE/"validation/ownership_native"/arm/"summary.json")
                e.check("ownership_probe_matches_acquisition",probe["options"] == item["options"]
                    and probe["runtime"]["manifest_sha256"] == item["runtime"]["manifest_sha256"]
                    and probe["runtime"]["library_hashes"] == item["runtime"]["library_hashes"],cohort=kind,arm=arm)
    context["workers"] = workers

    def physical():
        reg,legacy = state["reg"],state["validation"]
        validation = legacy if supplemental is None else e.read(supplemental/"summary.json")
        state["accepted_validation"] = validation
        e.check("separate_physical_replay_verified",validation["verified"] is True
                and validation["complete_physical_validation"] is True)
        if supplemental is None:
            e.check("legacy_validation_bound",validation["completion_bindings"] is True
                and validation["smoke"] is state["smoke"]
                and set(validation["cohorts"]) == set(state["kinds"])
                and validation["registration_sha256"] == e.bind(campaign/"data/registration.json"))
        observations,requests,cold_count = [],[],0
        for kind in state["kinds"]:
            directory = campaign/"data"/kind
            manifest = e.read(directory/"manifest.json")
            count = {"smoke":32,"immediate":192,"measured":768}[kind]
            e.check("physical_kind_complete",manifest["kind"] == kind and manifest["episodes"] == manifest["expected_episodes"] == count
                and manifest["run_completed"] is True and manifest["error"] is None and not manifest["close_errors"],cohort=kind)
            e.check("physical_schedule_unchanged",reg["schedules"][kind] == run.tasks_for(reg["inputs"],kind,state["smoke"]),cohort=kind)
            e.bindings(directory,{a["file"]:a["sha256"] for a in manifest["archives"]},"physical_raw_shard_hash")
            census = run.check_episode_census(directory,reg,kind)
            replay = validation["cohorts"][kind]["physical_replay"]
            e.check("physical_census_and_replay_bound",census == validation["cohorts"][kind]["census"]
                and replay["verified"] is True and replay["complete"] is True and replay["episodes"] == count
                and replay["manifest_sha256"] == e.bind(directory/"manifest.json"),cohort=kind)
            if supplemental is None:
                e.check("legacy_physical_proof_unchanged",replay == e.read(directory/"verification.json"),cohort=kind)
            workers(kind,directory,MODES)
            for index,episode in enumerate(run.load_episodes(directory)):
                for plan in episode["plans"]:
                    if plan["delivery_status"] == "busy": continue
                    requests.append({"kind":kind,"episode_index":index,"cycle":plan["cycle"],
                        "source_plan_sha256":raw.value_hash(plan),"delivery_status":plan["delivery_status"],
                        "mode":episode["mode"],"case_id":episode["case_id"],"phase":episode["phase"],
                        "budget_ms":episode["budget_ms"],"T":plan.get("T"),"failed_planner_return":"error" in plan})
                    if episode["mode"] == "paces" and "error" not in plan:
                        check = numerical.cold_schedule(plan,{"previous_controls":plan["previous_controls"]})
                        e.check("physical_cold_schedule",check["passed"],cohort=kind,episode=index,cycle=plan["cycle"],
                                failures=[k for k,v in check["checks"].items() if not v])
                        cold_count += 1
                    if kind == "immediate" and episode["mode"] == "paces" and plan["cycle"] in (0,7,19):
                        observations.append({"case_id":episode["case_id"],"cycle":plan["cycle"],
                            "source_plan_sha256":raw.value_hash(plan),"input_sha256":raw.value_hash(run.payload(plan))})
        state.update(source_observations=observations,source_requests=requests,cold_trace_count=cold_count)
        logs = e.read(campaign/"data/worker_logs.json")
        e.bindings(campaign/"data",logs["files"],"physical_worker_log_hash")
        e.check("physical_worker_log_census",set(logs["files"]) == {
            f"worker_logs/{kind}/{arm}/worker.log" for kind in state["kinds"] for arm in MODES})

    def supplementary():
        if supplemental is None: return
        proof = inherited("check_supplemental",{},statistics=True)(supplemental,campaign/"data",
                {"_source_requests":state["source_requests"]})
        state["supplemental_recheck"] = proof
        e.check("independent_supplementary_ledger",proof["verified"] is True)
        for name in ("registration.json","completion.json","summary.json"):
            e.bind(supplemental/name)
        reg,summary = e.read(supplemental/"registration.json"),e.read(supplemental/"summary.json")
        e.bindings(supplemental,summary["raw_files"],"supplemental_raw_ledger_hash")
        e.bindings(ROOT,reg["supplemental_source_hashes"],"supplemental_source_hash")
        e.check("predeclared_supplemental_sources",all(state["reg"]["sources"].get(k) == v
            for k,v in reg["supplemental_source_hashes"].items()))
        e.check("supplemental_workflow_binding",state["workflow"]["supplementary_summary_sha256"] == e.bind(supplemental/"summary.json"))

    def same_input():
        inherited("same_input",context)()
        if state["smoke"]: return
        proof = inherited("check_identity",{},statistics=True)(campaign/"audit",state["source_observations"])
        state["same_input_recheck"] = proof
        e.check("independent_complete_same_input_decisions",proof["verified"] is True)
        samples = e.read(campaign/"audit/inputs.json")
        for row in numerical.raw_rows(campaign/"audit"):
            check = numerical.cold_schedule(row["outputs"]["paces"],samples[row["fixture"]])
            e.check("independent_cold_schedule_trace",check["passed"],pass_index=row["pass"],fixture=row["fixture"],
                    failures=[k for k,v in check["checks"].items() if not v])

    callbacks = (("header",header),("sources_and_selection",sources),("runtime",runtime),
        ("native_ownership",lambda:state.update(ownership=ownership_evidence(e))),
        ("physical",physical),("supplementary",supplementary),("same_input",same_input),
        ("resources",inherited("resources",context)))
    for name,callback in callbacks: e.section(name,callback)
    for path,sha in tuple(e.files.items()):
        actual = Path(path) if Path(path).is_absolute() else ROOT/path
        try:
            e.check("read_artifact_stable",prior.digest(actual) == sha,file=path)
        except OSError as exc:
            e.check("read_artifact_stable",False,file=path,error=str(exc))
    return {"schema":1,"checked_utc":datetime.now(timezone.utc).isoformat(),
        "passed":all(c["passed"] for c in e.checks),"smoke":state.get("smoke"),
        "formal_evidence":state.get("smoke") is False,"supplemental_route":supplemental is not None,
        "original_physical_validation_verified":state.get("validation",{}).get("verified"),
        "checks":e.checks,"failures":[c for c in e.checks if not c["passed"]],"sections":e.sections,
        "files":dict(sorted(e.files.items())),"audit_source_sha256":prior.digest(__file__),
        "inherited_validator_sha256":PINNED,"cgroup_cpu_stat":deltas,"steal":steals,
        "ownership":state.get("ownership"),"same_input":state.get("same_input_recheck"),
        "supplemental":state.get("supplemental_recheck"),"physical_cold_traces":state.get("cold_trace_count"),
        "physical_host_exclusive":None,"exclusive_physical_host_verified":False,
        "scope":"Source/platform/complete archive and independently rebuilt raw numerical identity/ledger checks; no native solve or new timing.",
        "limitations":["Container quietness, quota and host-visible counters cannot establish exclusive physical cores/cache.",
            "Numerical replay uses recorded native proof plus independent raw identity/ledger reconstruction; no cross-platform reintegration.",
            "Development source hashes describe their historical runs; later source changes are separately frozen before formal acquisition.",
            "Native ownership clocks are order-confounded and are not admitted as performance evidence."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--hop",type=Path)
    parser.add_argument("--supplemental-validation",type=Path)
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError("Preserve previous verdict; choose a fresh output")
    result = audit(args.campaign,args.hop,args.supplemental_validation)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as stream: json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"passed":result["passed"],"checks":len(result["checks"]),"failures":result["failures"]}))
    if not result["passed"]: raise SystemExit(1)


if __name__ == "__main__":
    main()

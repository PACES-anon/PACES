"""Read-only archive audit for the certificate-budget rented-instance run.

Checks recorded resources, launch/source hashes and native-runtime provenance.
It does not connect to the instance, run numerical solvers, or infer physical
host isolation from container quietness. Only the requested new JSON is written.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("full", "paces", "budget", "witness", "combined")


def digest(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            result.update(chunk)
    return result.hexdigest()


def audit(campaign):
    campaign=Path(campaign).resolve()
    checks=[];files={}
    def label(path):
        path=Path(path).resolve()
        return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    def bind(path):
        path=Path(path);value=digest(path);files[label(path)]=value;return value
    def read(path):
        bind(path)
        return json.loads(Path(path).read_text())
    def check(name, condition, **details):
        checks.append({"check":name,"passed":bool(condition),**details})
    def cpu_stat(value):
        return {line.split()[0]:int(line.split()[1]) for line in
                value["readings"]["cpu_stat"].splitlines()}
    def cpus(value):
        result=set()
        for segment in value.split(","):
            lo,*hi=map(int,segment.split("-"));result.update(range(lo,(hi[0] if hi else lo)+1))
        return sorted(result)

    launch=read(campaign/"launch_status.json")
    addendum=read(campaign/"platform_addendum.json")
    reg=read(campaign/"data/registration.json")
    manifest=read(campaign/"data/candidate_manifest.json")
    completion=read(campaign/"data/completion.json")
    summary=read(campaign/"data/summary.json")
    check("launch_started",launch["started"] is True)
    check("launch_exit_zero",launch["exit_code"]==0,observed=launch["exit_code"])
    expected_evidence={"launch.log","platform_addendum.json","resources_before.json","resources_after.json"}
    check("launch_evidence_census",set(launch["evidence_sha256"])==expected_evidence,
          observed=sorted(launch["evidence_sha256"]))
    for name,expected in sorted(launch["evidence_sha256"].items()):
        actual=bind(campaign/name)
        check("launch_evidence_hash",actual==expected,file=name,expected=expected,observed=actual)
    check("launcher_source",bind(ROOT/"experiments/certificate_budget/campaign.py")==addendum["launcher_sha256"],
          recorded_sha256=addendum["launcher_sha256"])
    check("pre_resource_binding",bind(campaign/"resources_before.json")==addendum["resources_before_sha256"])
    check("formal_launch_scope",addendum["cohort"]=="all" and addendum["passes"]==6 and addendum["cpu"]==23)
    check("formal_registered_scope",reg["passes"]==6 and reg["arms"]==list(ARMS)
          and reg["input_indices"]==list(range(192)) and reg["raw_layout"]=="per_pass")
    check("summary_complete",summary["verified"] is True and summary["protocol_complete"] is True
          and summary["observations"]==192 and summary["returns"]==5760)
    check("completion_binding",completion["verified"] is True
          and completion["summary_sha256"]==bind(campaign/"data/summary.json"))
    for name,key in (("candidate_manifest.json","candidate_manifest_sha256"),
                     ("input_registration.json","input_registration_sha256"),
                     ("inputs.json","inputs_sha256")):
        actual=bind(campaign/"data"/name)
        check("plan_data_identity",actual==bind(campaign/"plan"/name),file=name)
        check("registered_input_binding",actual==reg[key],file=name,recorded_sha256=reg[key])
    check("registered_selection_binding",bind(campaign/"data/selection.json")==reg["selection_sha256"])
    check("source_registry_identity",reg["sources"]==manifest["sources"],count=len(reg["sources"]))
    for name,expected in sorted(manifest["sources"].items()):
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT):
            check("registered_source_hash",False,file=name,reason="source escapes repository")
            continue
        actual=bind(path)
        check("registered_source_hash",actual==expected,file=name,expected=expected,observed=actual)
    raw_files=summary["raw_files"]
    expected_raw={f"pairs-{p:03d}.jsonl.gz" for p in range(6)}
    check("raw_shard_census",set(raw_files)==expected_raw
          and {p.name for p in (campaign/"data").glob("pairs*.jsonl.gz")}==expected_raw)
    for name,expected in sorted(raw_files.items()):
        check("raw_shard_hash",bind(campaign/"data"/name)==expected,file=name)
    aggregate=hashlib.sha256(json.dumps(raw_files,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    check("raw_aggregate_identity",aggregate==summary["raw_sha256"],observed=aggregate)

    runtime=campaign/"runtime"
    expected_runtime={"worker_runtimes.json","current_dependency_manifest.json","current_runtime_manifest.json",
                      "previous_dependency_manifest.json","previous_runtime_manifest.json"}
    check("runtime_copy_census",set(addendum["runtime_files"])==expected_runtime
          and {p.name for p in runtime.iterdir() if p.is_file()}==expected_runtime)
    for name,expected in sorted(addendum["runtime_files"].items()):
        actual=bind(runtime/name)
        check("runtime_archived_copy_hash",actual==expected,file=name,expected=expected,observed=actual)
    spec=read(runtime/"worker_runtimes.json")
    current=read(runtime/"current_runtime_manifest.json")
    current_dep=read(runtime/"current_dependency_manifest.json")
    previous=read(runtime/"previous_runtime_manifest.json")
    previous_dep=read(runtime/"previous_dependency_manifest.json")
    recorded=reg["runtime"]
    check("runtime_original_spec_hash",recorded["specification_sha256"]==bind(runtime/"worker_runtimes.json"))
    check("runtime_used_spec_subset",recorded["specification"]=={"current":spec["current"]},
          note="Original specification also has unused GENERIC; campaign explicitly selects only current AVX.")
    check("runtime_dependency_original_copy_hash",recorded["dependencies"]["current"]["sha256"]==bind(runtime/"current_dependency_manifest.json"))
    check("runtime_dependency_original_copy_contents",recorded["dependencies"]["current"]["contents"]==current_dep)
    check("runtime_current_manifest_alias",spec["current"]["dependency_manifest"]==spec["current"]["runtime_manifest"]
          and bind(runtime/"current_dependency_manifest.json")==bind(runtime/"current_runtime_manifest.json"))
    check("runtime_reference_copy_contents",current["reference_runtime"]==previous)
    for key in ("acados_commit","casadi_version","python","source","openmp"):
        check("runtime_previous_dependency_consistency",previous_dep[key]==previous[key],field=key)
    # The bootstrap manifest keys files by relative path and includes soname
    # aliases plus the renderer; the runtime manifest keys three loaded libs.
    # Compare each actual library/alias, not these different-schema dictionaries.
    for name,expected in previous["library_hashes"].items():
        relative="deps/acados/lib/"+name
        check("runtime_previous_library_copy_binding",previous_dep["library_hashes"].get(relative)==expected,
              file=relative,expected=expected,observed=previous_dep["library_hashes"].get(relative))
    aliases={name:sha for name,sha in previous_dep["library_hashes"].items()
             if name.startswith("deps/acados/lib/libblasfeo.so.")}
    check("runtime_previous_blasfeo_aliases",bool(aliases)
          and all(sha==previous["library_hashes"]["libblasfeo.so"] for sha in aliases.values()),observed=aliases)
    check("runtime_previous_renderer_binding",previous_dep["library_hashes"]["deps/acados/bin/t_renderer"]==previous["renderer_sha256"])
    check("runtime_avx_target",current["hpipm_target"]=="AVX")
    check("runtime_no_openmp",current["openmp"] is False)
    check("runtime_single_thread_env",all(spec["current"]["env"][k]=="1" for k in
          ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS")))
    command=addendum["measure_command"]
    check("runtime_launch_interpreter",command[0]==spec["current"]["python"])
    check("runtime_launch_spec_path",command[command.index("--runtimes")+1].endswith("/native-avx/worker_runtimes.json"))
    check("runtime_launch_six_passes",command[command.index("--passes")+1]=="6" and "--idle-confirmed" in command
          and "--limit" not in command and "--cohort" not in command)
    setup=read(campaign/"data/setup.json");closed=read(campaign/"data/closed.json")
    check("worker_arm_census",set(setup)==set(closed)==set(ARMS))
    for arm in ARMS:
        pre,post=setup[arm],closed[arm]
        for boundary,entry in (("setup",pre),("close",post)):
            worker=entry["runtime"]
            check("worker_affinity",entry["affinity"]==[23],arm=arm,boundary=boundary,observed=entry["affinity"])
            check("worker_current_runtime_hash",worker["manifest_sha256"]==bind(runtime/"current_runtime_manifest.json"),arm=arm,boundary=boundary)
            check("worker_recorded_library_hashes",worker["library_hashes"]==current["library_hashes"],arm=arm,boundary=boundary,
                  note="Recorded loaded-library attestation checked; remote binaries not reopened by this audit.")
            check("worker_avx",worker["target"]=="AVX",arm=arm,boundary=boundary)
            check("worker_normal_gc",entry["gc_enabled"] is True,arm=arm,boundary=boundary)
        check("worker_runtime_lifetime",pre["runtime"]==post["runtime"],arm=arm)
        check("worker_options_lifetime",pre["options"]==post["options"]==setup["full"]["options"],arm=arm)
        check("worker_gc_thresholds",pre["gc_threshold"]==post["gc_threshold"]==setup["full"]["gc_threshold"],arm=arm)

    resource_names=("resources_before.json","resources_after.json","data/resources_before.json","data/resources_after.json")
    snapshots={name:read(campaign/name) for name in resource_names}
    for name,value in snapshots.items():
        readings=value["readings"];quota,period=readings["cpu_max"].split()
        check("resource_affinity",value["affinity"]==[23],file=name,observed=value["affinity"])
        check("resource_8cpu_quota",quota!="max" and int(quota)==8*int(period),file=name,observed=readings["cpu_max"])
        check("resource_cpuset",cpus(readings["cpuset_cpus"])==list(range(80)),file=name,observed=readings["cpuset_cpus"])
        check("resource_host_exclusivity_unverified",value["exclusive_physical_host_verified"] is False,file=name)
        check("resource_smt_topology",cpus(readings["thread_siblings"])==[23,63],file=name,observed=readings["thread_siblings"])
    check("registered_affinity",reg["affinity"]==[23])
    check("registered_instance_reservation",reg["resource_declaration"]["idle_confirmed"] is True)
    check("registered_no_host_exclusivity",reg["resource_declaration"]["exclusive_physical_host_verified"] is False)
    quiet={"launcher":snapshots["resources_before.json"]["quiet_probe"],
           "measurement":read(campaign/"data/quiet_probe.json")}
    for name,value in quiet.items():
        check("quiet_probe_no_unexpected_work",value["unexpected_active_processes"]==[],probe=name,
              observed=value["unexpected_active_processes"],sample_seconds=value["sample_seconds"],
              threshold_cpu_seconds=value["threshold_cpu_seconds"],scope=value["scope"])
    deltas={}
    for name,before,after in (("launcher","resources_before.json","resources_after.json"),
                              ("measurement","data/resources_before.json","data/resources_after.json")):
        a,b=cpu_stat(snapshots[before]),cpu_stat(snapshots[after])
        delta={k:b[k]-a[k] for k in sorted(set(a).intersection(b))}
        deltas[name]={"before":a,"after":b,"delta":delta}
        check("cgroup_counters_monotonic",all(v>=0 for v in delta.values()),boundary=name)
        check("cgroup_no_throttling_increment",delta["nr_throttled"]==0 and delta["throttled_usec"]==0,boundary=name,
              nr_throttled_delta=delta["nr_throttled"],throttled_usec_delta=delta["throttled_usec"])
    times=[snapshots["resources_before.json"]["utc"],addendum["created_utc"],launch["started_utc"],
           snapshots["data/resources_before.json"]["utc"],reg["created_utc"],
           snapshots["data/resources_after.json"]["utc"],completion["finished_utc"],
           snapshots["resources_after.json"]["utc"],launch["finished_utc"]]
    parsed=[datetime.fromisoformat(value) for value in times]
    check("recorded_timestamp_order",parsed==sorted(parsed),observed=times,
          note="Local recorded clocks only; no independent timestamp authority.")
    check("read_artifacts_stable",all(digest(ROOT/name if not Path(name).is_absolute() else Path(name))==sha for name,sha in files.items()))
    return {"schema":1,"checked_utc":datetime.now(timezone.utc).isoformat(),
        "passed":all(c["passed"] for c in checks),"checks":checks,
        "failures":[c for c in checks if not c["passed"]],"files":dict(sorted(files.items())),
        "audit_source_sha256":digest(__file__),"cgroup_cpu_stat":deltas,
        "steal":{"available":False,"reason":"Archived snapshots have cgroup cpu.stat and pressure, but no /proc/stat CPU steal counter; no steal delta can be reconstructed."},
        "scope":"Read-only archive integrity, launch/resource conditions and recorded native-runtime provenance. No solver replay or remote binary reinspection.",
        "physical_host_exclusive":None,"exclusive_physical_host_verified":False,
        "limitations":["Container quietness and quota do not establish physical-host or shared-cache exclusivity.",
            "Zero campaign throttling increments do not prove zero per-request scheduling interference.",
            "Binary identity is checked against archived manifest and pre/post loaded-library attestations; binaries remain remote and were not reopened here.",
            "Resource timestamps are internally ordered records, not independent trusted timestamps.",
            "The unused GENERIC runtime is archived for build provenance; all five measured arms use current AVX."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError("Use a fresh audit output")
    result=audit(args.campaign)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"passed":result["passed"],"checks":len(result["checks"]),
        "files":len(result["files"]),"failures":result["failures"],"steal_available":False}))
    if not result["passed"]:raise SystemExit(1)


if __name__=="__main__":main()

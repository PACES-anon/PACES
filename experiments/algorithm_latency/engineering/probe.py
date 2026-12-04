"""All-candidate development replay; no final selection or retained evaluation."""
import argparse
from collections import Counter, defaultdict
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from experiments.refinement_latency.engineering.native_profile import ROOT, digest, read, write, select, snapshot_sources

HERE=Path(__file__).resolve().parent
BASELINE="free3_face3_pi0_zero"
CYCLES=(0,1,2,7,8,19)
PASSES=6
COUNT=96


def canonical(value):return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)
def value_hash(value):return hashlib.sha256(canonical(value).encode()).hexdigest()


def catalog():
    from experiments.algorithm_latency.controller import candidates
    result=candidates()
    if len(result)!=12 or BASELINE not in result:raise ValueError("The complete declared twelve-configuration grid is required")
    return {key:result[key] for key in sorted(result)}


def family(config):return "pi"+str(int(config["proposal_costate_seed"]))+"_"+config["nominal_tail"]


def schedule(count=COUNT, names=None):
    names=tuple(names or catalog())
    if len(names)!=12 or len(set(names))!=12:raise ValueError("Schedule requires twelve distinct candidates")
    result=[]
    for p in range(PASSES):
        for i in (range(count) if p%2==0 else reversed(range(count))):
            shift=(i+4*(p//2))%12
            order=names[shift:]+names[:shift]
            if p%2:order=order[::-1]
            result.append({"pass":p+1,"fixture":i,"candidates":list(order)})
    return result


def engineering_sources():
    # Explicit implementation closure: later report/formal modules do not
    # silently change this already-registered engineering source set.
    names=("experiments/algorithm_latency/controller.py",
        "experiments/algorithm_latency/engineering/__init__.py",
        "experiments/algorithm_latency/engineering/probe.py",
        "experiments/algorithm_latency/engineering/probe_protocol.md",
        "experiments/algorithm_latency/engineering/search_schedule.py",
        "experiments/algorithm_latency/engineering/sqp_backend.py",
        "experiments/algorithm_latency/engineering/nominal_tail.py",
        "experiments/refinement_latency/engineering/native_profile.py",
        "experiments/refinement_latency/engineering/qp_dual_probe.py",
        "experiments/shared_face/engineering/probe.py",
        "experiments/cpu_latency/engineering/report.py")
    return {name:digest(ROOT/name) for name in names}


def fixtures(source):
    samples,provenance=select(source,"paces",CYCLES)
    expected={(s,c,k) for s in provenance["original_starts"] for c in ("nominal","gust") for k in CYCLES}
    identities=[(s["start_id"],s["condition"],s["cycle"]) for s in samples]
    if (len(samples)!=COUNT or len(identities)!=len(set(identities)) or set(identities)!=expected
            or any(s["cohort"]!="development" for s in samples)):
        raise ValueError("Use exactly 8 original development starts × 2 conditions × 6 cycles")
    provenance.update(directory=str(source.resolve()),
        role="preceding confirmation deliberately reused as current development; no retained starts",
        cycles=list(CYCLES),labels=len(samples),
        distinct_complete_inputs=len({s["restored_input_sha256"] for s in samples}))
    return samples,provenance


def write_gzip(path,values):
    with gzip.open(path,"wt",compresslevel=6) as stream:
        for value in values:stream.write(canonical(value)+"\n")


def read_gzip(path):
    with gzip.open(path,"rt") as stream:return [json.loads(line) for line in stream]


class Client:
    def __init__(self,spec,generated,config,mode,preflight=False,baseline_reference=False):
        environment=os.environ.copy()|spec["env"]
        environment["PYTHONPATH"]=str(ROOT)+os.pathsep+environment.get("PYTHONPATH","")
        generated.mkdir(parents=True,exist_ok=True)
        self.log=(generated/"worker.log").open("w")
        self.process=subprocess.Popen([spec["python"],"-u","-m",__package__+".probe","--worker"],
            cwd=ROOT,env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.log,text=True,bufsize=1)
        self.metadata=self.call({"action":"initialize","config":config,"mode":mode,
                                 "preflight":preflight,"baseline_reference":baseline_reference,"generated":str(generated)})

    def call(self,message):
        began=time.perf_counter_ns()
        try:
            self.process.stdin.write(canonical(message)+"\n");self.process.stdin.flush()
            line=self.process.stdout.readline()
            if not line:raise RuntimeError("Engineering worker exited; see "+self.log.name)
            reply=json.loads(line)
        except Exception as exc:
            reply={"ok":False,"error":str(exc),"traceback":traceback.format_exc()}
        return reply|{"roundtrip_ns":time.perf_counter_ns()-began}

    def request(self,source):return self.call({"action":"request","source":source})

    def close(self):
        reply=self.call({"action":"close"}) if self.process.poll() is None else {"ok":False,"error":"worker already exited"}
        try:self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
        self.log.close()
        return reply


def worker():
    output=os.fdopen(os.dup(sys.stdout.fileno()),"w",buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    import numpy as np
    from experiments.algorithm_latency import controller
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot,solver_stats
    from .sqp_backend import costate_stationarity

    class ObservedPool:
        def __init__(self,original):self.original=original;self.rows=[];self.pi={}
        def __getattr__(self,name):return getattr(self.original,name)
        def solve(self,model,N,*args,**kwargs):
            answer=self.original.solve(model,N,*args,**kwargs)
            row={"N":N,"status":answer.get("status"),"error":answer.get("error")}
            try:
                right=costate_stationarity(model,answer)
                wrong=costate_stationarity(model,answer|{"multipliers":-answer["multipliers"]})
                self.pi[N]=np.array(answer["multipliers"],copy=True)
                row.update(right=right,opposite_sign=wrong,pi_sha256=value_hash(safe_json(self.pi[N])),
                           passed=answer.get("status")==0 and "error" not in answer and right["max_abs"]<=1e-6)
            except Exception as exc:row.update(passed=False,diagnostic_error=str(exc))
            self.rows.append(row)
            return answer

    active=None;preflight=False;config=None
    for line in sys.stdin:
        stop=False
        try:
            message=json.loads(line)
            if message["action"]=="initialize":
                if not gc.isenabled():raise ValueError("Normal GC is required")
                verify_runtime("AVX",require_loaded=False)
                config=controller.configuration(message["config"])
                preflight=message["preflight"]
                if message["baseline_reference"]:
                    from experiments.shared_face import controller as historical
                    if message["mode"]!="paces" or config!=catalog()[BASELINE] or preflight:
                        raise ValueError("Only the declared baseline may dispatch the historical controller")
                    active=historical.make_controller("paces",historical.SHARED_FACE_CONFIG,Path(message["generated"]))
                else:
                    active=controller.make_controller(message["mode"],config,Path(message["generated"]))
                if preflight:
                    if message["mode"]!="full" or not config["proposal_costate_seed"]:
                        raise ValueError("Preflight uses Full with costate seeding")
                    active.pool=ObservedPool(active.pool)
                result={"metadata":active.metadata,"options":options_snapshot(active),
                    "runtime":verify_runtime("AVX",require_loaded=True),
                    "config_sha256":value_hash(config),"affinity":sorted(os.sched_getaffinity(0)),
                    "gc_enabled":gc.isenabled(),"gc_threshold":gc.get_threshold(),
                    "threads":{k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")}}
            elif message["action"]=="request":
                source=message["source"];active.reset()
                active.previous=None if source["previous_controls"] is None else np.array(source["previous_controls"],dtype=float)
                if preflight:active.pool.rows=[];active.pool.pi={}
                record=timer.timed_request(active,source["state"],source["elapsed_stages"])
                try:stats=solver_stats(active,record,safe_json)
                except Exception as exc:stats={"complete_inner_work":False,"error":str(exc),"traceback":traceback.format_exc()}
                result={"record":record,"stats":stats}
                if preflight:
                    actual=record.get("initial_refinement_costates")
                    expected=active.pool.pi.get(record.get("T"))
                    identical=actual is not None and expected is not None and np.asarray(actual).tobytes()==expected.tobytes()
                    result["costate_preflight"]={"all_candidates":active.pool.rows,
                        "selected_seed_bitwise":identical,"selected_horizon":record.get("T"),
                        "passed":bool(identical and len(active.pool.rows)==7 and all(r["passed"] for r in active.pool.rows))}
            elif message["action"]=="close":
                result={"runtime":verify_runtime("AVX",require_loaded=True),"options":options_snapshot(active),
                        "gc_enabled":gc.isenabled(),"affinity":sorted(os.sched_getaffinity(0))};stop=True
            else:raise ValueError("Unknown engineering action")
            reply={"ok":True,"result":safe_json(result)}
        except Exception as exc:reply={"ok":False,"error":str(exc),"traceback":traceback.format_exc()}
        output.write(canonical(reply)+"\n")
        if stop:break


def runtime_identity(value):
    return {k:value[k] for k in ("target","manifest_sha256","library_hashes")}


def metadata_checks(metadata,closed,configs):
    checks={};reference=None;options=None;affinity=None;threshold=None
    for name,reply in metadata.items():
        end=closed.get(name,{"ok":False})
        valid=reply.get("ok") is True and end.get("ok") is True
        if valid:
            a,b=reply["result"],end["result"]
            runtime=runtime_identity(a["runtime"])
            if reference is None:
                reference=runtime;options=a["options"];affinity=a["affinity"];threshold=a["gc_threshold"]
            valid=(runtime==reference==runtime_identity(b["runtime"]) and runtime["target"]=="AVX"
                and a["options"]==options==b["options"] and a["config_sha256"]==value_hash(configs[name])
                and a["affinity"]==b["affinity"]==affinity and len(a["affinity"])==1
                and a["gc_enabled"] is True and b["gc_enabled"] is True
                and a["gc_threshold"]==threshold
                and all(v=="1" for v in a["threads"].values()))
        checks[name]=bool(valid)
    return checks


def groups_for(rows):
    from experiments.cpu_latency.engineering.report import stats
    groups=[]
    for p in range(1,PASSES+1):
        part=[r for r in rows if r["pass"]==p]
        initial=[r for r in part if r["cycle"]==0]
        groups.append({"pass":p,"requests":len(part),"first_requests":len(initial),
            "wall_ms":stats(r["wall_ms"] for r in part),"first_wall_ms":stats(r["wall_ms"] for r in initial),
            "first_above_5_ms":sum(r["wall_ms"] is not None and r["wall_ms"]>5 for r in initial),
            "timing_complete":len(part)==COUNT and len(initial)==16 and all(r["timing_valid"] for r in part)})
    return groups


def latency_checks(groups,baseline):
    result={}
    for new,old in zip(groups,baseline,strict=True):
        p=new["pass"]
        complete=new["timing_complete"] and old["timing_complete"]
        for key in ("wall_ms","first_wall_ms"):
            a,b=new[key]["p95"],old[key]["p95"]
            result[f"pass_{p}_{key}_p95_nonincreasing"]=bool(complete and a is not None and b is not None and a<=b)
        result[f"pass_{p}_first_above_5_nonincreasing"]=bool(complete and new["first_above_5_ms"]<=old["first_above_5_ms"])
    return result


def shortlist(candidates):
    eligible=[name for name,row in candidates.items() if name!=BASELINE and row["latency_admitted"]]
    return sorted(eligible,key=lambda name:(candidates[name]["worst_pass_p95_ms"],name))


def summarize(out):
    from experiments.execution_tail import audit
    from experiments.dispatch_latency.audit_policy import acceptance,verify_nonlinear_queue
    from experiments.first_tick.run import timing_valid
    from experiments.shared_face.engineering.probe import bound_work
    registration,completion=read(out/"registration.json"),read(out/"completion.json")
    for name,expected in completion["files"].items():
        if digest(out/name)!=expected:raise ValueError("Engineering evidence changed: "+name)
    if digest(out/"registration.json")!=completion["registration_sha256"]:raise ValueError("Registration changed")
    configs=registration["candidates"];samples=read_gzip(out/"fixtures.jsonl.gz")
    if len(samples)!=COUNT:raise ValueError("Complete registered fixtures required")
    for i,sample in enumerate(samples):
        if value_hash(sample)!=registration["fixtures"][i]["complete_sample_sha256"]:raise ValueError("Fixture changed")
        if value_hash({k:sample["source_plan"][k] for k in ("state","previous_controls","elapsed_stages")})!=sample["restored_input_sha256"]:
            raise ValueError("Restored complete numerical input changed")
    full={};preflight=read_gzip(out/"preflight.jsonl.gz")
    for row in read_gzip(out/"full_audit.jsonl.gz"):
        key=(row["family"],row["fixture"])
        if key in full:raise ValueError("Duplicate Full observation")
        if row["input_sha256"]!=samples[row["fixture"]]["restored_input_sha256"]:raise ValueError("Full input differs")
        full[key]=row["output"]
    all_rows=read_gzip(out/"observations.jsonl.gz");seen=set();observed=[]
    records=defaultdict(list);details=defaultdict(list);hashes=defaultdict(dict)
    for row in all_rows:
        identity=(row["pass"],row["fixture"])
        if identity in seen or set(row["outputs"])!=set(configs):raise ValueError("Duplicate or wrong candidate census")
        seen.add(identity);observed.append({k:row[k] for k in ("pass","fixture","candidates")})
        sample=samples[row["fixture"]];source=sample["source_plan"]
        if row["input_sha256"]!=sample["restored_input_sha256"]:raise ValueError("Timed input differs")
        old=row["outputs"][BASELINE]
        old_record=old.get("result",{}).get("record",{"error":old.get("error","missing baseline")})
        old_quality=acceptance(old_record)
        for name,reply in row["outputs"].items():
            record=reply.get("result",{}).get("record",{"error":reply.get("error","missing result")})
            quality=acceptance(record);replayed=True;replay_error=None
            try:verify_nonlinear_queue(source["state"],record)
            except Exception as exc:replayed=False;replay_error=str(exc)
            full_reply=full.get((family(configs[name]),row["fixture"]),{})
            full_record=full_reply.get("result",{}).get("record",{"error":"missing Full result"})
            comparison=audit.compare(full_record,record,full_reference=True)
            residual=audit.numeric_difference(full_record.get("residuals"),record.get("residuals"))
            costates=(audit.numeric_difference(full_record.get("initial_refinement_costates"),record.get("initial_refinement_costates"))
                       if configs[name]["proposal_costate_seed"] else {"bitwise":True})
            source_replay=audit.compare(source,record) if name==BASELINE else None
            hashes[(name,row["fixture"])][row["pass"]]=audit.output_hash(record)
            wall=record.get("wall_ns")
            complete=timing_valid(record) and isinstance(wall,(int,float)) and wall>=0
            item={"pass":row["pass"],"fixture":row["fixture"],"cycle":sample["cycle"],
                "case_id":sample["case_id"],"input_sha256":sample["restored_input_sha256"],
                "wall_ms":wall*1e-6 if complete else None,"timing_valid":bool(complete),
                "quality":quality,"independent_queue_replay":replayed,"queue_replay_error":replay_error,
                "new_invalid":old_quality["contract_passed"] and not quality["contract_passed"],
                "lost_kkt_convergence":old_quality["native_kkt_converged"] and not quality["native_kkt_converged"],
                "full_bitwise":bool(comparison.get("bitwise") and residual.get("bitwise") and costates.get("bitwise")),
                "exclusions_complete":bool(comparison.get("conclusive") and comparison.get("exclusion_audit",{}).get("failed")==0),
                "source_replay_bitwise":None if source_replay is None else source_replay.get("bitwise",False),
                "bound_work":bound_work(record),"solver_stats":reply.get("result",{}).get("stats"),
                "rpc_roundtrip_ns":reply.get("roundtrip_ns"),"error":record.get("error")}
            records[name].append(item)
            details[name].append({"pass":row["pass"],"fixture":row["fixture"],"full":comparison,
                "fresh_residuals":residual,"initial_costates":costates,"source_replay":source_replay,
                "old_new":audit.compare(old_record,record),
                "old_new_residuals":audit.numeric_difference(old_record.get("residuals"),record.get("residuals"))})
    preflight_keys={(r["tail"],r["fixture"]) for r in preflight}
    if any(r["input_sha256"]!=samples[r["fixture"]]["restored_input_sha256"] for r in preflight):
        raise ValueError("Costate preflight input differs from complete registered fixture")
    full_expected={(family(config),i) for config in configs.values() for i in range(COUNT)}
    metadata=read(out/"metadata.json")
    worker_checks=metadata_checks(metadata,completion["worker_closes"],registration["worker_configs"])
    common={"registered_catalog":configs==catalog() and len(registration["sources"])==160,
        "complete_timed_census":seen=={(p,i) for p in range(1,7) for i in range(COUNT)},
        "exact_balanced_schedule":observed==registration["schedule"]==schedule(COUNT,tuple(configs)),
        "complete_full_census":set(full)==full_expected and len(full)==384,
        "costate_preflight":len(preflight)==192 and preflight_keys=={(t,i) for t in ("zero","feedback") for i in range(COUNT)}
            and all(r["output"].get("ok") and r["output"]["result"].get("costate_preflight",{}).get("passed") for r in preflight),
        "sources_unchanged":completion["sources_unchanged"] and all(digest(ROOT/n)==h for n,h in registration["sources"].items())
            and engineering_sources()==registration["engineering_sources"],
        "runtime_inputs_unchanged":completion["runtime_inputs_unchanged"],
        "registered_cpu":all(r.get("ok") and r["result"].get("affinity")==registration.get("affinity") for r in metadata.values()),
        "workers_completed":len(metadata)==18 and set(metadata)==set(registration["worker_configs"])
            and all(worker_checks.values()),"run_completed":completion["run_completed"]}
    grouped={name:groups_for(records[name]) for name in configs}
    candidates={}
    for name,config in configs.items():
        rows=records[name]
        repeats=[{"fixture":i,"hashes":hashes[(name,i)],"matched":set(hashes[(name,i)])==set(range(1,7)) and len(set(hashes[(name,i)].values()))==1}
                 for i in range(COUNT)]
        checks=common|{"all_original_contracts":len(rows)==576 and all(r["quality"]["contract_passed"] for r in rows),
            "fresh_quality_not_regressed":all(not r["new_invalid"] and not r["lost_kkt_convergence"] for r in rows),
            "independent_nonlinear_queue_replay":all(r["independent_queue_replay"] for r in rows),
            "full_paces_complete_bitwise":all(r["full_bitwise"] for r in rows),
            "all_exclusions_checked":all(r["exclusions_complete"] for r in rows),
            "all_repeats_identical":all(r["matched"] for r in repeats),
            "baseline_source_replay":all(r["source_replay_bitwise"] for r in records[BASELINE])}
        gates=latency_checks(grouped[name],grouped[BASELINE])
        worst=max((r["wall_ms"]["p95"] for r in grouped[name] if r["wall_ms"]["p95"] is not None),default=None)
        candidates[name]={"config":config,"config_sha256":value_hash(config),"quality_gates":checks,
            "quality_admitted":all(checks.values()),"latency_gates":gates,"latency_admitted":all(checks.values()) and all(gates.values()),
            "per_pass":grouped[name],"worst_pass_p95_ms":worst,"repeat_identity":repeats,
            "requests":rows,"full_and_old_new_audits":details[name]}
    result={"schema":1,"role":"engineering_admission_shortlist","selection_pending":"closed_loop_development_cost",
        "selected_candidate_id":None,"selected_config":None,"baseline_candidate_id":BASELINE,
        "registration_sha256":digest(out/"registration.json"),"criteria_sha256":digest(HERE/"probe_protocol.md"),
        "summary_source_sha256":digest(__file__),"numerical_sources":registration["sources"],
        "raw_sha256":completion["files"].get("observations.jsonl.gz"),"full_raw_sha256":completion["files"].get("full_audit.jsonl.gz"),
        "preflight_sha256":completion["files"].get("preflight.jsonl.gz"),"fixture_sha256":completion["files"].get("fixtures.jsonl.gz"),
        "input_counts":registration["input_counts"],"common_gates":common,"worker_checks":worker_checks,
        "candidates":candidates,"admission_candidates":shortlist(candidates)}
    from experiments.cpu_latency.engineering.report import write_compressed
    complete={name:{key:row.pop(key) for key in ("requests","full_and_old_new_audits","repeat_identity")}
              for name,row in candidates.items()}
    result["complete_diagnostics"]=write_compressed(out/"diagnostics.json.gz",complete)
    write(out/"summary.json",result)
    return result


def run(args):
    if args.out.exists() or args.generated.exists():raise FileExistsError("Use fresh output and generated directories")
    if platform.system()!="Linux" or len(os.sched_getaffinity(0))!=1:
        raise ValueError("Engineering execution requires one pinned Linux CPU")
    samples,source=fixtures(args.source)
    numeric=snapshot_sources(args.registration)
    if len(numeric)!=160:raise ValueError("Expected the existing 160-source numerical freeze")
    configs=catalog();extra=engineering_sources()
    spec=read(args.runtimes)["current"]
    runtime_paths={"runtime_specification":args.runtimes,
        "runtime_manifest":Path(spec["env"]["DISPATCH_RUNTIME_MANIFEST"]),
        "dependency_manifest":Path(spec["dependency_manifest"])}
    runtime_hashes={key:{"path":str(path.resolve()),"sha256":digest(path)} for key,path in runtime_paths.items()}
    full_configs={family(value):value for name,value in configs.items() if name.startswith("free3_face3_")}
    preflight_configs={tail:full_configs["pi1_"+tail] for tail in ("zero","feedback")}
    worker_configs={"preflight/"+name:cfg for name,cfg in preflight_configs.items()}
    worker_configs.update({"timed/"+name:cfg for name,cfg in configs.items()})
    worker_configs.update({"full/"+name:cfg for name,cfg in full_configs.items()})
    args.out.mkdir(parents=True);args.generated.mkdir(parents=True)
    for key,value in runtime_hashes.items():
        value["archived_file"]=key+".json"
        (args.out/value["archived_file"]).write_bytes(Path(value["path"]).read_bytes())
    (args.out/"source_registration.json").write_bytes(args.registration.read_bytes())
    (args.out/"source_manifest.json").write_bytes((args.source/"manifest.json").read_bytes())
    write_gzip(args.out/"fixtures.jsonl.gz",samples)
    registration={"schema":1,"role":"algorithm_development_probe","source":source,
        "source_registration_path":str(args.registration.resolve()),"source_registration_sha256":digest(args.registration),
        "sources":numeric,"engineering_sources":extra,"candidates":configs,
        "baseline_candidate_id":BASELINE,"baseline_factory":"experiments.shared_face.controller:make_controller",
        "worker_configs":worker_configs,"current_runtime":spec,"runtime_inputs":runtime_hashes,
        "fixtures":[{"fixture":i,"complete_sample_sha256":value_hash(s),"input_sha256":s["restored_input_sha256"],
                     **{k:s[k] for k in ("case_id","start_id","condition","cycle")}} for i,s in enumerate(samples)],
        "input_counts":{"labels":COUNT,"distinct_complete_inputs":len({s["restored_input_sha256"] for s in samples}),
                        "starts":8,"conditions":2,"cycles":list(CYCLES),"timed_requests":6912,"full_audits":384,"preflight_requests":192},
        "schedule":schedule(COUNT,tuple(configs)),"criteria_sha256":digest(HERE/"probe_protocol.md"),
        "host":platform.node(),"platform":platform.platform(),"affinity":sorted(os.sched_getaffinity(0)),
        "normal_gc":gc.isenabled(),"created_unix_ns":time.time_ns(),"physical_episodes":0,
        "selection_pending":"closed_loop_development_cost"}
    write(args.out/"registration.json",registration)
    active={};closed={};metadata={};error=None;completed=False
    for name in ("preflight.jsonl.gz","observations.jsonl.gz","full_audit.jsonl.gz"):
        write_gzip(args.out/name,[])
    def open_worker(label,config,mode,preflight=False,baseline_reference=False):
        client=Client(spec,args.generated/label,config,mode,preflight,baseline_reference)
        active[label]=client;metadata[label]=client.metadata
        write(args.out/"metadata.json",metadata)
        if not client.metadata.get("ok"):raise RuntimeError("Worker initialization failed: "+label)
        return client
    def close_worker(label):
        closed[label]=active[label].close();del active[label]
    try:
        # No timed worker exists while these observer-wrapped requests run.
        with gzip.open(args.out/"preflight.jsonl.gz","wt",compresslevel=6) as stream:
            passed=True
            for tail,config in preflight_configs.items():
                label="preflight/"+tail;client=open_worker(label,config,"full",preflight=True)
                for i,sample in enumerate(samples):
                    output=client.request(sample["source_plan"])
                    row={"tail":tail,"fixture":i,"input_sha256":sample["restored_input_sha256"],"output":output}
                    stream.write(canonical(row)+"\n");stream.flush()
                    passed=bool(passed and output.get("ok") and output["result"].get("costate_preflight",{}).get("passed"))
                close_worker(label)
            if not passed:raise RuntimeError("Costate preflight failed; retain evidence and do not time candidates")
        for name,config in configs.items():open_worker("timed/"+name,config,"paces",baseline_reference=name==BASELINE)
        with gzip.open(args.out/"observations.jsonl.gz","wt",compresslevel=6) as stream:
            for index,task in enumerate(registration["schedule"]):
                sample=samples[task["fixture"]]
                outputs={name:active["timed/"+name].request(sample["source_plan"]) for name in task["candidates"]}
                stream.write(canonical(task|{"input_sha256":sample["restored_input_sha256"],"outputs":outputs})+"\n");stream.flush()
                if (index+1)%COUNT==0:print(f"algorithm development: {index+1}/576 fixture rows, {(index+1)*12}/6912 timed requests",flush=True)
        for name in configs:close_worker("timed/"+name)
        with gzip.open(args.out/"full_audit.jsonl.gz","wt",compresslevel=6) as stream:
            for name,config in full_configs.items():
                label="full/"+name;client=open_worker(label,config,"full")
                for i,sample in enumerate(samples):
                    stream.write(canonical({"family":name,"fixture":i,"input_sha256":sample["restored_input_sha256"],
                        "output":client.request(sample["source_plan"])})+"\n");stream.flush()
                close_worker(label)
        completed=True
    except Exception as exc:
        error={"error":str(exc),"traceback":traceback.format_exc()}
        write(args.out/"execution_failure.json",error)
    finally:
        for label,client in list(active.items()):
            try:closed[label]=client.close()
            except Exception as exc:closed[label]={"ok":False,"error":str(exc),"traceback":traceback.format_exc()}
        write(args.out/"metadata.json",metadata)
        sources_same=all(digest(ROOT/n)==h for n,h in (numeric|extra).items())
        source_same=(digest(args.source/"manifest.json")==source["manifest_sha256"]
                     and all(digest(args.source/n)==h for n,h in source["shards"].items()))
        runtime_same=all(digest(value["path"])==value["sha256"] for value in runtime_hashes.values())
        archive_names=("fixtures.jsonl.gz","preflight.jsonl.gz","observations.jsonl.gz","full_audit.jsonl.gz","metadata.json",
                       "source_registration.json","source_manifest.json",*(v["archived_file"] for v in runtime_hashes.values()))
        files={name:digest(args.out/name) for name in archive_names}
        write(args.out/"completion.json",{"run_completed":completed,"error":error,
            "sources_unchanged":sources_same,"runtime_inputs_unchanged":runtime_same and source_same,
            "registration_sha256":digest(args.out/"registration.json"),"files":files,"worker_closes":closed})
    result=summarize(args.out)
    print(json.dumps({"common_gates":result["common_gates"],"admission_candidates":result["admission_candidates"],
                      "selection_pending":result["selection_pending"]},indent=2))
    if not completed:raise SystemExit(2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",action="store_true");p.add_argument("--summarize",type=Path)
    p.add_argument("--source",type=Path,default=ROOT/"experiments/cpu_latency/data/confirmation")
    for name in ("registration","runtimes","generated","out"):p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.worker:worker()
    elif args.summarize:
        result=summarize(args.summarize)
        print(json.dumps({"admission_candidates":result["admission_candidates"],"selection_pending":result["selection_pending"]},indent=2))
    else:
        if any(getattr(args,k) is None for k in ("registration","runtimes","generated","out")):
            p.error("Supply --registration, --runtimes, --generated and --out")
        run(args)


if __name__=="__main__":main()

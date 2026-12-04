"""Complete-population strict-certificate closed-loop reporting.

The four retained arms use the unchanged first_tick statistical estimators:
1,000 paired start-cluster draws stratified by cohort and quadrant. Failed,
late, busy, unconverged and early-exit observations remain explicit. Full
execution cost is never replaced by the shorter cost of an early termination.
This module does not modify numerical sources or the measured archive.
"""
import argparse
import csv
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.first_tick import report as statistics

ROOT=Path(__file__).resolve().parents[2]
MODES=("full","previous_paces","paces","fixed_refined")
KINDS=("immediate","measured")
COUNTS={"immediate":192,"measured":768}
GROUPS=(("primary",50),("primary",100),("reverse",50),("reverse",100))
COUNT=1000
RELEASES=20
LABELS={"full":"Strict full scan","previous_paces":"Prior strict PACES",
        "paces":"Budgeted strict PACES","fixed_refined":"Fixed SQP"}
COLORS={"full":"#A5BCC8","previous_paces":"#7F8CA2",
        "paces":"#303457","fixed_refined":"#687F7C"}
# Preserve functions and their deterministic seeds, pairing and estimators.
compact=statistics.compact
grouped=statistics.grouped
paired=statistics.paired
cost_contrasts=statistics.cost_contrasts


def read(path): return json.loads(Path(path).read_text())
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    from experiments.fixed_nmpc.run import safe_json
    Path(path).write_text(json.dumps(safe_json(value),indent=2,allow_nan=False)+"\n")


def child(root,name):
    root=Path(root).resolve();path=(root/name).resolve()
    if path==root or not path.is_relative_to(root):
        raise ValueError("Archive path leaves its evidence directory")
    return path


def episode_key(episode):
    return (episode["phase"],episode["budget_ms"],episode["case_id"],episode["mode"])


def check_releases(episode):
    """Validate observed releases without deleting lawful early exits."""
    plans=episode["plans"]
    if not isinstance(plans,list) or not 0<len(plans)<=RELEASES:
        raise ValueError("Invalid observed release census")
    if [p.get("cycle") for p in plans]!=list(range(len(plans))):
        raise ValueError("Observed cycles are missing or duplicated")
    if len(plans)<RELEASES and (episode.get("completed") or episode.get("exit") is None):
        raise ValueError("Missing releases without a recorded physical exit")
    for p in plans:
        status=p.get("delivery_status")
        if status not in ("on_time","late","busy","error"):
            raise ValueError("Unrecognized delivery outcome")
        if status!="busy":
            wall=p.get("wall_ns")
            if not isinstance(wall,(int,float)) or not np.isfinite(wall) or wall<0:
                raise ValueError("Every attempted request, including errors, needs latency")
        if status=="on_time" and ("error" in p or "queue" not in p):
            raise ValueError("Invalid queue cannot count as effective delivery")
    return {"scheduled":RELEASES,"observed":len(plans),
            "unobserved_after_exit":RELEASES-len(plans)}


def status_diagnostics(episode):
    counts={};usable=0
    for plan in episode["plans"]:
        if plan["delivery_status"]=="busy":continue
        status=plan.get("status")
        key=str(int(status)) if isinstance(status,(int,np.integer)) and not isinstance(status,bool) else "unknown"
        counts[key]=counts.get(key,0)+1
        usable+=status==2 and "error" not in plan
    return {"solver_status_counts":counts,"status2_usable_requests":usable}


def enrich_groups(groups,rows):
    for group in groups:
        selected=[r for r in rows if r["mode"]==group["mode"] and r["budget_ms"]==group["budget_ms"]
            and r["cohort"]==group["cohort"] and r["horizon"]==group["horizon"]
            and (group["phase"]=="pooled" or r["phase"]==group["phase"])
            and (group["condition"]=="all" or r["condition"]==group["condition"])]
        counts={}
        for row in selected:
            for key,value in row.get("solver_status_counts",{"unknown":row["submitted"]}).items():
                counts[key]=counts.get(key,0)+value
        group["solver_status_counts"]=counts
        group["status2_usable_requests"]=sum(r.get("status2_usable_requests",0) for r in selected)
    return groups


def archive_rows(directory):
    """Hash and count each raw shard before yielding unfiltered episodes."""
    directory=Path(directory);manifest=read(directory/"manifest.json")
    archives=manifest.get("archives",[])
    names=[a["file"] for a in archives]
    if not archives or len(names)!=len(set(names)):
        raise ValueError("Missing or duplicate raw archives")
    total=0
    for record in archives:
        path=child(directory,record["file"])
        if digest(path)!=record["sha256"]:
            raise ValueError("Raw episode archive hash changed: "+record["file"])
        count=0
        with gzip.open(path,"rt") as stream:
            for line in stream:
                count+=1;total+=1
                yield json.loads(line)
        if record.get("episodes")!=count:
            raise ValueError("Raw shard episode count differs")
    if total!=manifest.get("episodes") or total!=manifest.get("expected_episodes"):
        raise ValueError("Raw archive does not cover the declared population")


def one(rows,**match):
    found=[r for r in rows if all(r.get(k)==v for k,v in match.items())]
    if len(found)!=1: raise ValueError("Missing or duplicate reporting group: "+str(match))
    return found[0]


def strict_groups(all_conditions,kind):
    result=[]
    for row in all_conditions:
        distribution=row["first_install_delay_ticks"]
        # Immediate zero-delay installation is its own control, not evidence
        # that a real measured planning request reached the first 5-ms tick.
        first_tick=(distribution.get("0",0) if kind=="immediate" else
                    sum(value for tick,value in distribution.items() if 0<=int(tick)<=1))
        result.append({k:row[k] for k in ("phase","budget_ms","mode","episodes","scheduled","submitted")}|{
            "requests":row["submitted"],"successes":row["success"],
            "completed":row["completed"],"incomplete_episodes":row["episodes"]-row["completed"],
            "valid":row["valid"],"invalid":row["invalid"],"on_time":row["on_time"],
            "late":row["late"],"busy":row["busy"],
            "unobserved_after_exit":row["unobserved_after_exit_releases"],
            "effective_delivery_percent":row["effective_delivery_percent"],
            "p95_ms":row["requests_p95_ms"],"first_p95_ms":row["first_request_p95_ms"],
            "first_tick":first_tick,"first_tick_scope":"immediate zero-delay control" if kind=="immediate" else "actual installation by 5 ms",
            "first_install_ticks":deepcopy(distribution),
            "first_missing_installations":row["episodes"]-row["first_installed_requests"],
            "native_converged":row["native_kkt_converged_requests"],
            "convergence_known_requests":row["refinement_convergence_known_requests"],
            "iteration_limit_requests":row["iteration_limit_requests"],
            "solver_status_counts":row.get("solver_status_counts",{}),
            "status2_usable_requests":row.get("status2_usable_requests",0),
            "raw_violations":row["raw_samples"] if row["raw_counts_complete"] else None,
            "known_raw_violations":row["raw_samples"],
            "material_raw_violations":row["material_raw_samples"] if row["raw_counts_complete"] else None,
            "raw_unknown_requests":row["raw_sample_count_unknown_requests"],
            "failed_attempt_raw_violations":row["failed_refinement_raw_violating_samples"],
            "failed_attempt_raw_unknown":row["failed_refinement_raw_unknown_attempts"],
            "applied_violations":row["applied_samples"],"ground_contacts":row["ground"],"exits":row["exit"],
            "full_duration_cost_sum":row["selection_total_cost"],
            "available_complete_cost_sum":row["full_duration_cost_sum"],
            "full_duration_cost_cases":row["full_duration_cost_cases"],
            "cost_scope":"full population only if every episode completed; complete-case sum otherwise separately labeled"})
    return result


def cohort_report(rows,kind):
    """Pure statistics, with caller-validated complete physical populations."""
    rows=list(rows)
    if kind not in KINDS: raise ValueError(kind)
    separate=enrich_groups(grouped(rows),rows)
    all_conditions=enrich_groups(grouped(rows,all_conditions=True),rows)
    return {"kind":kind,"episodes":len(rows),"unique_starts":len({r["start_id"] for r in rows}),
        "scheduled_releases":sum(r["scheduled"] for r in rows),
        "grouped":separate,"all_conditions":all_conditions,"pooled":enrich_groups(grouped(rows,pooled=True),rows),
        "strict_groups":strict_groups(all_conditions,kind),
        "paired":paired(rows,count=COUNT),"relative_cost":cost_contrasts(rows,count=COUNT),
        "bootstrap_draws":COUNT,"cohort_scope":"24 previously observed retained starts; no holdout or tuning claim"}


def load_cohort(data,kind,registration):
    from . import run
    data=Path(data);directory=data/kind
    tasks=run.tasks_for(registration["inputs"],kind)
    expected={episode_key(task):task for task in tasks}
    if len(expected)!=COUNTS[kind] or len(expected)!=len(tasks):
        raise ValueError("Unexpected formal task census")
    seen=set();rows=[]
    for episode in archive_rows(directory):
        key=episode_key(episode)
        if key not in expected or key in seen:
            raise ValueError("Unregistered or repeated episode")
        task=expected[key]
        for field in ("cohort","condition","start_id","horizon","x0"):
            if episode.get(field)!=task.get(field):
                raise ValueError("Frozen physical input differs: "+field)
        check_releases(episode)
        row=compact(episode)|status_diagnostics(episode)
        if row["scheduled"]!=RELEASES: raise ValueError("Changed scheduled release denominator")
        rows.append(row);seen.add(key)
    if seen!=set(expected): raise ValueError("Missing formal episodes")
    return rows


def validate_physical(data,hop=None):
    from . import run
    data=Path(data);registration=run.check_registration(data)
    validation=read(data/"validation.json");completion=read(data/"completion.json")
    if validation.get("verified") is not True or validation.get("complete_physical_validation") is not True:
        raise ValueError("Complete independent physical replay is required")
    if (not completion.get("run_completed") or not completion.get("sources_unchanged")
            or not completion.get("runtime_unchanged") or completion.get("error") is not None):
        raise ValueError("Formal execution/source/runtime integrity is unresolved")
    if completion.get("registration_sha256")!=digest(data/"registration.json"):
        raise ValueError("Completion registration binding differs")
    for name,expected in completion.get("files",{}).items():
        if digest(child(data,name))!=expected: raise ValueError("Completed artifact changed: "+name)
    for kind in KINDS:
        manifest=read(data/kind/"manifest.json");proof=read(data/kind/"verification.json")
        if (not manifest.get("run_completed") or manifest.get("error") is not None
                or manifest.get("close_errors")):
            raise ValueError("Incomplete cohort execution: "+kind)
        if (proof.get("verified") is not True or proof.get("complete") is not True
                or proof.get("episodes")!=COUNTS[kind]
                or proof.get("manifest_sha256")!=digest(data/kind/"manifest.json")):
            raise ValueError("Physical replay census/binding differs: "+kind)
        if hop is not None:
            rebuilt=run.verify_cohort(Path(hop),data/kind,registration,save=False)
            if rebuilt!=validation["cohorts"][kind] or not rebuilt.get("verified"):
                raise ValueError("Independent physical reconstruction differs: "+kind)
    return registration,validation,completion


def audited_identity(data,audit_path,hop):
    if audit_path is None: return None
    if hop is None: raise ValueError("--hop is required to independently reconstruct the same-input audit")
    from . import audit
    audit_path=Path(audit_path)
    rebuilt=audit.report(Path(data)/"immediate",audit_path,Path(hop),save=False)
    saved=read(audit_path/"summary.json")
    if rebuilt!=saved: raise ValueError("Same-input audit reconstruction differs")
    return {"summary":rebuilt,"audit_sha256":digest(audit_path/"summary.json"),
            "independently_reconstructed":True}


def identity_ready(identity):
    if not identity or not identity.get("independently_reconstructed"): return False
    summary=identity.get("summary",{})
    return bool(summary.get("verified") is True and summary.get("protocol_complete") is True
        and summary.get("observations")==144 and summary.get("comparison_groups")==864
        and summary.get("returns")==2592)


def plot_data(cohorts,identity=None):
    measured=cohorts["measured"];result=[]
    for phase,budget in GROUPS:
        methods={mode:{"label":LABELS[mode],
            "statistics":deepcopy(one(measured["all_conditions"],phase=phase,budget_ms=budget,mode=mode)),
            "physical_checks":deepcopy(one(measured["strict_groups"],phase=phase,budget_ms=budget,mode=mode)),
            "cost_vs_fixed":deepcopy(one(measured["relative_cost"],phase=phase,condition="all",budget_ms=budget,mode=mode,comparator="fixed_refined"))}
            for mode in MODES}
        result.append({"phase":phase,"budget_ms":budget,"methods":methods,
            "current_minus_comparator":{mode:deepcopy(one(measured["paired"],phase=phase,
                condition="all",budget_ms=budget,comparator=mode))
                for mode in ("full","previous_paces","fixed_refined")}})
    return {"schema":1,"measured_groups":result,"same_input":identity,
        "layout_contract":"All four measured order/budget groups and all four arms; failures, missing cost and regressions stay visible",
        "cost_scope":"Paired full-duration sums conditional on both episodes completing; incomplete pair counts remain explicit",
        "confidence_interval_scope":"1000 paired start-cluster draws within cohort/quadrant, retaining disturbances/orders; not a bound on hardware scheduling"}


def csv_file(path,rows):
    rows=list(rows);keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True,separators=(",",":")) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def tables(cohort,out):
    def number(value,digits=3): return "--" if value is None else f"{value:.{digits}f}"
    latency=[r"\begin{tabular}{@{}llrrrrrr@{}}",r"\toprule",
        r"Order/budget & Method & P95 & First P95 & First tick & Delivery & Success & Full cost \\",r"\midrule"]
    quality=[r"\begin{tabular}{@{}llrrrrrr@{}}",r"\toprule",
        r"Order/budget & Method & Native KKT & Valid & Raw & Applied & Ground & Complete \\",r"\midrule"]
    for phase,budget in ((("primary",0),) if cohort["kind"]=="immediate" else GROUPS):
        for mode in MODES:
            row=one(cohort["strict_groups"],phase=phase,budget_ms=budget,mode=mode)
            label=("P" if phase=="primary" else "R")+"/"+str(budget)
            latency.append(" & ".join((label,LABELS[mode],number(row["p95_ms"]),number(row["first_p95_ms"]),
                f"{row['first_tick']}/{row['episodes']}",number(row["effective_delivery_percent"],1),
                f"{row['successes']}/{row['episodes']}",number(row["full_duration_cost_sum"])))+r" \\")
            quality.append(" & ".join((label,LABELS[mode],f"{row['native_converged']}/{row['requests']}",
                f"{row['valid']}/{row['requests']}","--" if row["raw_violations"] is None else str(row["raw_violations"]),
                str(row["applied_violations"]),str(row["ground_contacts"]),f"{row['completed']}/{row['episodes']}"))+r" \\")
    for name,lines in (("latency_cost_table.tex",latency),("quality_table.tex",quality)):
        lines.extend([r"\bottomrule",r"\end{tabular}",
            "% Every scheduled release remains in delivery denominators. Full cost is -- after any early exit.",
            "% First tick: zero-delay control for immediate; actual first queue installed by 5 ms for measured."])
        (Path(out)/name).write_text("\n".join(lines)+"\n")


def build(data,out,identity_audit=None,hop=None):
    data,out=Path(data),Path(out)
    if out.exists(): raise FileExistsError("Use a fresh report output directory")
    registration,validation,completion=validate_physical(data,hop)
    cohorts={};episode_rows={}
    for kind in KINDS:
        rows=load_cohort(data,kind,registration)
        cohorts[kind]=cohort_report(rows,kind);episode_rows[kind]=rows
    identity=audited_identity(data,identity_audit,hop)
    result={"schema":1,"role":"strict_certificate_delayed_closed_loop_report",
        "episodes":sum(c["episodes"] for c in cohorts.values()),
        "scheduled_releases":sum(c["scheduled_releases"] for c in cohorts.values()),
        "registration_sha256":digest(data/"registration.json"),"completion_sha256":digest(data/"completion.json"),
        "physical_validation_sha256":digest(data/"validation.json"),
        "source_hashes":{str(Path(p).resolve().relative_to(ROOT)):digest(p)
            for p in (__file__,statistics.__file__,statistics.common.__file__)},
        "cohorts":cohorts,"same_input":identity,"publication_ready":identity_ready(identity),
        "statistics":{"bootstrap_draws":COUNT,"estimators":"unchanged first_tick.report compact/grouped/paired/cost_contrasts",
            "bootstrap_unit":"start within cohort/quadrant; repeated conditions/orders stay together",
            "cost_estimator":"100*(paired complete cost sums ratio - 1); incomplete cases explicitly counted",
            "latency_population":"all submitted requests including errors; busy/unobserved releases remain in delivery denominators",
            "first_tick":"actual installation events; distinct from request latency and 50/100 ms deadlines",
            "scope":"Delayed inputs and trajectories may differ; strict same-input equivalence is checked separately"}}
    if result["episodes"]!=960 or result["scheduled_releases"]!=19200:
        raise ValueError("Formal reporting population changed")
    out.mkdir(parents=True)
    for kind,cohort in cohorts.items():
        target=out/kind;target.mkdir()
        for name in ("grouped","all_conditions","pooled","strict_groups","paired","relative_cost"):
            csv_file(target/(name+".csv"),cohort[name])
        csv_file(target/"episodes.csv",episode_rows[kind]);tables(cohort,target);write(target/"all.json",cohort)
    write(out/"all.json",result);write(out/"plot_data.json",plot_data(cohorts,identity))
    files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(out/"publication.json",{"schema":1,"ready":result["publication_ready"],"files":files,
        "report_sources":result["source_hashes"],"data_registration_sha256":result["registration_sha256"],
        "scope":"Integrity gate only; no performance threshold filters outcomes"})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--identity-audit",type=Path);parser.add_argument("--hop",type=Path)
    args=parser.parse_args();result=build(args.data,args.out,args.identity_audit,args.hop)
    print(json.dumps({"episodes":result["episodes"],"publication_ready":result["publication_ready"]}))


if __name__=="__main__": main()

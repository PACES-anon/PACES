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
# The additive interface was enabled after independent review, fault tests and
# the complete 960-episode supplemental replay. Every report still rebuilds
# every check; this switch is not a tolerance or a substitute for evidence.
SUPPLEMENTAL_PUBLICATION_ENABLED=True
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


def legacy_evidence(data,validation):
    """Preserve the original failed verdict, including absent legacy proofs."""
    data=Path(data);proofs={}
    for kind in KINDS:
        path=data/kind/"verification.json"
        proofs[kind]={"present":path.is_file()}
        if path.is_file():
            proofs[kind].update(sha256=digest(path),summary=read(path))
    return {"validation_sha256":digest(data/"validation.json"),
        "verified":validation.get("verified") is True,
        "complete_physical_validation":validation.get("complete_physical_validation") is True,
        "summary":deepcopy(validation),"proofs":proofs}


def supplemental_evidence(data,path,hop,legacy):
    """Explicit additive route; never reinterpret a failed legacy verdict."""
    if not SUPPLEMENTAL_PUBLICATION_ENABLED:
        raise ValueError("Supplemental publication review is pending; the original failed validation remains authoritative")
    if hop is None: raise ValueError("--hop is required for independent supplemental reconstruction")
    from . import supplemental
    path=Path(path);data=Path(data)
    rebuilt=supplemental.report(data,path,Path(hop),save=False)
    saved=read(path/"summary.json")
    if rebuilt!=saved: raise ValueError("Supplemental verification reconstruction differs")
    if rebuilt.get("registration_sha256")!=digest(path/"registration.json"):
        raise ValueError("Supplemental registration binding differs")
    check_supplemental_summary(data,rebuilt,legacy)
    if legacy_evidence(data,read(data/"validation.json"))!=legacy:
        raise ValueError("Supplemental reconstruction altered original validation evidence")
    return {"summary":rebuilt,"summary_sha256":digest(path/"summary.json"),
        "independently_reconstructed":True,"posthoc":True,"legacy_verdict_preserved":True,
        "scope":"Additive post-hoc audit; original accumulated-rollout comparison and its failed verdict are retained"}


def check_supplemental_summary(data,summary,legacy):
    """Fail closed on incomplete checks; the validator replays their evidence."""
    checks=summary.get("checks",{})
    if (summary.get("verified") is not True or summary.get("complete_physical_validation") is not True
            or not checks or any(value is not True for value in checks.values())):
        raise ValueError("Complete supplemental physical validation is required")
    if (summary.get("original_registration_sha256")!=digest(Path(data)/"registration.json")
            or summary.get("legacy_validation_sha256")!=legacy["validation_sha256"]
            or summary.get("legacy_validation_verified") is not legacy["verified"]):
        raise ValueError("Supplemental registration or original failed verdict binding differs")
    if set(summary.get("cohorts",{}))!=set(KINDS):
        raise ValueError("Supplemental physical cohort census differs")
    for kind in KINDS:
        cohort=summary["cohorts"][kind];census=cohort.get("census",{})
        workers=cohort.get("workers",{});physical=cohort.get("physical_replay",{})
        if (cohort.get("verified") is not True or census.get("complete") is not True
                or census.get("episodes")!=COUNTS[kind]
                or census.get("scheduled_releases")!=COUNTS[kind]*RELEASES
                or set(workers)!=set(MODES) or any(value is not True for value in workers.values())
                or physical.get("verified") is not True or physical.get("complete") is not True
                or physical.get("episodes")!=COUNTS[kind]):
            raise ValueError("Supplemental complete replay/census/worker check differs: "+kind)
    sources=summary.get("supplemental_source_hashes",{})
    if not sources: raise ValueError("Supplemental validator source binding is absent")
    for name,expected in sources.items():
        if digest(child(ROOT,name))!=expected:
            raise ValueError("Supplemental validator source changed: "+name)


def physical_ready(evidence):
    if not evidence or evidence.get("independently_reconstructed") is not True: return False
    legacy=evidence.get("legacy",{})
    if evidence.get("route")=="legacy":
        return legacy.get("verified") is True and legacy.get("complete_physical_validation") is True
    if evidence.get("route")=="supplemental_posthoc":
        extra=evidence.get("supplemental") or {};summary=extra.get("summary",{})
        return bool(SUPPLEMENTAL_PUBLICATION_ENABLED and extra.get("independently_reconstructed") is True
            and extra.get("posthoc") is True and extra.get("legacy_verdict_preserved") is True
            and summary.get("verified") is True and summary.get("complete_physical_validation") is True
            and summary.get("legacy_validation_sha256")==legacy.get("validation_sha256")
            and summary.get("legacy_validation_verified") is legacy.get("verified"))
    return False


def validate_physical(data,hop=None,supplemental_validation=None):
    from . import run
    data=Path(data);registration=run.check_registration(data)
    validation=read(data/"validation.json");completion=read(data/"completion.json")
    if supplemental_validation is None and (validation.get("verified") is not True
            or validation.get("complete_physical_validation") is not True):
        raise ValueError("Complete independent physical replay is required")
    if (not completion.get("run_completed") or not completion.get("sources_unchanged")
            or not completion.get("runtime_unchanged") or completion.get("error") is not None):
        raise ValueError("Formal execution/source/runtime integrity is unresolved")
    if completion.get("registration_sha256")!=digest(data/"registration.json"):
        raise ValueError("Completion registration binding differs")
    for name,expected in completion.get("files",{}).items():
        if digest(child(data,name))!=expected: raise ValueError("Completed artifact changed: "+name)
    for kind in KINDS:
        manifest=read(data/kind/"manifest.json")
        if (not manifest.get("run_completed") or manifest.get("error") is not None
                or manifest.get("close_errors")):
            raise ValueError("Incomplete cohort execution: "+kind)
    legacy=legacy_evidence(data,validation)
    if supplemental_validation is not None:
        # These source, schedule and worker checks are independent of the
        # legacy forecast comparison and are mandatory for either route.
        census={};workers={}
        for kind in KINDS:
            census[kind]=run.check_episode_census(data/kind,registration)
            workers[kind]=run.native_worker_checks(read(data/kind/"setup.json"),
                read(data/kind/"close_metadata.json"),registration)
            if (not census[kind].get("complete") or census[kind].get("episodes")!=COUNTS[kind]
                    or census[kind].get("scheduled_releases")!=COUNTS[kind]*RELEASES
                    or set(workers[kind])!=set(MODES) or not all(workers[kind].values())):
                raise ValueError("Supplemental route cannot bypass source/schedule/worker integrity: "+kind)
        supplemental=supplemental_evidence(data,supplemental_validation,hop,legacy)
        evidence={"route":"supplemental_posthoc","legacy":legacy,"supplemental":supplemental,
            "census":census,"workers":workers,"independently_reconstructed":True}
        return registration,validation,completion,evidence
    for kind in KINDS:
        proof=read(data/kind/"verification.json")
        if (proof.get("verified") is not True or proof.get("complete") is not True
                or proof.get("episodes")!=COUNTS[kind]
                or proof.get("manifest_sha256")!=digest(data/kind/"manifest.json")):
            raise ValueError("Physical replay census/binding differs: "+kind)
        if hop is not None:
            rebuilt=run.verify_cohort(Path(hop),data/kind,registration,save=False)
            if rebuilt!=validation["cohorts"][kind] or not rebuilt.get("verified"):
                raise ValueError("Independent physical reconstruction differs: "+kind)
    evidence={"route":"legacy","legacy":legacy,"supplemental":None,
        "independently_reconstructed":hop is not None}
    return registration,validation,completion,evidence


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


def plot_data(cohorts,identity=None,physical_verification=None):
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
        "physical_verification":physical_verification,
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


def paper_table(measured,out):
    """Compact single-column table; retain the two execution orders separately."""
    labels={"full":"Full","previous_paces":"Cached PACES","paces":"PACES","fixed_refined":"Fixed SQP"}
    lines=[r"\begin{tabular}{@{}rlrrr@{}}",r"\toprule",
        r"Budget & Method & P95 (ms) & Success & Delivery (\%) \\",
        r"(ms) & & P/R & P/R & P/R \\",r"\midrule"]
    for budget in (50,100):
        for mode in MODES:
            pair=[one(measured["strict_groups"],phase=phase,budget_ms=budget,mode=mode)
                  for phase in ("primary","reverse")]
            if any(row["episodes"]!=48 or row["scheduled"]!=960 for row in pair):
                raise ValueError("Paper table requires all 48 episodes and 960 releases per order")
            latency="/".join("--" if row["p95_ms"] is None else f"{row['p95_ms']:.2f}" for row in pair)
            success="/".join(str(row["successes"]) for row in pair)
            delivery="/".join(f"{row['effective_delivery_percent']:.1f}" for row in pair)
            lines.append(f"{budget} & {labels[mode]} & {latency} & {success} & {delivery}"+r" \\")
        if budget==50:lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule",r"\end{tabular}",
        "% P/R are primary/reverse orders. Each success count is out of 48 episodes.",
        "% Effective delivery retains every one of 960 scheduled releases per order, including exits.",
        "% P95 includes every attempted request, including invalid returns; no outcomes are filtered."])
    (Path(out)/"paper_table.tex").write_text("\n".join(lines)+"\n")


def build(data,out,identity_audit=None,hop=None,supplemental_validation=None):
    data,out=Path(data),Path(out)
    if out.exists(): raise FileExistsError("Use a fresh report output directory")
    registration,validation,completion,physical_verification=validate_physical(data,hop,supplemental_validation)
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
        "cohorts":cohorts,"same_input":identity,"physical_verification":physical_verification,
        "publication_ready":identity_ready(identity) and physical_ready(physical_verification),
        "statistics":{"bootstrap_draws":COUNT,"estimators":"unchanged first_tick.report compact/grouped/paired/cost_contrasts",
            "bootstrap_unit":"start within cohort/quadrant; repeated conditions/orders stay together",
            "cost_estimator":"100*(paired complete cost sums ratio - 1); incomplete cases explicitly counted",
            "latency_population":"all submitted requests including errors; busy/unobserved releases remain in delivery denominators",
            "first_tick":"actual installation events; distinct from request latency and 50/100 ms deadlines",
            "scope":"Delayed inputs and trajectories may differ; strict same-input equivalence is checked separately"}}
    if physical_verification["supplemental"] is not None:
        result["source_hashes"].update(physical_verification["supplemental"]["summary"]["supplemental_source_hashes"])
    if result["episodes"]!=960 or result["scheduled_releases"]!=19200:
        raise ValueError("Formal reporting population changed")
    out.mkdir(parents=True)
    for kind,cohort in cohorts.items():
        target=out/kind;target.mkdir()
        for name in ("grouped","all_conditions","pooled","strict_groups","paired","relative_cost"):
            csv_file(target/(name+".csv"),cohort[name])
        csv_file(target/"episodes.csv",episode_rows[kind]);tables(cohort,target);write(target/"all.json",cohort)
    paper_table(cohorts["measured"],out)
    write(out/"all.json",result);write(out/"plot_data.json",plot_data(cohorts,identity,physical_verification))
    files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(out/"publication.json",{"schema":1,"ready":result["publication_ready"],"files":files,
        "report_sources":result["source_hashes"],"data_registration_sha256":result["registration_sha256"],
        "physical_verification_route":physical_verification["route"],
        "legacy_physical_validation_sha256":physical_verification["legacy"]["validation_sha256"],
        "legacy_physical_validation_verified":physical_verification["legacy"]["verified"],
        "supplemental_validation_sha256":None if physical_verification["supplemental"] is None else physical_verification["supplemental"]["summary_sha256"],
        "scope":"Integrity gate only; no performance threshold filters outcomes"})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--identity-audit",type=Path);parser.add_argument("--hop",type=Path)
    parser.add_argument("--supplemental-validation",type=Path,
        help="Explicit reviewed additive post-hoc verification; original failed verdict is retained")
    args=parser.parse_args();result=build(args.data,args.out,args.identity_audit,args.hop,args.supplemental_validation)
    print(json.dumps({"episodes":result["episodes"],"publication_ready":result["publication_ready"]}))


if __name__=="__main__": main()

"""Reintegrate nonlinear episodes from measured service and recompute every canonical motor queue."""
from dataclasses import replace
import gzip
import json
import numpy as np

from experiments.persson_ldl import problem
from experiments.rotor_feedback import replay as reference_replay
from experiments.rotor_tail import bench as previous
from . import cohort, run

physical = run.physical


class CanonicalReference:
    """Adapter for the existing, independently event-driven physical replay."""
    def __init__(self, template):
        self.template=template

    def solve(self, case, horizon, first_state):
        if not np.array_equal(first_state,case.A@case.x0):
            raise ValueError("Unexpected first dynamics right-hand side")
        item=replace(self.template,case=case)
        result=previous.dispatch_winner(item,horizon)
        if result["error"] or result["status"]!=1:
            raise ArithmeticError("Unresolved independent fresh winner")
        u=np.clip(np.array(result["controls"]),case.umin,case.umax)
        states=np.empty((horizon+1,len(case.q)))
        states[0]=case.x0
        for j,cmd in enumerate(u):
            states[j+1]=case.A@states[j]+case.B@cmd
        checked=physical.local.flight.command_queue(case,u,states)
        if not np.array_equal(checked,result["queue"]):
            raise ValueError("Independent execution did not reconstruct the selected physical queue")
        cost=problem.validate_queue(item,horizon,checked)
        if abs(cost-result["J"])>1e-8*max(1.,abs(cost)):
            raise ValueError("Independent physical queue cost changed")
        return result["J"],u,states,0.


def load_manifest(data):
    meta=json.loads((data/"manifest.json").read_text())
    template=run.prototype()
    starts=cohort.states()
    if (meta["sources"]!=run.sources() or meta["archive_sha256"]!=physical.digest(data/run.RAW)
            or meta["source_revision"]!=physical.HOP_COMMIT or meta["plant_sha256"]!=physical.SYSTEMS_SHA256
            or meta["model_key"]!=template.key or meta["settings"]!=run.native_bench.SETTINGS["rotor"]
            or meta["source_starts"]!={g:[x.tolist() for x in a] for g,a in starts.items()}):
        raise ValueError("Published code, model, starts, native settings or archive changed")
    return meta,starts,template


def summarize(detail):
    groups={}
    for row,times in detail:
        for family in ("all",row["family"]):
            key=row["phase"],row["cohort"],family,row["budget_ms"],row["mode"]
            groups.setdefault(key,[]).append((row,times))
    summary=[]
    for (phase,group,family,budget,arm),items in groups.items():
        rows=[r for r,_ in items]
        ms=[t for _,times in items for t in times]
        stats=dict(phase=phase,cohort=group,family=family,budget_ms=budget,mode=arm,starts=len(rows))
        for key in ("success","completed","releases","on_time","late","busy","error","qps","queues_checked",
                    "installed_queues","ground","other_exit","planned_releases"):
            stats[key]=sum(r[key] for r in rows)
        stats["no_delivery"]=sum(r["first_delivery_ms"] is None for r in rows)
        stats["on_time_rate"]=stats["on_time"]/stats["releases"]
        stats["on_time_per_planned_release"]=stats["on_time"]/stats["planned_releases"]
        for key in ("first_delivery_ms","first_timely_request_ms","position_m","speed_mps","attitude_rad","body_rate_radps"):
            vals=[r[key] for r in rows if r[key] is not None]
            stats[f"median_{key}"]=float(np.median(vals)) if vals else None
        stats["p50_request_ms"]=float(np.median(ms)) if ms else None
        stats["p95_request_ms"]=float(np.percentile(ms,95)) if ms else None
        summary.append(stats)
    return summary


def paired(detail):
    pairs=[]
    index={(r["phase"],r["cohort"],r["budget_ms"],r["start"],r["mode"]):r for r,_ in detail}
    for phase in cohort.PHASES:
        for g in cohort.GROUPS:
            for b in (cohort.BUDGETS if phase=="primary" else (50,)):
                for m in ("full","window"):
                    vals=[(index[phase,g,b,i,m],index[phase,g,b,i,"fast"]) for i in range(12)]
                    changes={}
                    for field in ("success","ground","other_exit"):
                        changes[field+"_gained"]=sum(not a[field] and y[field] for a,y in vals)
                        changes[field+"_lost"]=sum(a[field] and not y[field] for a,y in vals)
                    pairs.append(dict(phase=phase,cohort=g,budget_ms=b,baseline=m,comparison="fast",
                                      starts=len(vals)) | changes)
    return pairs


def verify(hop,data,out):
    manifest,starts,template=load_manifest(data)
    f=physical.plant(hop)
    ref=CanonicalReference(template)
    schedule=[(phase,*task) for phase in cohort.PHASES for task in cohort.schedule(phase)]
    detail=[]
    with gzip.open(data/run.RAW,"rt") as fp:
        for expected,line in zip(schedule,fp,strict=True):
            record=json.loads(line)
            actual=tuple(record[k] for k in ("phase","cohort","start","budget_ms","mode"))
            if actual!=expected or record["family"]!=cohort.family(record["cohort"],record["start"]):
                raise ValueError("Nonlinear episode schedule or family changed")
            x=starts[record["cohort"]][record["start"]]
            row,times=reference_replay.episode(f,ref,template.case,record,x)
            exit_event=record["exit"]
            exit_reason=exit_event["reason"] if exit_event else None
            end=exit_event["tick"] if exit_event else physical.design.RELEASES*physical.design.PERIOD
            n_installed=sum("installed_tick" in p and p["installed_tick"]<end for p in record["plans"])
            if (n_installed>0)!=(row["first_delivery_ms"] is not None):
                raise ValueError("Installed-queue count and first delivery disagree")
            row.update(phase=record["phase"],exit_reason=exit_reason,ground=exit_reason=="ground",
                       other_exit=exit_reason is not None and exit_reason!="ground",exit_tick=end if exit_event else None,
                       installed_queues=n_installed,planned_releases=physical.design.RELEASES)
            detail.append((row,times))
    out.mkdir(parents=True,exist_ok=True)
    rows=[r for r,_ in detail]
    physical.write_csv(out/"per_episode.csv",rows)
    physical.write_csv(out/"summary.csv",summarize(detail))
    physical.write_csv(out/"paired.csv",paired(detail))
    audit=dict(episodes=len(rows),releases=sum(r["releases"] for r in rows),planned_releases=sum(r["planned_releases"] for r in rows),
               checked_queues=sum(r["queues_checked"] for r in rows),ground_exits=sum(r["ground"] for r in rows),
               other_exits=sum(r["other_exit"] for r in rows),max_state_error=max(r["max_observation_error"] for r in rows),
               max_motor_error_n=max(r["max_queue_error_n"] for r in rows),max_cost_error=max(r["max_cost_error"] for r in rows),
               archive_sha256=manifest["archive_sha256"])
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit),flush=True)

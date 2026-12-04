"""Reconstruct nonlinear feedback from archived release and delivery events."""
from collections import Counter
from dataclasses import replace
import gzip
import json

from . import cohort as d
from . import run

np = run.np


def episode(f, ref, template, record, x0):
    arrivals = {}
    first_service = None
    free_ns = 0
    queue_error = cost_error = 0.
    count = 0
    plans = record["plans"]
    statuses = []
    for i,p in enumerate(plans):
        ns = i*d.PERIOD*d.TICK_NS
        if p["cycle"] != i:
            raise ValueError("Nonsequential observed releases")
        if ns < free_ns:
            expected = "busy"
            if "wall_ns" in p or "queue" in p:
                raise ValueError("Busy slot dispatched work")
        else:
            dt = p["wall_ns"]
            if type(dt) is not int or dt<=0:
                raise ValueError("Invalid request elapsed time")
            free_ns = ns + dt
            expected = "error" if "error" in p else ("late" if dt>record["budget_ms"]*1e6 else "on_time")
            if expected != "error":
                motors = np.asarray(p["queue"])
                run.checked_motors(motors)
                case = replace(template, x0=run.relative(np.array(p["state"])))
                if not case.first<=p["T"]<=case.cap or motors.shape!=(p["T"],4):
                    raise ValueError("Invalid selected queue")
                value, u, x, _ = ref.solve(case,p["T"],case.A@case.x0)
                reference = run.local.flight.command_queue(case,u,x)
                qe = float(np.max(np.abs(reference-motors)))
                ce = abs(value-p["J"])
                if qe>1e-6 or ce>1e-8*max(1.,abs(value)):
                    raise ValueError("Original winner and dispatched queue differ")
                queue_error = max(queue_error,qe)
                cost_error = max(cost_error,ce)
                count += 1
            if expected=="on_time":
                tick, rem = divmod(free_ns,d.TICK_NS)
                tick += bool(rem)
                if tick!=p["installed_tick"]:
                    raise ValueError("Incorrect installation tick")
                arrivals[tick] = (i*d.PERIOD,motors)
                if first_service is None:
                    first_service = dt/1e6
        if p["status"]!=expected or (expected!="on_time" and "installed_tick" in p):
            raise ValueError("Wrong queue status or invalid stale installation")
        statuses.append(expected)
    x = x0.copy()
    exit_event = None
    queue = []
    origin = 0
    installed = []
    observation_error = 0.
    last_release = 0
    for tick in range(d.RELEASES*d.PERIOD):
        if tick%d.PERIOD==0:
            cycle = tick//d.PERIOD
            last_release=cycle
            if cycle>=len(plans):
                raise ValueError("Missing release prior to plant termination")
            observed=np.asarray(plans[cycle]["state"])
            if observed.shape!=(12,) or not np.isfinite(observed).all():
                raise ValueError("Invalid observed state")
            observation_error=max(observation_error,float(np.max(np.abs(x-observed))))
        if tick in arrivals:
            installed.append(tick)
            origin,queue=arrivals[tick]
        index=(tick-origin)//d.SLOT
        motor=queue[index] if index<len(queue) else run.MID
        xplus=f(x,run.BOUNDED.MIX @ motor)
        reason=run.domain(xplus)
        if reason:
            exit_event=dict(tick=tick+1,reason=reason)
            break
        x=xplus
    observation_error=max(observation_error,float(np.max(np.abs(x-np.asarray(record["last_valid_state"])))))
    if len(plans)!=last_release+1 or observation_error>1e-9 or exit_event!=record["exit"]:
        raise ValueError("Replayed observations, termination or endpoint differ")
    final=run.errors(x) if exit_event is None else None
    if final is None:
        if record["endpoint_errors"] is not None:
            raise ValueError("Exited episode has a full-duration endpoint")
    elif not np.allclose(final,record["endpoint_errors"],rtol=0.,atol=1e-9):
        raise ValueError("Replayed terminal errors differ")
    success=bool(final is not None and all(e<=limit for e,limit in zip(final,run.LIMITS)) and "error" not in statuses)
    if success!=record["success"]:
        raise ValueError("Terminal success mismatch")
    times=[p["wall_ns"]/1e6 for p in plans if "wall_ns" in p]
    counters=Counter(statuses)
    row={k:record[k] for k in ("cohort","start","family","budget_ms","mode")}
    row.update(success=success,completed=not bool(exit_event),releases=len(plans),
               qps=sum(p.get("qps",0) for p in plans),queues_checked=count,
               first_delivery_ms=installed[0]*d.TICK_NS/1e6 if installed else None,
               first_timely_request_ms=first_service if installed else None)
    for key in ("on_time","late","busy","error"):
        row[key]=counters[key]
    for i,key in enumerate(("position_m","speed_mps","attitude_rad","body_rate_radps")):
        row[key]=final[i] if final is not None else None
    row.update(max_observation_error=observation_error,max_queue_error_n=queue_error,max_cost_error=cost_error)
    return row,times


def verify(hop, data, out):
    f=run.plant(hop)
    meta=json.loads((data/"protocol.json").read_text())
    if meta["sources"]!=run.sources() or meta["archive_sha256"]!=run.digest(data/run.RAW):
        raise ValueError("Source or measurement hash changed")
    starts=d.starts()
    if (meta["hop_revision"]!=run.HOP_COMMIT or meta["plant_sha256"]!=run.SYSTEMS_SHA256 or
            not np.array_equal(meta["starts"],starts)):
        raise ValueError("Wrong model or starts")
    case=replace(run.local.flight.cases()[0],price=.05)
    if meta["model_key"]!=run.local.previous.model_key(case):
        raise ValueError("Wrong planning model")
    ref=run.local.common.HorizonQPs(case)
    order=[(g,s,b,a) for g in ("primary","reverse") for s,b,a in d.schedule(g)]
    detail,groups=[],{}
    with gzip.open(data/run.RAW,"rt") as fp:
        for want,line in zip(order,fp,strict=True):
            rec=json.loads(line)
            if tuple(rec[k] for k in ("cohort","start","budget_ms","mode"))!=want:
                raise ValueError("Schedule differs from frozen cohort")
            if rec["family"]!=("mild" if want[1]<6 else "demanding"):
                raise ValueError("Wrong start family")
            row,times=episode(f,ref,case,rec,starts[want[1]])
            detail.append(row)
            for family in ("all",rec["family"]):
                groups.setdefault((want[0],family,want[2],want[3]),[]).append((row,times))
    summary=[]
    for (group,family,budget,arm),values in groups.items():
        rows=[r for r,_ in values]
        times=[v for _,t in values for v in t]
        item=dict(cohort=group,family=family,budget_ms=budget,mode=arm,starts=len(rows))
        for key in ("success","completed","releases","on_time","late","busy","error","qps","queues_checked"):
            item[key]=sum(r[key] for r in rows)
        item["exits"]=len(rows)-item["completed"]
        item["no_delivery"]=sum(r["first_delivery_ms"] is None for r in rows)
        for key in ("first_delivery_ms","first_timely_request_ms","position_m","speed_mps","attitude_rad","body_rate_radps"):
            vals=[r[key] for r in rows if r[key] is not None]
            item["median_"+key]=float(np.median(vals)) if vals else None
        item["p50_request_ms"]=float(np.median(times)) if times else None
        item["p95_request_ms"]=float(np.percentile(times,95)) if times else None
        summary.append(item)
    out.mkdir(exist_ok=True,parents=True)
    run.write_csv(out/"per_episode.csv",detail)
    run.write_csv(out/"summary.csv",summary)
    check=dict(episodes=len(detail),releases=sum(r["releases"] for r in detail),
               queues_checked=sum(r["queues_checked"] for r in detail),
               max_observation_error=max(r["max_observation_error"] for r in detail),
               max_queue_error_n=max(r["max_queue_error_n"] for r in detail),
               max_cost_error=max(r["max_cost_error"] for r in detail))
    (out/"verification.json").write_text(json.dumps(check,indent=2)+"\n")
    print(json.dumps(check),flush=True)

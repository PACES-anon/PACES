"""Audit the registered Go2 paths and export the two advisor-requested tables."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .collect import PROTOCOL, schedule
    from .plan import reference
else:
    from collect import PROTOCOL, schedule
    from plan import reference


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def quartiles(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), p50=None if not values else float(np.percentile(values,50)),
                p95=None if not values else float(np.percentile(values,95)))


def geometry(file, protocol):
    with np.load(file, allow_pickle=False) as archive:
        poses = archive["qpos"]
        times = archive["time_s"]
    require(poses.ndim==2 and poses.shape[1]==19 and len(times)==len(poses),
            "Time and free-base state traces have different lengths")
    require(np.allclose(times, np.arange(len(times))*.002, atol=1e-10, rtol=0),
            "Unexpected time origin or sample interval in model trace")
    finite = np.isfinite(poses).all(axis=1)
    first_invalid = np.flatnonzero(~finite)
    valid = int(first_invalid[0]) if len(first_invalid) else len(poses)
    states = poses[:valid]
    duration = protocol["course_s"]
    last_gate = 0
    gates = np.array([reference(duration*f)[:2] for f in protocol["route_gates"]["fractions"]])
    count = protocol["cross_track_error"]["reference_segments"]
    vertices = np.array([reference(t)[:2] for t in np.linspace(0, duration, count+1)])
    segments = np.diff(vertices, axis=0)
    lengths2 = np.sum(segments**2,axis=1)
    err2 = []
    err_time = []
    checks = protocol["success"]
    for index in range(0,valid,256):
        xy = states[index:index+256,:2]
        relative = xy[:,None,:]-vertices[None,:-1,:]
        weight = np.clip(np.sum(relative*segments,axis=2)/lengths2, 0., 1.)
        delta = relative-weight[:,:,None]*segments
        err2.extend(np.min(np.sum(delta**2,axis=2),axis=1))
        nominal = np.array([reference(t)[:2] for t in times[index:index+len(xy)]])
        err_time.extend(np.sum((xy-nominal)**2,axis=1))
        for p in xy:
            if last_gate < len(gates) and np.linalg.norm(p-gates[last_gate])<=protocol["route_gates"]["radius_m"]:
                last_gate += 1
    result = dict(physical_samples=len(times), finite_samples=valid, last_segment_reached=last_gate,
                  final_model_s=None if not valid else float(times[valid-1]),
                  rms_cross_track_m=None if not err2 else float(np.sqrt(np.mean(err2))),
                  rms_time_reference_m=None if not err_time else float(np.sqrt(np.mean(err_time))),
                  final_xy_error_m=None if not valid else float(np.linalg.norm(states[-1,:2]-vertices[-1])))
    falls = np.zeros(valid,dtype=bool)
    if valid:
        q = states[:,3:7]
        require(np.allclose(np.linalg.norm(q,axis=1), 1.,atol=1e-5, rtol=0),"Invalid model quaternion")
        tilt=np.rad2deg(np.arccos(np.clip(1-2*np.sum(q[:,1:3]**2,axis=1),-1.,1.)))
        falls=(states[:,2]<checks["minimum_base_z_m"]) | (tilt>checks["maximum_tilt_deg"])
        result.update(peak_tilt_deg=float(max(tilt)),minimum_base_z_m=float(min(states[:,2])))
    result["first_fall_model_s"]=float(times[np.flatnonzero(falls)[0]]) if np.any(falls) else None
    flags = []
    if valid < len(poses):
        flags.append("nonfinite")
    if np.any(falls):
        flags.append("fall")
    if not valid or times[valid-1] < duration-1e-10:
        flags.append("course_interrupted")
    if last_gate != len(gates):
        flags.append("incomplete_route")
    if not valid or result["final_xy_error_m"]>checks["final_distance_m_max"]:
        flags.append("endpoint_outside_disk")
    return result, flags


def delta_ms(start, end):
    if start is None or end is None:
        return None
    require(type(start) is int and type(end) is int and end >= start, "Inverted or noninteger board clock")
    return (end-start)/1e6


def requests(folder, key, trial):
    path = folder/"requests.jsonl"
    opener=open
    if not path.exists():
        path=folder/"requests.jsonl.gz"
        opener=gzip.open
    if not path.is_file():
        return []
    result=[]
    with opener(path,"rt") as stream:
        for j,line in enumerate(stream):
            r=json.loads(line)
            require(r["cycle"]==j and r["method"]==key["method"],f"Wrong request order in {key}")
            rx=r.get("t_state_rx")
            origin = r.get("tick_origin_ns", trial.get("clock_origin_ns"))
            require(rx is None or (type(rx) is int and type(origin) is int and rx>=origin),"Tick origin missing")
            phase=None if rx is None else (rx-origin)%5_000_000
            start,ready,checked,installed,used=(r.get(f) for f in
                                ("t_plan_start","t_plan_ready","t_validated","t_install","t_first_use"))
            seq=[t for t in (rx,start,ready,checked,r.get("t_disposition"),installed,used) if t is not None]
            require(seq==sorted(seq),"Request timestamps are out of order")
            lat=delta_ms(rx,installed)
            status=r["status"]
            require((status=="installed")==bool(installed),"Install disposition mismatch")
            T,Q,J=r.get("T"),r.get("queue"),r.get("J")
            if T is not None:
                require(type(T) is int and len(Q)==T and all(len(u)==3 and all(map(isfinite,u)) for u in Q)
                        and isfinite(J),"Malformed validated plan")
                require(r.get("n_qp")==r.get("solved") and type(r.get("n_aux")) is int,"QP/aux count missing")
            good = r.get("verify_ok")
            if good is None and T is not None:
                good=True
            if good is None and status=="error":
                good=False
            result.append(dict(**key,cycle=j,model_release_ns=r.get("model_release_ns"),
                    t_state_rx=rx,t_plan_start=start,t_plan_ready=ready,t_validated=checked,
                    t_disposition=r.get("t_disposition"),t_install=installed,t_first_use=used,tick_phase_ns=phase,
                    horizon=T,objective=J,n_qp=r.get("n_qp"),n_aux=r.get("n_aux"),skipped=r.get("skipped"),
                    verify_ok=good,status=status,met_tick=lat is not None and lat<=5,
                    validated_reply_ms=delta_ms(rx,checked) if T is not None else None,
                    delivered_valid_reply_ms=delta_ms(rx,r.get("t_disposition")) if T is not None else None,
                    disposition_ms=delta_ms(rx,r.get("t_disposition")),installation_ms=lat,
                    first_use_ms=delta_ms(rx,used),first_use_within_5ms=used is not None and delta_ms(rx,used)<=5,
                    error=r.get("error")))
    return result


def export(path, rows, fallback):
    fields=list(dict.fromkeys(k for row in rows for k in row)) or fallback
    with path.open("x", newline="") as stream:
        out=csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def report(data, dest):
    protocol=read(PROTOCOL)
    require((data/"protocol.json").read_bytes()==PROTOCOL.read_bytes(),"Different registration")
    campaign=read(data/"campaign.json")
    registered=schedule()
    require(campaign["design"]==registered and campaign["protocol_sha256"]==hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "Method order or initial conditions differ")
    require("completed_monotonic_ns" in campaign and len(campaign["trials"])==len(registered),"Campaign incomplete")
    rr=[]; trials=[]
    for spec,run in zip(registered,campaign["trials"]):
        require(all(run[k]==v for k,v in spec.items()),"Campaign manifest changed")
        key = {k:spec[k] for k in ("run_id","platform","method","trial_idx","condition")}
        folder=data/spec["run_id"]
        trial=read(folder/"trial.json") if (folder/"trial.json").is_file() else {}
        if trial:
            require(trial["case_id"]==spec["case_id"] and trial["method"]==spec["method"] and
                    trial["offset"]==spec["offset"] and trial["actuator_outputs"]=="inhibited" and
                    trial["observation_source"]=="MuJoCo feedback" and trial["budget_ms"]==protocol["queue_deadline_ms"]
                    and trial["control_ms"]==protocol["queue_consumer_period_ms"],
                    f"Wrong measured condition at {spec['run_id']}")
            require(set(trial["sha256"])=={"requests.jsonl","ticks.npz"} and all(
                    hashlib.sha256((folder/name).read_bytes()).hexdigest()==sha for name,sha in trial["sha256"].items()),
                    f"Archive digest mismatch at {spec['run_id']}")
        req=requests(folder,key,trial)
        rr.extend(req)
        flags=[]
        if (folder/"ticks.npz").is_file():
            task,flags=geometry(folder/"ticks.npz",protocol)
        else:
            task=dict(last_segment_reached=None,final_model_s=None,rms_cross_track_m=None,final_xy_error_m=None)
            flags.append("missing_model_trace")
        if run["returncode"]!=0:
            flags.append("runner_exit_"+str(run["returncode"]))
        if not trial:
            flags.append("missing_trial_record")
        elif trial.get("abort_reason"):
            flags.append(str(trial["abort_reason"]))
        if trial:
            require(trial["n_requests"]==len(req) and bool(trial["course_success"])==(not flags),
                    f"Geometry or submitted-request count mismatch at {spec['run_id']}")
            require(trial["gates_reached"]==task["last_segment_reached"] and np.allclose(
                    [trial["rms_crosstrack_m"],trial["endpoint_error_m"],trial["rms_timed_xy_m"]],
                    [task["rms_cross_track_m"],task["final_xy_error_m"],task["rms_time_reference_m"]],
                    atol=1e-10,rtol=1e-10),f"Raw trace does not reproduce path metrics at {spec['run_id']}")
        # The logging protocol counts all returned dispositions, including late and invalid.
        expected=round(protocol["course_s"]*1000/protocol["request_period_ms"])
        require(len(req)<=expected,"Extra releases")
        row=dict(**key,success=not flags,abort_reason="|".join(dict.fromkeys(flags)),all_scheduled_releases=expected,
                 observed_requests=len(req),missing_scheduled_releases=expected-len(req),
                 meets_5ms=sum(r["met_tick"] for r in req),used_by_5ms=sum(r["first_use_within_5ms"] for r in req),
                 installed=sum(r["status"]=="installed" for r in req),returned_valid=sum(r["verify_ok"] is True for r in req),
                 **task)
        for field in ("joint_limit_violation_samples","max_joint_excess_rad","torque_limit_violation_ticks",
                      "peak_torque_excess_nm","torque_saturation_ticks","nonfoot_contact_ticks","nonfoot_contact_count",
                      "fall_samples","n_torque_intervals","physical_starts_late_by_period","control_ticks_late_by_period",
                      "clock_origin_ns","wall_end_ns"):
            if field in trial and not isinstance(trial[field],(list,dict)):
                row[field]=trial[field]
        if trial:
            # Count controller-side use during each release window. Repeated consumption
            # of a valid entry within its 50-ms queue step is an intended zero-order hold.
            with np.load(folder/"ticks.npz",allow_pickle=False) as z:
                c=z["control_source_index"]; cm=z["control_model_ns"]
                require(len(c)==len(cm) and c.shape[1]==2 and np.all(cm==np.arange(len(c))*5_000_000),
                        f"Controller clock differs at {spec['run_id']}")
                row.update(consumer_ticks=len(cm),no_queue_ticks=int((c[:,0]<0).sum()),
                      expired_queue_ticks=int(((c[:,0]>=0)&(c[:,1]<0)).sum()),
                      active_previous_release_queue_ticks=int(((c[:,0]>=0)&(c[:,1]>=0)&
                      (c[:,0]<cm//200_000_000)).sum()))
        trials.append(row)
    summary = {}
    for method in ("full","paces","fixed"):
        rows=[r for r in rr if r["method"]==method]
        runs=[r for r in trials if r["method"]==method]
        count=sum(r["all_scheduled_releases"] for r in runs)
        solved=[r for r in rows if r["n_qp"] is not None]
        valid=[r for r in rows if r["verify_ok"] is True]
        summary[method]=dict(trials=len(runs),successes=sum(r["success"] for r in runs),scheduled=count,
                observed=len(rows),unobserved=count-len(rows),dispositions=dict(Counter(r["status"] for r in rows)),
                verified_returns=len(valid),qp_counted_requests=len(solved),
                n_qp=sum(r["n_qp"] for r in solved), n_aux=sum(r["n_aux"] for r in solved),
                n_qp_per_counted_request=float(np.mean([r["n_qp"] for r in solved])) if solved else None,
                n_aux_per_counted_request=float(np.mean([r["n_aux"] for r in solved])) if solved else None,
                certified_omissions=sum(r["skipped"] for r in solved),
                phase_ns=quartiles(r["tick_phase_ns"] for r in rows),
                validated_on_worker_ms=quartiles(r["validated_reply_ms"] for r in valid),
                delivered_valid_reply_ms=quartiles(r["delivered_valid_reply_ms"] for r in valid),
                installation_ms=quartiles(r["installation_ms"] for r in rows),
                first_use_ms=quartiles(r["first_use_ms"] for r in rows),
                installation_hits_5ms=sum(r["met_tick"] for r in rows),first_use_hits_5ms=sum(r["first_use_within_5ms"] for r in rows),
                installed=sum(r["installed"] for r in runs),median_per_run_cross_track_rms_m=
                quartiles(r["rms_cross_track_m"] for r in runs)["p50"],
                achieved_segments=[r["last_segment_reached"] for r in runs])
    evidence=dict(scope="Orin NX board timing and MuJoCo state feedback; motor outputs disabled",
           protocol_sha256=campaign["protocol_sha256"],complete_request_definition="actual t_install minus t_state_rx",
           valid_reply_definition="state reception to parent receipt and disposition of a validated return, including late replies",
           denominators="Planned exposure includes every release across all assigned trials; observed includes state callbacks before termination. Uninstalled and missing releases count as misses against planned exposure.",
           summaries=summary)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as root:
        stage=Path(root)/"verified"
        stage.mkdir()
        export(stage/"requests.csv",rr,["run_id","cycle","status"])
        export(stage/"runs.csv",trials,["run_id","status"])
        (stage/"summary.json").write_text(json.dumps(evidence, indent=2,allow_nan=False)+"\n")
        if dest.exists():
            for f in stage.iterdir():
                require((dest/f.name).is_file() and (dest/f.name).read_bytes()==f.read_bytes(),
                        f"An existing report differs at {f.name}")
        else:
            stage.rename(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    report(args.data,args.out)

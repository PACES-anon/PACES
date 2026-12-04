"""Jetson wall-clock planner, software velocity queue and independent MuJoCo Go2 plant.

No hardware middleware, device or network interface is opened. The child process
communicates through a private local multiprocessing pipe only.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import threading
import time
import types

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from figure_source.platforms import go2_contact as leg
from experiments.go2_edge import plan

NS = 1_000_000_000
STEP_NS = 2_000_000
REPLAN_NS = 200_000_000
CLOCK = time.monotonic_ns


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assets(folder):
    manifest = json.loads((ROOT / "figure_source/platforms/go2_assets.json").read_text())
    for key, expected in manifest["sha256"].items():
        if digest(folder/key) != expected:
            raise ValueError(f"Go2 asset differs: {key}")
    return manifest["commit"]


def pin(cpu):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
        if os.sched_getaffinity(0) != {cpu}:
            raise RuntimeError("Unexpected CPU affinity")


def serial(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def checked(result, method, previous):
    if not isinstance(result["T"], (int, np.integer)):
        raise ValueError("Non-integer horizon")
    T, J = int(result["T"]), float(result["J"])
    q = np.asarray(result["queue"], dtype=float)
    if T not in plan.HORIZONS or (method == "fixed" and T != plan.FIXED) or not math.isfinite(J):
        raise ValueError("Invalid horizon or objective")
    if q.shape != (T, 3) or not np.all(np.isfinite(q)):
        raise ValueError("Incomplete or nonfinite body-velocity queue")
    if np.any(np.abs(q) > (np.asarray(plan.SPEED_LIMIT)/plan.SCALE) + 1e-12):
        raise ValueError("Body-velocity limit exceeded")
    previous_grid = np.rint(np.asarray(previous)*plan.SCALE)/plan.SCALE
    changes = np.diff(np.vstack((previous_grid,q)),axis=0)
    if np.any(np.abs(changes) > np.asarray(plan.ACCEL_LIMIT)*plan.DT/plan.SCALE + 1e-12):
        raise ValueError("Body-acceleration limit exceeded")
    return json.loads(json.dumps(result, default=serial, allow_nan=False))


def worker(pipe, cpu):
    pin(cpu)
    pipe.send(("ready", os.getpid(), sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None))
    while True:
        req = pipe.recv()
        if req is None:
            break
        cycle, method, obs, t, previous = req
        start = CLOCK()
        ready = None
        try:
            result = plan.plan(method, obs, t, previous)
            ready = CLOCK()
            payload = checked(result, method, previous)
            reply = (cycle, start, ready, CLOCK(), payload, None)
        except Exception as exc:
            reply = (cycle, start, ready, CLOCK(), None, f"{type(exc).__name__}: {exc}")
        pipe.send(reply)
    pipe.close()


class Mailbox:
    """A single outstanding job; a helper thread atomically installs valid timely queues."""
    def __init__(self, cpu, deadline_ms):
        self.pipe, child = mp.get_context("spawn").Pipe()
        self.process = mp.get_context("spawn").Process(target=worker, args=(child, cpu))
        self.process.start()
        child.close()
        if not self.pipe.poll(60):
            raise RuntimeError("Planner did not start")
        self.ready = self.pipe.recv()
        self.lock = threading.Lock()
        self.rows = []
        self.active = None
        self.busy = False
        self.open = True
        self.error = None
        self.deadline = int(deadline_ms * 1e6)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            while True:
                cycle, start, ready, validated, result, err = self.pipe.recv()
                with self.lock:
                    row = self.rows[cycle]
                    row.update(t_plan_start=start, t_plan_ready=ready, t_validated=validated, verify_ok=(err is None))
                    if result is not None:
                        row.update(result)
                        queue = tuple(tuple(x) for x in result["queue"])
                    commit = CLOCK()
                    row["t_disposition"] = commit
                    if err:
                        row.update(status="error", error=err)
                    elif not self.open:
                        row["status"] = "after_trial"
                    elif commit - row["t_state_rx"] > self.deadline:
                        row["status"] = "late"
                    else:
                        # Single atomic publication under the same lock as the velocity consumer.
                        row["t_install"] = commit
                        self.active = (row, queue)
                        row["status"] = "installed"
                    self.busy = False
        except EOFError:
            pass
        except BaseException as exc:
            self.error = repr(exc)

    def submit(self, method, cycle, t_ns, obs, previous, rx, origin):
        row = dict(cycle=cycle, method=method, model_release_ns=t_ns, tick_origin_ns=origin,
                   t_state_rx=rx, t_plan_start=None,t_plan_ready=None,t_validated=None,
                   t_install=None,t_disposition=None,t_first_use=None,first_use_model_ns=None,
                   observation=list(map(float,obs)),previous=list(map(float,previous)),
                   T=None,J=None,queue=None,solved=None,skipped=None,certificate=None,verify_ok=None)
        with self.lock:
            self.rows.append(row)
            if self.busy:
                row["status"] = "busy"
                row["t_disposition"] = CLOCK()
                return
            self.busy = True
            row["status"] = "pending"
            self.pipe.send((cycle,method,row["observation"],t_ns/NS,row["previous"]))

    def consume(self, t_ns):
        with self.lock:
            now = CLOCK()
            if self.active is None:
                return now, -1,-1,(0.,0.,0.)
            row, queue = self.active
            index = (t_ns-row["model_release_ns"])//round(plan.DT*NS)
            if index >= len(queue):
                return now,row["cycle"],-1,(0.,0.,0.)
            if row["t_first_use"] is None:
                row["t_first_use"],row["first_use_model_ns"] = now,t_ns
            return now,row["cycle"],int(index),queue[index]

    def close(self):
        with self.lock:
            self.open = False
            self.pipe.send(None)
        self.process.join(20)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.reader.join(3)
        self.pipe.close()
        for row in self.rows:
            if row["status"] == "pending":
                row["status"] = "unfinished"
        if self.error or self.process.exitcode != 0:
            raise RuntimeError(f"Planner failed: {self.error}, process {self.process.exitcode}")


class VelocityTarget:
    """Local stance and touchdown references from the actual software queue."""
    SPEED_CAP=np.array([.28,.015,.42])
    FILTER_S=.46
    MAX_BASE_LEAD=.40
    MAX_HEADING_LEAD=.55
    MAX_FOOT_XY_FROM_HIP=.27

    def __init__(self,xy,yaw):
        self.xy, self.yaw = np.array(xy,dtype=float),float(yaw)
        self.t = 0.
        self.u = np.zeros(3)

    def course(self,t):
        elapsed=t-self.t
        angle=self.u[2]*elapsed
        a=math.sin(angle)/angle if abs(angle)>1e-7 else 1-angle*angle/6
        b=(1-math.cos(angle))/angle if abs(angle)>1e-7 else angle/2
        body = elapsed*np.array([a*self.u[0]-b*self.u[1],b*self.u[0]+a*self.u[1]])
        yaw=self.yaw+angle
        return self.xy+leg.rotation(self.yaw)@body,yaw,leg.rotation(yaw)@self.u[:2]

    def footprint(self,t):
        xy,yaw,_=self.course(t)
        landing=xy+leg.SOLE@leg.rotation(yaw).T
        base_rotation=leg.rotation(self.yaw)
        relative=(landing-self.xy)@base_rotation-leg.HIPS
        # Keep swing targets in reach of the leg at its 0.30 m stance height.
        scale=np.minimum(1.,self.MAX_FOOT_XY_FROM_HIP/np.maximum(1e-12,np.linalg.norm(relative,axis=1)))
        return self.xy+(leg.HIPS+relative*scale[:,None])@base_rotation.T

    def advance(self,t,u,observed):
        xy,yaw,_=self.course(t)
        actual=np.asarray(observed[:2]); error=xy-actual
        self.xy=actual+error*min(1.,self.MAX_BASE_LEAD/max(1e-12,np.linalg.norm(error)))
        angle=math.atan2(math.sin(yaw-observed[2]),math.cos(yaw-observed[2]))
        self.yaw=observed[2]+np.clip(angle,-self.MAX_HEADING_LEAD,self.MAX_HEADING_LEAD)
        constrained=np.clip(u,-self.SPEED_CAP,self.SPEED_CAP)
        self.u+=min(1.,leg.DT/self.FILTER_S)*(constrained-self.u)
        self.t=t


class Plant:
    def __init__(self,folder,offset):
        self.model,self.feet=leg.setup(folder)
        m=self.model
        self.data=d=mj.MjData(m)
        self.floor=m.geom("ground").id
        self.footids=set(map(int,self.feet))
        xy,yaw,_=leg.course(0)
        xy=xy+offset[:2];yaw+=offset[2]
        self.target=VelocityTarget(xy,yaw)
        self.gait=g=leg.Gait(m,self.feet)
        # Bind only the two trajectory dependencies on private copies of the
        # pinned gait methods. The original code and its module globals remain intact.
        for name,reference in (("command",{"course":self.target.course}),
                               ("targets",{"footprints_at":self.target.footprint})):
            f=getattr(leg.Gait,name)
            copied=types.FunctionType(f.__code__,f.__globals__|reference,f.__name__,f.__defaults__,f.__closure__)
            setattr(g,name,types.MethodType(copied,g))
        g.stance[:,:2]=self.target.footprint(0)
        g.liftoff[:]=g.stance;g.touchdown[:]=g.stance
        d.qpos[:3]=[*xy,.300]
        d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
        d.qpos[7:]=leg.inverse_legs(g.stance,xy,yaw)
        self.jacs=np.empty((4,3,m.nv))
        for i in range(round(leg.SETTLE/leg.DT)):
            self.step(i*leg.DT-leg.SETTLE,(0.,0.,0.),False)

    def observe(self):
        q=self.data.qpos
        w,x,y,z=q[3:7]
        return [q[0],q[1],math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]

    def step(self,t,u,measure=True):
        m,d=self.model,self.data
        if t>=0:
            self.target.advance(t,u,self.observe())
        mj.mj_forward(m,d)
        self.gait.command(m,d,t,self.feet,self.jacs)
        mj.mj_forward(m,d)
        nonfoot=0
        if measure:
            for j in range(d.ncon):
                c=d.contact[j]
                a,b=int(c.geom1),int(c.geom2)
                if self.floor in (a,b) and (b if a==self.floor else a) not in self.footids:
                    wrench=np.empty(6)
                    mj.mj_contactForce(m,d,j,wrench)
                    nonfoot+=int(wrench[0]>.1)
        ctrl=d.ctrl.copy()
        torque=d.actuator_force.copy()
        mj.mj_step(m,d)
        return ctrl,torque,nonfoot


def course_metrics(plant,arr,duration):
    xy=arr["base_xy_m"]
    reference=np.asarray([plan.reference(i*.25)[:2] for i in range(141)])
    delta=np.diff(reference,axis=0); lengths=(delta*delta).sum(axis=1)
    errors=[]
    for a in range(0,len(xy),512):
        diff=xy[a:a+512,None,:]-reference[:-1]
        u=np.clip((diff*delta).sum(axis=2)/lengths,0.,1.)
        errors.extend(np.sqrt(((diff-u[:,:,None]*delta)**2).sum(axis=2).min(axis=1)))
    timed=np.asarray([plan.reference(t)[:2] for t in arr["time_s"]])
    gate_ids=[]; index=0
    for k,pt in enumerate(xy):
        if index<8 and np.linalg.norm(pt-np.asarray(plan.reference(leg.PERIOD*(index+1)/8)[:2]))<=.20:
            gate_ids.append(k);index+=1
    q=arr["qpos"]; torque=arr["torque_Nm"]; m=plant.model
    joint_exc=np.maximum(q[:,7:]-m.jnt_range[1:,1],m.jnt_range[1:,0]-q[:,7:]).max(axis=1)
    # Go2 hinge transmission has unit gear. Compare physical actuator force and command against the MJCF bounds.
    torquetol=np.maximum(torque-m.actuator_ctrlrange[:,1],m.actuator_ctrlrange[:,0]-torque) if len(torque) else np.zeros((1,12))
    c=arr["ctrl_Nm"]
    clip=np.isclose(c,m.actuator_ctrlrange[:,0],rtol=0,atol=1e-10)|np.isclose(c,m.actuator_ctrlrange[:,1],rtol=0,atol=1e-10)
    tilt=np.rad2deg(np.arccos(np.clip(1.-2.*(q[:,4]**2+q[:,5]**2),-1.,1.)))
    fall=(q[:,2]<.15)|(tilt>45.)
    final=float(np.linalg.norm(xy[-1]-reference[-1]))
    return dict(course_s=float(duration),completed_model_s=float(arr["time_s"][-1]),
                gates_reached=index,gate_sample_indices=gate_ids,endpoint_error_m=final,
                rms_crosstrack_m=float(np.sqrt(np.mean(np.square(errors)))),
                rms_timed_xy_m=float(np.sqrt(np.mean(((xy-timed)**2).sum(axis=1)))),
                fall=bool(np.any(fall)),fall_samples=int(fall.sum()),
                joint_limit_violation_samples=int((joint_exc>1e-10).sum()),
                max_joint_excess_rad=float(max(0.,joint_exc.max())),
                torque_limit_violation_ticks=int(np.any(torquetol>1e-10,axis=1).sum()),
                peak_torque_excess_nm=float(max(0.,torquetol.max())),
                torque_saturation_ticks=int(clip.any(axis=1).sum()),
                nonfoot_contact_ticks=int((arr["nonfoot_contacts"]>0).sum()),
                nonfoot_contact_count=int(arr["nonfoot_contacts"].sum()),maximum_tilt_deg=float(tilt.max()),
                minimum_base_height_m=float(q[:,2].min()),course_success=bool(
                    len(fall)==round(leg.PERIOD/leg.DT)+1 and index==8 and final<=.2 and not fall.any()))


def write_json(path,obj):
    path.write_text(json.dumps(obj,default=serial,indent=2,allow_nan=False)+"\n")


def summary_ns(values):
    return {k:float(v)/1e6 for k,v in zip(("p50_ms","p95_ms","max_ms"),
                                            np.percentile(values,[50,95,100]))} if len(values) else {}


def measured(args):
    folder=args.out
    folder.mkdir(parents=True,exist_ok=False)
    commit=verify_assets(args.model)
    if args.physics_cpu is not None and args.physics_cpu==args.planner_cpu:
        raise ValueError("Use distinct CPUs for physics/middleware and solver")
    plant=Plant(args.model,args.offset); pin(args.physics_cpu)
    # The child sets its own affinity after spawn even when the parent is pinned.
    box=Mailbox(args.planner_cpu,args.budget_ms)
    run_ns=round(args.duration_s*NS)
    steps=run_ns//STEP_NS
    consume_ns=round(args.control_ms*1_000_000)
    if steps*STEP_NS!=run_ns or consume_ns<=0:
        raise ValueError("Duration must be a multiple of 2 ms and control period must be positive")
    qpos=np.empty((steps+1,plant.model.nq)); qvel=np.empty((steps+1,plant.model.nv))
    outputs=np.empty((steps,3)); gait_velocity=np.empty((steps,3)); gait_pose=np.empty((steps,3))
    controls=np.empty((steps,12));torques=np.empty((steps,12))
    nonfoot=np.empty(steps,np.int16); physics_clock=np.empty((steps,2),np.int64)
    metadata=np.empty((steps,2),np.int32)
    d=plant.data;qpos[0],qvel[0]=d.qpos,d.qvel
    warnings_at_start=d.warning.number.copy()
    consume=[]; u=(0.,0.,0.); src=idx=-1; k=0; release=0; control=0; failure=None
    origin=CLOCK()+30_000_000
    try:
        while k<steps:
            now_model=min(k*STEP_NS,control)
            wait=origin+now_model-CLOCK()
            if wait>0: time.sleep(wait/NS)
            if now_model==release:
                rx=CLOCK();observed=plant.observe()
                box.submit(args.method,len(box.rows),now_model,observed,u,rx,origin)
                release+=REPLAN_NS
            if now_model==control:
                wall,src,idx,u=box.consume(now_model)
                consume.append((control,wall,src,idx,*u))
                control+=consume_ns
            if now_model==k*STEP_NS:
                begin=CLOCK()
                cm,tq,contacts=plant.step(now_model/NS,u)
                end=CLOCK()
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                    raise FloatingPointError("Nonfinite Go2 state")
                if (d.warning.number[4:]>warnings_at_start[4:]).any():
                    raise FloatingPointError("MuJoCo issued a numerical warning")
                outputs[k]=u;metadata[k]=[src,idx]
                gait_velocity[k]=plant.target.u;gait_pose[k]=[*plant.target.xy,plant.target.yaw]
                controls[k],torques[k],nonfoot[k]=cm,tq,contacts
                physics_clock[k]=[begin,end]
                k+=1;qpos[k]=d.qpos;qvel[k]=d.qvel
    except (RuntimeError,ValueError,ArithmeticError) as exc:
        failure=repr(exc)
    finally:
        last_wall=CLOCK()
        box.close()
    qpos=qpos[:k+1]; qvel=qvel[:k+1]
    arr=dict(time_s=np.arange(k+1,dtype=float)*leg.DT,base_xy_m=qpos[:,:2],qpos=qpos,qvel=qvel,
             body_velocity=outputs[:k],gait_velocity=gait_velocity[:k],gait_pose=gait_pose[:k],
             ctrl_Nm=controls[:k],torque_Nm=torques[:k],nonfoot_contacts=nonfoot[:k],
             source_cycle_index=metadata[:k],physics_wall_ns=physics_clock[:k],
             control_model_ns=np.array([r[0] for r in consume],np.int64),
             control_wall_ns=np.array([r[1] for r in consume],np.int64),
             control_source_index=np.array([r[2:4] for r in consume],np.int32),
             control_body_velocity=np.array([r[4:] for r in consume],float))
    np.savez_compressed(folder/"ticks.npz",**arr)
    with (folder/"requests.jsonl").open("x") as stream:
        for r in box.rows: stream.write(json.dumps(r,default=serial,separators=(",",":"),allow_nan=False)+"\n")
    stats=course_metrics(plant,arr,args.duration_s)
    if failure:
        stats["course_success"]=False
    meta=dict(case_id=args.case_id,offset=list(args.offset),method=args.method,clock_origin_ns=origin,
              status="aborted" if failure else "completed",abort_reason=failure,wall_end_ns=last_wall,
              planner_pid=box.ready[1],planner_affinity=box.ready[2],
              physics_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
              actuator_outputs="inhibited",output_sink="private in-process velocity queue and mjData.ctrl only",
              observation_source="MuJoCo feedback",model_commit=commit,
              clock="time.monotonic_ns",budget_ms=args.budget_ms,control_ms=args.control_ms,
              replay_clock="recorded software consumer decisions at simulated 2 ms boundaries",
              n_states=k+1,n_torque_intervals=k,n_requests=len(box.rows),
              physics_service=summary_ns(np.diff(arr["physics_wall_ns"],axis=1).reshape(-1)),
              physics_start_lateness=summary_ns(arr["physics_wall_ns"][:,0]-origin-np.arange(k,dtype=np.int64)*STEP_NS),
              physical_starts_late_by_period=int(np.sum(arr["physics_wall_ns"][:,0]-origin-np.arange(k,dtype=np.int64)*STEP_NS>=STEP_NS)),
              control_lateness=summary_ns(arr["control_wall_ns"]-origin-arr["control_model_ns"]),
              control_ticks_late_by_period=int(np.sum(arr["control_wall_ns"]-origin-arr["control_model_ns"]>=consume_ns)),
              sha256={n:digest(folder/n) for n in ("requests.jsonl","ticks.npz")},
              source_sha256={p.name:digest(p) for p in [Path(__file__),Path(plan.__file__),Path(leg.__file__)]},**stats)
    write_json(folder/"trial.json",meta)
    print(json.dumps({k:meta[k] for k in ("case_id","method","status","n_requests","gates_reached","rms_crosstrack_m",
          "course_success","physics_service","control_ticks_late_by_period")}),flush=True)


def replay(args):
    src=args.replay
    meta=json.loads((src/"trial.json").read_text())
    if any(digest(src/n)!=h for n,h in meta["sha256"].items()):
        raise ValueError("Archive hash mismatch")
    if meta["model_commit"]!=verify_assets(args.model):
        raise ValueError("Model commit differs")
    hashes=meta["source_sha256"]
    if any(digest(p)!=hashes[p.name] for p in (Path(__file__),Path(plan.__file__),Path(leg.__file__))):
        raise ValueError("Measured sources differ")
    plant=Plant(args.model,np.array(meta["offset"]))
    with np.load(src/"ticks.npz",allow_pickle=False) as archive:
        arr={key:archive[key] for key in archive.files}
        rows=[json.loads(line) for line in (src/"requests.jsonl").read_text().splitlines()]
        q=arr["qpos"]; v=arr["qvel"]; last=(0.,0.,0.); c=-1
        def eq(a,b,where):
            if not np.array_equal(a,b):
                raise ValueError(f"Reconstruction mismatch at {where}")
        eq(q[0],plant.data.qpos,"initial pose")
        eq(v[0],plant.data.qvel,"initial velocity")
        for k,command in enumerate(arr["body_velocity"]):
            t=k*STEP_NS
            if t%REPLAN_NS==0:
                r=rows[t//REPLAN_NS]
                eq(plant.observe(),r["observation"],("feedback",k))
                eq(last,r["previous"],("previous body velocity",k))
            while c+1<len(arr["control_model_ns"]) and arr["control_model_ns"][c+1]<=t:
                c+=1
                wall=int(arr["control_wall_ns"][c]); instant=int(arr["control_model_ns"][c])
                ready=[r for r in rows if r["t_install"] is not None and r["t_install"]<=wall]
                active=max(ready,key=lambda r:r["t_install"]) if ready else None
                index=(instant-active["model_release_ns"])//round(plan.DT*NS) if active else -1
                if active and index>=active["T"]: index=-1
                last=active["queue"][index] if index>=0 else (0.,0.,0.)
                expected=(active["cycle"] if active else -1,index)
                eq(expected,arr["control_source_index"][c],("source/age",k))
                eq(last,arr["control_body_velocity"][c],("consumed velocity",k))
            eq(command,last,("held velocity",k))
            eq(arr["source_cycle_index"][k],arr["control_source_index"][c],("applied queue",k))
            cm,tq,nonfoot=plant.step(t/NS,last)
            eq(plant.target.u,arr["gait_velocity"][k],("gait-filtered velocity",k))
            eq([*plant.target.xy,plant.target.yaw],arr["gait_pose"][k],("local stance target",k))
            eq(cm,arr["ctrl_Nm"][k],("12 motor commands",k));eq(tq,arr["torque_Nm"][k],("12 torques",k))
            eq(nonfoot,arr["nonfoot_contacts"][k],("contacts",k))
            eq(q[k+1],plant.data.qpos,("qpos",k));eq(v[k+1],plant.data.qvel,("qvel",k))
        summary=dict(passed=True,case_id=meta["case_id"],method=meta["method"],
                     model_intervals=len(q)-1,torque_values=12*(len(q)-1),
                     control_ticks=len(arr["control_model_ns"]),requests=len(rows),raw_sha256=meta["sha256"])
    write_json(args.out or src/"verify_plant.json",summary)
    print(json.dumps(summary),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",type=Path);p.add_argument("--replay",type=Path)
    p.add_argument("--case-id",default="nominal"); p.add_argument("--method",choices=("full","paces","fixed"),default="paces")
    p.add_argument("--offset-world-x",type=float,default=0.);p.add_argument("--offset-world-y",type=float,default=0.)
    p.add_argument("--offset-yaw",type=float,default=0.)
    p.add_argument("--duration-s",type=float,default=35.);p.add_argument("--budget-ms",type=float,default=50.)
    p.add_argument("--control-ms",type=float,default=5.);p.add_argument("--physics-cpu",type=int);p.add_argument("--planner-cpu",type=int)
    args=p.parse_args();args.offset=np.array([args.offset_world_x,args.offset_world_y,args.offset_yaw])
    if args.replay:
        replay(args)
    elif args.out is None:
        p.error("Supply a fresh --out directory for a measured trial")
    else:
        measured(args)


if __name__=="__main__":
    main()

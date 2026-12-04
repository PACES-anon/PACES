"""Motor-bounded nonlinear horizon selection. See README.txt for the fixed design."""
import argparse
import csv
from functools import partial
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
MASS, GRAVITY, ARM, DRAG_ARM = 1., 9.81, .20, .016
DT, N, HMIN, PASSES, PRICE = .05, 160, 20, 16, .05
MID = MASS*GRAVITY/4
MAX_MOTOR = 2*MID
# Columns order the motors counterclockwise: (+,+),(-,+),(-,-),(+,-).
xy = ARM/np.sqrt(2) * np.array([[1,1],[-1,1],[-1,-1],[1,-1]])
MIX = np.vstack([np.ones(4),xy[:,1],-xy[:,0],DRAG_ARM*np.array([1,-1,1,-1])])
METHODS = ("HOP","QR_full","QR_time","QR_prefix")
GOAL = np.zeros(12)
GOAL[2] = 1.
R = .08*np.eye(4)
WRAP = [6,7,8]


def forces(command):
    return MID*(1+np.tanh(command))


def cases():
    rng=np.random.default_rng(2026)
    states={}
    for group in ("mild","demanding"):
        for i in range(4):
            if group=="demanding" and i==0:
                x=GOAL.copy(); x[:3]+=[2,2,2]
                states["demanding_ref"]=x
                continue
            mild=group=="mild"
            bounds=(.2,.6,.25,.65,.1,.04,.08) if mild else (1.1,2.2,1.1,2.2,.3,.12,.12)
            lo,hi,zlo,zhi,vmax,tilt,yaw=bounds
            x=GOAL.copy()
            x[:2]=rng.choice([-1.,1.],2)*rng.uniform(lo,hi,2)
            x[2]+=rng.uniform(zlo,zhi)
            x[3:6]=rng.uniform(-vmax,vmax,3)
            x[6:8]=rng.uniform(-tilt,tilt,2)
            x[8]=rng.uniform(-yaw,yaw)
            states[f"{group}_{i}"]=x
    return states


def audit_derivatives(F, linearize):
    import ddp
    rng=np.random.default_rng(162026); errors=np.zeros(2)
    for i in range(32):
        x=rng.uniform(-.8,.8,12)
        q=rng.uniform(-5,5,4) if i%2 else rng.uniform(-1,1,4)
        analytic=linearize(F,x[None,:],q[None,:])
        numerical=ddp.linearize_trajectory(F,x[None,:],q[None,:],eps=1e-5)
        for j in range(2):
            errors[j]=max(errors[j],np.max(np.abs(analytic[j][0]-numerical[j][0])))
    assert max(errors)<2e-8, errors
    return errors.tolist()


def audit_execution(X, U, Q, terminal, F, T):
    from ddp import cost_true
    from utils import rollout
    states=rollout(F,X[0],U[:T])
    np.testing.assert_allclose(states,X[:T+1],rtol=0,atol=5e-10)
    e=states-GOAL
    e[:,6:9]=(e[:,6:9]+np.pi)%(2*np.pi)-np.pi
    u=U[:T]
    cost=float((np.sum((e[:-1]@Q)*e[:-1])+np.sum((u@R)*u)+terminal*(e[-1]@e[-1]))*.5+PRICE*T)
    np.testing.assert_allclose(cost,cost_true(states,u,GOAL,np.zeros(4),Q,R,terminal,PRICE,T,WRAP),
                               rtol=1e-12,atol=1e-10)
    f=forces(u)
    wrench=f@MIX.T
    assert np.isfinite(states).all() and np.isfinite(f).all() and np.all((f>=0)&(f<=MAX_MOTOR))
    wbound=MAX_MOTOR*np.sum(np.maximum(0.,MIX),axis=1)
    assert np.all(wrench[:,0]>=0) and np.all(abs(wrench)<=wbound+1e-12)
    motor_hit=(f<=.05*MAX_MOTOR)|(f>=.95*MAX_MOTOR)
    errs=[float(np.linalg.norm(e[-1,a:b])) for a,b in ((0,3),(3,6),(6,9),(9,12))]
    return dict(true_cost=cost,pos_m=errs[0],speed_m_s=errs[1],att_rad=errs[2],omega_rad_s=errs[3],
                success=bool(np.all(np.array(errs)<=[.10,.15,.15,.25])),
                min_motor_N=float(f.min()),max_motor_N=float(f.max()),min_collective_N=float(wrench[:,0].min()),
                max_collective_N=float(wrench[:,0].max()),max_abs_torque_Nm=abs(wrench[:,1:]).max(axis=0).tolist(),
                near_limit_steps=int(np.any(motor_hit,axis=1).sum()),near_limit_motor_samples=int(motor_hit.sum()),
                min_z_m=float(states[:,2].min()),violating_motor_samples=int(((f<0)|(f>MAX_MOTOR)).sum())),states,f,wrench


def save_trajectory(writer,case,method,states,fs,wrench):
    for k,s in enumerate(states):
        actuators=[*fs[k],*wrench[k]] if k<len(fs) else [""]*8
        writer.writerow([case,method,k,k*DT,*s,*actuators])


def execute(case,method,x0,rep,deps,*,capture=False):
    ddp,qb,F,jac,Q,terminal=deps
    calls, stages, passes=0,0,[]
    selected=[]
    def counted(x,q):
        nonlocal calls
        calls+=1
        return F(x,q)
    def linearize(f,x,u):
        nonlocal stages
        stages+=len(u)
        return jac(f,x,u)
    forward=ddp.forward_pass
    def inspect_forward(f,X,U,goal,uref,Q_,R_,end,w,t,ks,Ks,wrap_idx=None):
        result=forward(f,X,U,goal,uref,Q_,R_,end,w,t,ks,Ks,wrap_idx)
        selected.append((int(t),bool(result[3])))
        if capture:
            passes.append((X,U,int(t),bool(result[3])))
        return result
    solver=ddp.solve_hop if method=="HOP" else partial(qb.solve_prefix,
                                stopping={"QR_full":"off","QR_time":"time","QR_prefix":"prefix"}[method])
    row=dict(case=case,method=method,rep=rep,x0=x0.tolist())
    with patch.object(ddp,"linearize_trajectory",linearize),patch.object(ddp,"forward_pass",inspect_forward):
        wc,pc=perf_counter(),process_time()
        try:
            plan=solver(counted,x0,GOAL,np.zeros(4),Q,R,terminal,PRICE,N,HMIN,N,max_iter=PASSES-1,wrap_idx=WRAP)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
            row.update(error=repr(exc),success=False)
            plan=None
        row.update(wall_s=perf_counter()-wc,cpu_s=process_time()-pc,stage_pairs=stages,dynamics_calls=calls)
    if plan is None:
        return row,None,None
    T=int(plan["T_star"])
    audit,states,fs,wrench=audit_execution(plan["X"],plan["U"],Q,terminal,F,T)
    scan=plan.get("scanned",[N]*PASSES)
    assert len(scan)==PASSES and sum(scan)==stages
    row.update(audit,T=T,scanned=list(map(int,scan)),accepted=list(map(int,plan["T_hist"])),outer=selected)
    return row,(states,fs,wrench),passes


def certificate(path,pass_data,deps,run):
    from prefix_lqr import Stage,search
    ddp,qb,F,jac,Q,terminal=deps
    assert len(pass_data)==PASSES, "certificate needs the final attempted pass"
    out=pass_data[-1]
    X,U,horizon,accepted=out
    H=np.linalg.cholesky(Q).T; C=np.sqrt(terminal)*np.eye(12); L=np.linalg.cholesky(R).T
    stages=[]
    errs=X-GOAL
    errs[:,6:9]=(errs[:,6:9]+np.pi)%(2*np.pi)-np.pi
    AA,BB=jac(F,X,U)
    for k,(A,B) in enumerate(zip(AA,BB)):
        stages.append(Stage(A,B,F(X[k],U[k])-X[k+1]-B@U[k],H,-H@errs[k],C,-C@errs[k+1],L))
    local=search(np.zeros(12),stages,HMIN,PRICE,stopping="prefix")
    assert local.horizon==horizon and local.scanned==run["scanned"][-1]
    with path.open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["case","outer_pass","t","endpoint_cost","free_prefix_cost","future_lower_bound","incumbent",
                    "prefix_stopped_at","selected_T","outer_accepted","trajectory_T","last_accepted_outer"])
        incumbent=np.inf
        for t in range(HMIN,N+1):
            z=search(np.zeros(12),stages[:t],t,PRICE,stopping="off")
            incumbent=min(incumbent,z.cost)
            w.writerow(["demanding_ref",PASSES,t,z.cost,z.prefix_cost,z.future_lower_bound,incumbent,
                        local.scanned,local.horizon,accepted,run["T"],max((i+1 for i,(_,a) in enumerate(run["outer"]) if a),default=0)])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=HERE/"data")
    parser.add_argument("--repeats",type=int,default=3)
    args=parser.parse_args()
    if args.repeats<1: parser.error("repeats must be positive")
    sys.path[:0]=[str(args.hop.resolve()),str(HERE.parents[1]/"reproduction")]
    import ddp
    import quadrotor_benchmark as qb
    from quadrotor_derivatives import quad_jacobian
    from systems import make_quadrotor
    from utils import rollout
    model=make_quadrotor()
    plant,Q,terminal=model[0],model[4],model[6]
    def F(x,q): return plant(x,MIX@forces(q))
    def jac(f,X,U):
        a,b=[],[]
        for x,q in zip(X,U):
            A,B=quad_jacobian(x,MIX@forces(q),DT)
            a.append(A)
            b.append((B@MIX)*(MID*(1-np.tanh(q)**2)))
        return a,b
    deps=(ddp,qb,F,jac,Q,terminal)
    args.out.mkdir(parents=True,exist_ok=True)
    env={"platform":platform.platform(),"machine":platform.machine(),"python":sys.version.split()[0],
         "numpy":np.__version__,"thread_settings":{k:os.environ[k] for k in
         ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")},"jacobian_samples":32,
         "jacobian_max_abs_A_B":audit_derivatives(F,jac),"seed":2026,"repeats":args.repeats,
         "dt":DT,"motor_max_N":MAX_MOTOR,"mix":MIX.tolist()}
    (args.out/"protocol.json").write_text(json.dumps(env,indent=2)+"\n")
    cols="case method k time_s x y z vx vy vz roll pitch yaw p q r f0_N f1_N f2_N f3_N collective_N tx_Nm ty_Nm tz_Nm".split()
    reference={}
    with (args.out/"runs.jsonl").open("w") as rs,(args.out/"trajectories.csv").open("w",newline="") as ts:
        writer=csv.writer(ts);writer.writerow(cols)
        for rep in range(args.repeats):
            for ci,(case,x0) in enumerate(cases().items()):
                rshift=(rep+ci)%len(METHODS)
                for method in METHODS[rshift:]+METHODS[:rshift]:
                    row,series,_=execute(case,method,x0,rep,deps)
                    rs.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n");rs.flush()
                    if rep==0 and series is not None:
                        save_trajectory(writer,case,method,*series);ts.flush()
                        reference[case,method]=row
                print(f"rep {rep+1}, {case}: complete",flush=True)
    c="demanding_ref"
    row,series,passes=execute(c,"QR_prefix",cases()[c],0,deps,capture=True)
    if "error" not in row:
        assert row["T"]==reference[c,"QR_prefix"]["T"]
        certificate(args.out/"certificate.csv",passes,deps,row)
    # Separate unchecked-constraint source comparator: solve the tutorial's original
    # signed-wrench cost, then change the height datum by +1 m only for common plotting.
    original=ddp.solve_hop(*model[:-1],max_iter=PASSES-1,wrap_idx=model[-1])
    t=int(original["T_star"]); w=original["U"][:t]
    X=rollout(plant,model[1],w); X[:,2]+=GOAL[2]
    with (args.out/"unbounded_reference.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(cols)
        save_trajectory(writer,c,"unbounded_tutorial",X,np.linalg.solve(MIX,w.T).T,w)
    print("Complete",flush=True)


if __name__=="__main__":
    main()

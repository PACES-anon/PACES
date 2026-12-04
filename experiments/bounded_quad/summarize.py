"""Verify trajectories, objective and intermethod differences; summarize all timed runs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from bounded_quad import DT, GOAL, GRAVITY, MASS, MAX_MOTOR, METHODS, MID, MIX, PRICE, cases


def physical(x,w):
    """Independent scalar Euler update driven by the actual recorded wrench."""
    a,b,c=x[6:9]; p,q,r=x[9:]
    sa,sb,sc=np.sin([a,b,c]);ca,cb,cc=np.cos([a,b,c])
    zaxis=np.array([cc*sb*ca+sc*sa,sc*sb*ca-cc*sa,cb*ca])
    deriv=np.r_[x[3:6], w[0]/MASS*zaxis-[0,0,GRAVITY]-.05*x[3:6],
                p+np.tan(b)*(sa*q+ca*r),ca*q-sa*r,(sa*q+ca*r)/cb,
                w[1]/.02-q*r-.01*p,w[2]/.02+p*r-.01*q,w[3]/.04-.01*r]
    return x+DT*deriv


def read_series(path):
    from collections import defaultdict
    out=defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            out[row["case"],row["method"]].append(row)
    return out


def unpack(rows,cols):
    return np.array([[float(r[c]) for c in cols] for r in rows])


def scalar(df,key):
    return np.array([r[key] for r in df],dtype=float)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"data")
    args=ap.parse_args(); d=args.data
    runs=[json.loads(s) for s in (d/"runs.jsonl").read_text().splitlines()]
    protocol=json.loads((d/"protocol.json").read_text()); R=protocol["repeats"]
    indexed={(r["case"],r["method"],r["rep"]):r for r in runs}
    expected={(c,m,rep) for c in cases() for m in METHODS for rep in range(R)}
    assert len(indexed)==len(runs) and set(indexed)==expected
    series=read_series(d/"trajectories.csv")
    assert set(series)=={(c,m) for c,m in [(r["case"],r["method"]) for r in runs if r["rep"]==0 and "error" not in r]}
    states="x y z vx vy vz roll pitch yaw p q r".split()
    motors=[f"f{i}_N" for i in range(4)]
    wrench="collective_N tx_Nm ty_Nm tz_Nm".split()
    max_replay=max_cost_error=0.
    per_case=[]; diffs=[]
    for case in cases():
        ref=indexed[case,"QR_full",0]
        comparisons=[]
        for m in METHODS:
            group=[indexed[case,m,i] for i in range(R)]
            base=group[0]
            line=dict(case=case,method=m,attempts=R,solver_errors=sum("error" in r for r in group),
                      successes=sum(r.get("success",False) for r in group),
                      wall_s_median=float(np.median(scalar(group,"wall_s"))),
                      wall_s_min=min(scalar(group,"wall_s")),wall_s_max=max(scalar(group,"wall_s")),
                      cpu_s_median=float(np.median(scalar(group,"cpu_s"))))
            if "error" in base:
                per_case.append(line)
                continue
            records=series[case,m]
            X=unpack(records,states); f=unpack(records[:-1],motors); w=unpack(records[:-1],wrench)
            logical=np.linspace(0,(len(X)-1)*DT,len(X))
            np.testing.assert_allclose([float(r["time_s"]) for r in records],logical,atol=1e-12,rtol=0)
            assert len(records)==base["T"]+1
            np.testing.assert_allclose(X[0],base["x0"],atol=1e-12,rtol=0)
            np.testing.assert_allclose(w,f@MIX.T,atol=1e-12,rtol=0)
            assert np.all((f>=0)&(f<=MAX_MOTOR))
            z=X[0].copy()
            for i,control in enumerate(w):
                z=physical(z,control)
                max_replay=max(max_replay,float(np.max(abs(z-X[i+1]))))
            assert max_replay<1e-8
            error=X-GOAL
            error[:,6:9]=(error[:,6:9]+np.pi)%(2*np.pi)-np.pi
            assert np.all((f>0)&(f<MAX_MOTOR))
            latent=np.arctanh(f/MID-1.)
            J=.5*(np.sum(error[:-1]**2*np.array([5,5,5,1,1,1,20,20,10,1,1,1]))+.08*np.sum(latent**2)+300*np.sum(error[-1]**2))+PRICE*len(w)
            max_cost_error=max(max_cost_error,abs(float(J)-base["true_cost"]))
            assert max_cost_error<1e-8
            for key in ["T","true_cost","pos_m","speed_m_s","att_rad","omega_rad_s","stage_pairs",
                        "dynamics_calls","min_motor_N","max_motor_N","min_collective_N","max_collective_N",
                        "near_limit_steps","near_limit_motor_samples","min_z_m","violating_motor_samples"]:
                line[key]=base[key]
                assert all(r[key]==base[key] for r in group if "error" not in r)
            line["last_pass_K"]=base["scanned"][-1]
            if "error" not in ref:
                base_X=unpack(series[case,"QR_full"],states)
                base_f=unpack(series[case,"QR_full"][:-1],motors)
                comparisons.append(dict(method=m,T_match=base["T"]==ref["T"],
                    accepted_match=base["accepted"]==ref["accepted"],cost_abs_gap=abs(base["true_cost"]-ref["true_cost"]),
                    max_state_abs_gap=float(np.max(abs(base_X-X))) if X.shape==base_X.shape else None,
                    max_motor_abs_gap=float(np.max(abs(base_f-f))) if f.shape==base_f.shape else None))
            per_case.append(line)
        diffs.append(dict(case=case,comparisons=comparisons))
    fields=list(dict.fromkeys(key for row in per_case for key in row))
    with (d/"case_summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(per_case)
    summary={}
    for scope in ("mild","demanding","all"):
        tasks=[c for c in cases() if scope=="all" or c.startswith(scope)]
        methods={}
        for m in METHODS:
            a=[r for r in per_case if r["case"] in tasks and r["method"]==m]
            good=[r for r in a if r["solver_errors"]==0]
            stats=dict(n_cases=len(a),n_timed=sum(r["attempts"] for r in a),
                       failed_solves=sum(r["solver_errors"] for r in a),
                       successful_timed_solves=sum(r["successes"] for r in a),
                       terminal_success_cases=sum(r["successes"]==R for r in a))
            if good:
                for key in ("stage_pairs","dynamics_calls","near_limit_steps","near_limit_motor_samples","violating_motor_samples"):
                    stats[key+"_sum_one_per_case"]=int(scalar(good,key).sum())
                for tag in ("wall_s","cpu_s"):
                    stats[tag+"_median_of_case_medians"]=float(np.median(scalar(good,tag+"_median")))
            if len(good)==len(a):
                baselines=[r for r in per_case if r["case"] in tasks and r["method"]=="QR_full"]
                stats["QR_full_over_method_median_paired_wall_ratio"]=float(np.median(scalar(baselines,"wall_s_median")/scalar(a,"wall_s_median")))
            methods[m]=stats
        summary[scope]=methods
    u=list(read_series(d/"unbounded_reference.csv").values())[0]
    uf=unpack(u[:-1],motors);uw=unpack(u[:-1],wrench)
    result=dict(group_summaries=summary,comparisons_against_QR_full=diffs,independent_max_state_residual=max_replay,
                independent_max_objective_gap=max_cost_error,
                unbounded=dict(T=len(uf),min_collective=float(uw[:,0].min()),max_collective=float(uw[:,0].max()),
                    negative_collective_steps=int((uw[:,0]<0).sum()),mixed_motor_limit_violating_steps=int(np.any((uf<0)|(uf>MAX_MOTOR),axis=1).sum())))
    (d/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

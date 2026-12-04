"""Attribute unsuccessful suffix stops to bound gaps and native work on archived hard inputs."""
import argparse
from pathlib import Path

import numpy as np

from experiments.multistep_reach import flight
from experiments.multistep_reach.actuator_floor import riccati_steps
from experiments.persson_ldl import bench, problem, verify


def saturation(queue):
    motor = flight.flight
    thrust = np.asarray(queue)
    limit = motor.MAX_MOTOR
    # Deduplicate neither prices nor slots; each row is a physical winner trajectory.
    active_rotor = (thrust < 1e-4) | (thrust > limit - 1e-4)
    wrench = thrust @ motor.MIX.T
    lo = limit * np.minimum(motor.MIX, 0).sum(axis=1)
    hi = limit * np.maximum(motor.MIX, 0).sum(axis=1)
    # Axis extrema are projections of the motor box, in different physical units.
    near = np.minimum(wrench - lo, hi - wrench) <= 1e-4 * (hi - lo)
    fields = ("collective", "roll", "pitch", "yaw")
    return dict(winner_slots=len(thrust), motor_near_face_slots=int(active_rotor.any(axis=1).sum()),
                motor_near_face_components=int(active_rotor.sum()),
                **{name + "_near_extreme_slots": int(count) for name, count in zip(fields, near.sum(axis=0))})


def feasible_upper(item, feedback):
    case = item.case
    x = case.x0
    controls = []
    for remaining in range(case.cap, 0, -1):
        u = np.clip(feedback[remaining] @ x, case.umin, case.umax)
        controls.append(u)
        x = case.A @ x + case.B @ u
    return problem.recover(item,case.cap,np.array(controls))[0]


def diagnose(data, out):
    items, rows, _ = verify.load(data)
    selected = {(r["index"],r["mode"]): r for r in rows
                if r["repeat"] == 1 and items[r["index"]].platform == "rotor"
                and items[r["index"]].family == "demanding"}
    chosen = [(i,v) for i,v in enumerate(items) if (i,"full") in selected]
    if len(chosen) != 24:
        raise ValueError("Expected the 24 original hard rotor state/price inputs")
    problem.prepare([v for _,v in chosen])
    requests, curves = [], []
    for i, item in chosen:
        case = item.case
        full, legacy = (selected[i,m] for m in ("full", "strengthened"))
        if full["failed_candidates"] or legacy["failed_candidates"] or legacy["qps"]!=case.cap-case.first+1:
            raise ValueError("Previous demanding sweep differed from the reported full scan")
        candidates = full["candidates"]
        costs = np.asarray([q["J"] for q in candidates])
        iterations = np.asarray([q["iterations"] for q in candidates])
        domain = np.arange(case.first, case.cap+1)
        winner = full["T"]
        if winner!=int(domain[np.argmin(costs)]):
            raise ValueError("Invalid exhaustive winner")
        maps = problem.MODELS[item.key][1]
        actuator = maps.lower(case,*flight.envelope(case))[case.first:]
        cheap = problem.prefix(item,"paces")
        prior = problem.prefix(item,"strengthened")
        upper = feasible_upper(item,{j:k for j,(_,k) in enumerate(riccati_steps(case),start=1)})
        individual_rejected = actuator > upper + bench.GUARD*max(1.,abs(upper))
        if np.any(costs[individual_rejected] < upper):
            raise ValueError("A purported rejection beat its feasible upper bound")
        record = dict(label=item.label, price=case.price,T=winner,J=full["J"],
                      cap_cost_margin=float(costs[-1]-full["J"]),
                      final_floor_shortfall=float(full["J"]-prior.lower(case.cap-1)),
                      maximum_suffix_qps=case.cap-winner,total_iterations=int(iterations.sum()),
                      maximum_suffix_iterations=int(iterations[domain>winner].sum()),
                      feasible_cap_incumbent=upper,individual_rejections=int(individual_rejected.sum()),
                      iterations_on_individually_rejected=int(iterations[individual_rejected].sum()),
                      **saturation(full["queue"]))
        for j,t in enumerate(domain):
            if t==case.cap:
                continue
            incumbent = float(np.min(costs[:j+1]))
            h = domain[j+1:]
            future = costs[j+1:]
            model = actuator[j+1:]
            lower = prior.lower(t)
            if lower!=legacy["suffix_bounds"][str(t)]:
                raise ValueError("Recomputed stopping bound differs from measured bound")
            # Lower bounds are for independent horizons. Use the same downward
            # roundoff allowance before deciding which named horizons block a stop.
            px = cheap.lower(t)
            by_horizon = np.maximum(px,model - 1e-10*np.maximum(1.,np.abs(model)))
            blockers = h[by_horizon<=incumbent+bench.GUARD*max(1.,abs(incumbent))]
            if len(blockers)==0:
                raise ValueError("An archived unpruned suffix has no blocking candidate")
            curves.append(dict(label=item.label,at_t=int(t),candidate_cost=float(costs[j]),
                native_iterations=int(iterations[j]),winner=winner,incumbent=incumbent,
                free_prefix_floor=px,strengthened_suffix_floor=lower,exhaustive_suffix_min=float(future.min()),
                suffix_minimizing_horizon=int(h[np.argmin(future)]),weakest_actuator_horizon=int(h[np.argmin(model)]),
                blocking_horizons=len(blockers),first_blocker=int(blockers[0]),last_blocker=int(blockers[-1])))
            if t==winner:
                record.update(blockers_at_winner=len(blockers),first_blocker_at_winner=int(blockers[0]),
                              last_blocker_at_winner=int(blockers[-1]),floor_shortfall_at_winner=incumbent-lower,
                              true_suffix_margin_at_winner=float(future.min()-incumbent))
        requests.append(record)
    out.mkdir(parents=True,exist_ok=True)
    verify.write_csv(out/"diagnosis.csv",requests)
    verify.write_csv(out/"suffix_diagnosis.csv",curves)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("experiments/persson_ldl/data"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    diagnose(args.data,args.out)

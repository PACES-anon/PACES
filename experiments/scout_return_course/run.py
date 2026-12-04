"""Execute a closed Scout Mini return course with full and prefix horizon selection."""
import argparse
import csv
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.scout_mujoco import planner
from experiments.scout_mujoco.plant import Plant
from reproduction.prefix_lqr import Stage, recover_trajectory, search

# Physical course coordinates, in metres. The final knot closes a periodic C2 spline.
WAYPOINTS = np.array([
    [-3.65, 0.00], [-2.55, 1.10], [-1.55, 1.80], [-0.72, 1.60],
    [0.15, 0.56], [1.00, 0.12], [1.83, 0.51], [2.75, 1.53], [3.60, 1.83],
    [4.24, 1.50], [4.50, 0.80], [4.23, 0.15], [3.47, -0.31],
    [2.1, -1.12], [0.25, -1.81], [-1.63, -1.87], [-3.27, -1.49],
    [-4.02, -0.97], [-4.06, -0.47], [-3.65, 0.00],
])
DT = planner.DT
CAP, MINIMUM = 60, 6
TIME_PRICE = .0008
SETTLE_S = 4.
SPEED = .58
ACCELERATION = .22
H = np.diag(np.sqrt([8., 8., 2.5, .10, .10]))
C = np.diag(np.sqrt([210., 210., 38., 2., 2.]))
LR = np.eye(2) * np.sqrt(.035)
ZERO = np.zeros(5)
WHEEL_NAMES = ("front_left", "rear_left", "front_right", "rear_right")


def build_reference():
    knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(WAYPOINTS, axis=0), axis=1))]
    spline = CubicSpline(knots, WAYPOINTS, bc_type="periodic", axis=0)
    dense = np.linspace(0, knots[-1], 8193)
    positions = spline(dense)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
    d, dd = spline(dense, 1), spline(dense, 2)
    curvature = np.abs(d[:, 0]*dd[:, 1] - d[:, 1]*dd[:, 0]) / np.linalg.norm(d, axis=1)**3
    # Reduce speed in tight turns and use a finite-acceleration launch and stop.
    speed = np.minimum(SPEED/(1 + .60*curvature),
                       np.sqrt(2*ACCELERATION*np.minimum(s, s[-1]-s)))
    times = np.r_[0., np.cumsum(2*np.diff(s)/(speed[:-1] + speed[1:]))]
    lap = int(np.ceil(times[-1]/DT))
    length = lap + int(round(SETTLE_S/DT)) + CAP + 2
    tt = np.arange(length)*DT
    ti = np.minimum(tt/(lap*DT)*times[-1], times[-1])
    progress = np.interp(ti, times, dense)
    xy = spline(progress)
    tangent = spline(progress, 1)
    yaw = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    vel = np.interp(ti, times, speed) * times[-1]/(lap*DT)
    omega = np.gradient(yaw, DT)
    omega[0] = 0
    omega[lap:] = 0
    wheels = np.column_stack((vel - .5*planner.TRACK*omega, vel + .5*planner.TRACK*omega))
    rim_targets = (wheels[1:] - planner.RETENTION*wheels[:-1])/(1-planner.RETENTION)
    assert np.abs(rim_targets).max() < planner.SPEED_CAP, np.abs(rim_targets).max()
    raw = np.arctanh(rim_targets/planner.SPEED_CAP)
    return np.column_stack((xy, yaw, wheels)), raw, lap


def tracking_error(observation, reference):
    error = observation - reference
    error[2] = np.arctan2(np.sin(error[2]), np.cos(error[2]))
    return error


def local_models(states, commands, k):
    for j in range(k, k + CAP):
        x, u = states[j], commands[j]
        a, b = planner.jacobian(planner.predict, x, u)
        residual = planner.predict(x, u) - states[j+1]
        yield Stage(a, b, residual, H, ZERO, C, ZERO, LR)


def solve(observation, states, commands, k, method):
    error = tracking_error(observation, states[k])
    stages = []

    def record_stage():
        for stage in local_models(states, commands, k):
            stages.append(stage)
            yield stage

    stopping = "prefix" if method == "prefix" else "off"
    result = search(error, record_stage(), MINIMUM, TIME_PRICE, stopping=stopping)
    assert len(stages) == result.scanned
    _, corrections = recover_trajectory(error, stages[:result.horizon])
    return result, planner.commands(commands[k] + corrections[0])


def audit_local_costs(poses, queries, states, commands, k):
    """Evaluate every candidate with backward gains and forward rollout on one observation."""
    p = poses[2*k]
    obs = np.array([p[q] for q in ("x", "y", "yaw", "left_m_s", "right_m_s")])
    error = tracking_error(obs, states[k])
    stages = list(local_models(states, commands, k))
    curve = []
    incumbent = np.inf
    for t in range(MINIMUM, CAP+1):
        prefix = stages[:t]
        full = search(error, prefix, t, TIME_PRICE, stopping="off")
        x, u = recover_trajectory(error, prefix)
        physical_cost = (t*TIME_PRICE + .5*(np.sum((x[:-1] @ H.T)**2)
                          + np.sum((u @ LR.T)**2) + np.sum((C @ x[-1])**2)))
        np.testing.assert_allclose(physical_cost, full.cost, atol=1e-10, rtol=1e-10)
        incumbent = min(incumbent, full.cost)
        curve.append(dict(release_s=k*DT, steps=t, candidate_cost=full.cost,
                          rollout_cost=physical_cost, incumbent=incumbent,
                          future_lower_bound=full.future_lower_bound))
    chosen = min(curve, key=lambda v: v["rollout_cost"])["steps"]
    solved = queries[k]
    assert chosen == solved["selected_T"]
    np.testing.assert_allclose(curve[chosen-MINIMUM]["rollout_cost"], solved["cost"], atol=1e-10)
    if solved["scanned"] < CAP:
        stop = curve[solved["scanned"]-MINIMUM]
        assert stop["future_lower_bound"] >= stop["incumbent"]
    return curve


def write_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_controller(model, method, states, raw, lap, *, solve_step=solve):
    robot = Plant(model)
    expected = json.loads((ROOT/"experiments/scout_mujoco/model/reference_manifest.json").read_text())
    if robot.manifest != expected:
        raise ValueError("Rebuild the pinned Scout Mini MJCF with the repository model converter")
    ratio = DT/(2*robot.dt)
    assert np.isclose(ratio, round(ratio))
    ticks = int(round(ratio))
    robot.reset(*states[0, :3])
    wheel_dofs = [robot.model.joint(name+"_wheel").qposadr[0] for name in WHEEL_NAMES]
    poses, queries = [], []

    def record(k, fraction):
        observed = robot.observe()
        reference = (1-fraction)*states[k] + fraction*states[k+1]
        rotation = robot.data.xmat[robot.base].reshape(3,3)
        pose = dict(time_s=(k+fraction)*DT, x=observed[0], y=observed[1], yaw=observed[2],
                    z=robot.data.xpos[robot.base,2], roll=np.arctan2(rotation[2,1],rotation[2,2]),
                    pitch=np.arcsin(-np.clip(rotation[2,0],-1,1)),
                    speed_m_s=robot.body_speed(), yaw_rate_rad_s=robot.body_yaw_rate(),
                    left_m_s=observed[3], right_m_s=observed[4], ref_x=reference[0],
                    ref_y=reference[1], ref_yaw=reference[2])
        pose.update({name+"_wheel_rad": robot.data.qpos[addr] for name, addr in zip(WHEEL_NAMES,wheel_dofs)})
        poses.append(pose)

    record(0, 0)
    for k in range(lap + int(round(SETTLE_S/DT))):
        observed = robot.observe()
        result, targets = solve_step(observed, states, raw, k, method)
        queries.append(dict(time_s=k*DT, selected_T=result.horizon, scanned=result.scanned,
                            cost=result.cost,left_command_m_s=targets[0],right_command_m_s=targets[1]))
        for fraction in (.5,1.):
            robot.step(targets,ticks)
            record(k, fraction)
    return poses, queries, robot.manifest


def metrics(poses, queries, lap):
    def vector(rows, name):
        return np.asarray([r[name] for r in rows])
    xy = np.column_stack([vector(poses, q) for q in ('x','y')])
    refxy = np.column_stack([vector(poses, q) for q in ('ref_x','ref_y')])
    error = np.linalg.norm(xy-refxy,axis=1)
    end=poses[-1]
    yaw_delta = end['yaw'] - poses[0]['yaw']
    yaw_error = float(abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))))
    settled = (error[-1] <= .12 and yaw_error <= .15
               and end["speed_m_s"] <= .15 and abs(end["yaw_rate_rad_s"]) <= .15)
    return dict(releases=len(queries),pose_knots=len(poses),lap_time_s=round(lap*DT,6),
                total_time_s=end['time_s'],path_length_m=float(np.sum(np.linalg.norm(np.diff(xy,axis=0),axis=1))),
                rms_tracking_error_m=float(np.sqrt(np.mean(error**2))),
                max_tracking_error_m=float(np.max(error)),lap_end_error_m=float(error[lap*2]),
                final_position_error_m=float(error[-1]), final_heading_error_rad=yaw_error, docked=bool(settled),
                final_speed_m_s=end['speed_m_s'],final_abs_yaw_rate_rad_s=abs(end['yaw_rate_rad_s']),
                peak_speed_m_s=float(vector(poses,'speed_m_s').max()),
                max_abs_command_m_s=float(max(np.abs(vector(queries,name)).max() for name in ('left_command_m_s','right_command_m_s'))),
                far_turn_time_s=poses[int(np.argmax(xy[:,0]))]['time_s'],
                far_turn_speed_m_s=poses[int(np.argmax(xy[:,0]))]['speed_m_s'],
                total_stage_jacobians=int(vector(queries,'scanned').sum()),
                selected_T_range=[int(vector(queries,'selected_T').min()),int(vector(queries,'selected_T').max())])


def replay_commands(model, initial, poses, queries):
    """Re-execute the recorded wheel targets with a fresh contact plant, without a planner."""
    robot = Plant(model)
    robot.reset(*initial[:3])
    ticks = int(round(DT/(2*robot.dt)))
    largest = 0.
    for i, query in enumerate(queries):
        targets = [query["left_command_m_s"], query["right_command_m_s"]]
        for half in (1,2):
            robot.step(targets,ticks)
            expected = poses[2*i+half]
            observed = robot.observe()
            predicted = np.array([expected[k] for k in ("x","y","yaw","left_m_s","right_m_s")])
            residual = observed - predicted
            residual[2] = np.arctan2(np.sin(residual[2]), np.cos(residual[2]))
            difference = np.linalg.norm(residual, ord=np.inf)
            largest = max(largest,float(difference))
    if largest > 1e-9:
        raise ValueError(f"Recorded command replay diverged by {largest}")
    return largest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    states, raw, lap=build_reference()
    store,results={},{}
    for method in ('prefix','full'):
        poses,queries,manifest=run_controller(args.model,method,states,raw,lap)
        results[method] = metrics(poses,queries,lap)
        store[method] = poses,queries
        write_csv(args.out/(method+'.csv'),poses)
        write_csv(args.out/(method+'_queries.csv'),queries)
        print(method, results[method],flush=True)
    assert len(store["prefix"][0]) == len(store["full"][0])
    assert len(store["prefix"][1]) == len(store["full"][1])
    for first,second in zip(*[store[m][0] for m in ('prefix','full')]):
        np.testing.assert_allclose(list(first.values()),list(second.values()),rtol=0,atol=1e-9)
    horizons=0
    for first,second in zip(*[store[m][1] for m in ('prefix','full')]):
        assert first['selected_T']==second['selected_T']
        horizons+=1
        np.testing.assert_allclose([first[k] for k in ('cost','left_command_m_s','right_command_m_s')],
                                   [second[k] for k in ('cost','left_command_m_s','right_command_m_s')],rtol=0,atol=1e-9)
    audit_k = lap // 2
    curve = audit_local_costs(*store['prefix'], states, raw, audit_k)
    write_csv(args.out/'certificate.csv', curve)
    selected = store['prefix'][1][audit_k]
    replay_error = replay_commands(args.model, states[0], *store["prefix"])
    summary=dict(mujoco_version=mujoco.__version__,model_sha256=manifest['xml_sha256'],
                 model_source_commit=manifest['commit'], replay_max_state_component_error=replay_error,
                 audit_release_s=round(audit_k*DT,8),
                 audit_selected_T=selected['selected_T'], audit_scanned=selected['scanned'],
                 sample_s=DT/2,release_s=DT,horizon_cap=CAP,horizon_min=MINIMUM,time_price=TIME_PRICE,
                 cost_state_diagonals=np.diag(H**2).tolist(),cost_terminal_diagonals=np.diag(C**2).tolist(),
                 cost_input_diagonals=np.diag(LR**2).tolist(),settling_s=SETTLE_S,matched_horizons=horizons,results=results)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()

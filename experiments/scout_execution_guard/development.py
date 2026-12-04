"""Reproduce the disclosed engineering comparisons; never formal timing claims.

Examples:
  python -m experiments.scout_execution_guard.development steps --candidates headroom --model MODEL --out RESULT.json
  python -m experiments.scout_execution_guard.development steps --candidates hold --model MODEL --out RESULT.json
  python -m experiments.scout_execution_guard.development tasks --model MODEL --out RESULT.json

The populations and imposed miss schedule are fixed. This module does not load
retained test starts to choose controller parameters. Result files are exclusive
creates, so an existing development record cannot be silently overwritten.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from experiments.scout_execution_reuse.actuator import ReusedJacobianGovernor
from experiments.scout_execution_reuse.development_evidence.prototype import reset, target
from experiments.scout_mujoco.plant import Plant
from experiments.scout_actuation.run import episode
from experiments.scout_fixed_mpc import design
from experiments.scout_fixed_mpc.backend import Controller, make_template
from .actuator import GuardedWheelGovernor
from .plant import Probe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POLICIES = ('fixed_005', 'analytic')
PROFILES = ('immediate', 'fixed_2p1ms')


def governor(robot, policy, hold_steps=1):
    return GuardedWheelGovernor(robot, hold_steps=hold_steps,
        reference_speed_reserve=None if policy == 'analytic' else .05)


def work_statistics(cpu, wall, work):
    return dict(cpu_mean_ms=float(np.mean(cpu)), cpu_p95_ms=float(np.percentile(cpu, 95)),
        cpu_max_ms=float(max(cpu)), wall_p95_ms=float(np.percentile(wall, 95)),
        mean_shadow_steps=float(np.mean(work)), p95_shadow_steps=float(np.percentile(work, 95)),
        max_shadow_steps=int(max(work)))


def steps(model, candidate_set):
    robot = Plant(model)
    methods = ('reuse', 'guard1', 'guard3') if candidate_set == 'hold' else ('guard1', 'analytic')
    rows = []
    for profile in PROFILES:
        for speed in (0., .2, .4):
            for side in (-1, 1):
                for method in methods:
                    reset(robot, speed)
                    g = (ReusedJacobianGovernor(robot) if method == 'reuse' else
                         governor(robot, 'analytic' if method == 'analytic' else 'fixed_005',
                                  3 if method == 'guard3' else 1))
                    count = Counter()
                    wall, cpu, work = [], [], []
                    violation_max = pred_error = 0.
                    trace = hashlib.sha256()
                    skip_next = False
                    first = None
                    for tick in range(2500):
                        before = robot.data.qvel[robot._wheels].copy()*robot.radius
                        hold, skip_next, result = skip_next, False, None
                        if hold:
                            count['debt_skipped'] += 1
                        else:
                            result = g.command(robot, target(tick, speed, side))
                            wall.append(result.wall_seconds*1000)
                            cpu.append(result.cpu_seconds*1000)
                            work.append(result.prediction_steps)
                            count['calls'] += 1
                            count['inverse_infeasible'] += int(not result.feasible)
                            count['inverse_unconverged'] += int(not result.converged)
                            d = g.last_diagnostics
                            for key in ('guard_rejected', 'restoration_attempted', 'restoration_succeeded', 'guard_exhausted'):
                                count[key] += int(d.get(key, False))
                            count['guard_hold'] += int(not d.get('final_accepted', True))
                            if profile == 'fixed_2p1ms' and tick % 100 == 49:
                                hold, skip_next = True, True
                                count['injected_overrun'] += 1
                        command = (robot.data.ctrl[robot._drives].copy()*robot.radius if hold else result.motor_targets_mps)
                        robot.data.ctrl[robot._drives] = command/robot.radius
                        mujoco.mj_step(robot.model, robot.data)
                        mujoco.mj_forward(robot.model, robot.data)
                        after = robot.data.qvel[robot._wheels].copy()*robot.radius
                        acceleration = float(np.max(abs(after-before)))/robot.dt
                        excess = max(0., acceleration-1., float(np.max(abs(after)))-.75,
                                     float(np.max(abs(command)))-.75)
                        violation_max = max(violation_max, excess)
                        if excess:
                            count['violation_ticks'] += 1
                            count['held_violation_ticks' if hold else 'updated_violation_ticks'] += 1
                            if first is None:
                                first = dict(tick=tick, held=hold, acceleration=acceleration, diagnostics=g.last_diagnostics)
                        if result is not None and not hold:
                            pred_error = max(pred_error, float(np.max(abs(after-result.predicted_wheel_speeds_mps))))
                        trace.update(np.r_[command, after].astype('<f8').tobytes())
                    row = dict(profile=profile, speed=speed, side=side, method=method,
                        reference_speed_reserve=g.reference_speed_reserve,
                        reference_reserve_policy=getattr(g, 'reference_reserve_policy', 'fixed_explicit'),
                        counts=dict(count), maximum_physical_excess=violation_max, first_violation=first,
                        maximum_applied_prediction_error=pred_error, **work_statistics(cpu, wall, work),
                        physical_trace_sha256=trace.hexdigest(), final_qpos=robot.data.qpos.tolist(),
                        final_qvel=robot.data.qvel.tolist())
                    rows.append(row)
                    print(json.dumps(dict(profile=profile, speed=speed, side=side, method=method,
                                          counts=dict(count))), flush=True)
    return rows


class EngineeringProbe(Probe):
    """Apply all service results immediately except the specified imposed misses."""
    def __init__(self, model, policy, profile):
        super().__init__(model)
        self.policy, self.profile = policy, profile
        self.governor = governor(self.robot, policy)

    def reset(self, case):
        super().reset(case)
        self.forced_skip = False
        self.measured_work, self.measured_cpu, self.measured_wall = [], [], []
        self.forced_misses = 0

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        if self.forced_skip:
            self.forced_skip = False
            return super().control(reference, interface, recorded_ns=None, skip=True)
        command, elapsed, result = super().control(reference, interface, recorded_ns=None, skip=False)
        self.measured_work.append(result.prediction_steps)
        self.measured_cpu.append(result.cpu_seconds*1000)
        self.measured_wall.append(result.wall_seconds*1000)
        if self.profile == 'fixed_2p1ms' and self.tick % 100 == 49:
            self.forced_skip = True
            self.forced_misses += 1
            self.control_overruns += 1
            return self.robot.data.ctrl[self.robot._drives].copy()*self.robot.radius, 2_100_000, None
        return command, elapsed, result


def tasks(model):
    frozen = design.load_design(ROOT/'experiments/scout_fixed_mpc/inputs.json')
    cases = design.cases(frozen, 'development')
    template = make_template()
    controller = Controller(template, 'fixed', 12)
    rows = []
    for profile in PROFILES:
        probes = {policy: EngineeringProbe(model, policy, profile) for policy in POLICIES}
        for index, case in enumerate(cases):
            for policy in POLICIES if index % 2 == 0 else POLICIES[::-1]:
                probe = probes[policy]
                job = dict(case_id=case['case_id'], method='fixed', horizon=12, budget_ms=0,
                           order='primary', interface='feedback', phase='development')
                measured = episode(probe, controller, template, case, job)
                row = {key: measured[key] for key in ('case_id', 'success', 'ending', 'execution_cost',
                    'restricted_settle_s', 'violation_ticks', 'max_individual_wheel_speed_excess',
                    'max_individual_wheel_acceleration_excess', 'inverse_infeasible', 'inverse_unconverged',
                    'guard_counts', 'physics_trace_sha256', 'applied_trace_sha256', 'final_qpos', 'final_qvel')}
                row.update(policy=policy, profile=profile,
                    reference_speed_reserve=probe.governor.reference_speed_reserve,
                    reference_reserve_policy=probe.governor.reference_reserve_policy,
                    forced_misses=probe.forced_misses, skipped=probe.control_skipped,
                    control_calls=len(probe.measured_work),
                    **work_statistics(probe.measured_cpu, probe.measured_wall, probe.measured_work))
                rows.append(row)
                print(json.dumps({key: row[key] for key in ('case_id', 'policy', 'profile', 'success',
                    'restricted_settle_s', 'execution_cost', 'violation_ticks')}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=('steps', 'tasks'))
    parser.add_argument('--candidates', choices=('headroom', 'hold'), default='headroom')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = steps(args.model, args.candidates) if args.suite == 'steps' else tasks(args.model)
    result = dict(schema=1, scope='Original six step/turn/stop inputs or original 24 development starts only; engineering mechanism comparisons, never formal real-time performance',
        profile='Immediate high-level delivery; fixed_2p1ms discards feedback at tick49 mod100 and skips tick50; other results apply immediately regardless of local measured service duration',
        suite=args.suite, candidate_set=args.candidates if args.suite == 'steps' else 'headroom',
        acceleration_reserve=.005, inverse_tolerance=1e-7, fixed_horizon=12,
        model_path=str(args.model), model_sha256=hashlib.sha256((args.model/'model.xml' if args.model.is_dir() else args.model).read_bytes()).hexdigest(),
        runtime=dict(platform=platform.platform(), mujoco=mujoco.__version__, numpy=np.__version__),
        source_sha256=hashlib.sha256((HERE/'actuator.py').read_bytes()).hexdigest(), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()

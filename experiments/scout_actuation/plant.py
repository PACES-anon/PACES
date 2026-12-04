"""Unmodified physical plant, continuous plan references and sampled diagnostics."""
import math
import time

import mujoco
import numpy as np

from experiments.scout_fixed_mpc.plant import Probe as OriginalProbe, LIMITS
from experiments.scout_mujoco import planner
from .actuator import SampledWheelGovernor


TICK_NS = 2_000_000


class Reference:
    """Recover the QP's wheel-state knots, not its step servo approximation."""
    def __init__(self, queue, wheels, source_tick):
        self.queue = np.asarray(queue, dtype=float)
        self.source_tick = int(source_tick)
        states = [np.asarray(wheels, dtype=float)]
        gain = planner.DT / (1. - planner.RETENTION)
        for command in self.queue:
            states.append(states[-1] + planner.DT * (command-states[-1])/gain)
        self.states = np.asarray(states)

    @classmethod
    def initial(cls, case):
        return cls([case['wheel_speeds_mps']]*2, case['wheel_speeds_mps'], 0)

    def command(self, tick, interface):
        age = tick-self.source_tick
        index, offset = divmod(age, 50)
        if age < 0:
            raise ValueError('A future plan cannot execute')
        if index >= len(self.queue):
            return np.zeros(2)
        if interface == 'step':
            return self.queue[index].copy()
        # Desired state at the END of this physical tick. Interpolation is
        # anchored at plan release, including a delayed installation.
        return self.states[index] + ((offset+1)/50.)*(self.states[index+1]-self.states[index])


class Probe(OriginalProbe):
    def __init__(self, model):
        super().__init__(model)
        self.governor = SampledWheelGovernor(self.robot)

    def reset(self, case):
        super().reset(case)
        self.governor.reset(self.robot)
        self.motor_speed_excess = self.motor_accel_excess = 0.
        self.counts = {k: 0 for k in ('side_speed','side_acceleration','motor_speed','motor_acceleration')}
        self.first_bad_ticks = {k: None for k in self.counts}
        self.control_wall_ns, self.control_cpu_ns = [], []
        self.control_overruns = self.control_skipped = 0
        self.inverse_infeasible = self.inverse_unconverged = self.prediction_steps = 0
        self.max_prediction_error = 0.

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        """Return a command and its service time; physics is timed separately.

        Timers include reference evaluation and inverse dynamics. A replay uses
        archived timers only for delivery decisions; it still recomputes every
        motor command from the full physical state.
        """
        r = self.robot
        if skip:
            self.control_skipped += 1
            self.control_wall_ns.append(0)
            self.control_cpu_ns.append(0)
            return r.data.ctrl[r._drives].copy()*r.radius, 0, None
        wall, cpu = time.perf_counter_ns(), time.process_time_ns()
        target = reference.command(self.tick, interface)
        result = None
        if interface == 'step':
            command = np.repeat(target, 2)
        elif interface == 'feedback':
            result = self.governor.command(r, target, desired_next_mps=target)
            command = result.motor_targets_mps
        else:
            raise ValueError('Unknown execution interface')
        elapsed = time.perf_counter_ns()-wall
        cpu_elapsed = time.process_time_ns()-cpu
        if recorded_ns is not None:
            elapsed, cpu_elapsed = recorded_ns
        self.control_wall_ns.append(int(elapsed))
        self.control_cpu_ns.append(int(cpu_elapsed))
        if result is not None:
            self.prediction_steps += result.prediction_steps
            self.inverse_infeasible += int(not result.feasible)
            self.inverse_unconverged += int(not result.converged)
        return command, elapsed, result

    def physical_step(self, command, prediction=None):
        r = self.robot
        command = np.asarray(command, dtype=float)
        if command.shape != (4,) or not np.isfinite(command).all():
            raise FloatingPointError('Invalid four-wheel command')
        before = self.observe()
        wheels = r.data.qvel[r._wheels].copy()*r.radius
        # The old input cost is exactly recovered for repeated side commands.
        # Mean squared wheel targets preserve differential correction effort.
        side_command = command.reshape(2,2).mean(axis=1)
        input_extra = .5*.035*(.5*float(command@command)-float(side_command@side_command))
        self.cost += self.dt*(self.stage_cost(before, side_command)+input_extra)
        self.command_excess = max(self.command_excess, float(np.max(np.abs(command)))-.75)
        self.command_trace.update(np.asarray(command, dtype='<f8').tobytes())
        r.data.ctrl[r._drives] = command/r.radius
        mujoco.mj_step(r.model, r.data)
        mujoco.mj_forward(r.model, r.data)
        self.tick += 1
        if not math.isclose(r.data.time, self.tick*self.dt, rel_tol=0, abs_tol=1e-9):
            raise FloatingPointError('Physics clock diverged')
        after = self._sample()
        new_wheels = r.data.qvel[r._wheels].copy()*r.radius
        side_speed = float(np.max(np.abs(after[3:])))
        side_accel = float(np.max(np.abs(after[3:]-before[3:])))/self.dt
        motor_speed = float(np.max(np.abs(new_wheels)))
        motor_accel = float(np.max(np.abs(new_wheels-wheels)))/self.dt
        self.accel_excess = max(self.accel_excess, side_accel-1.)
        self.motor_speed_excess = max(self.motor_speed_excess, motor_speed-.75)
        self.motor_accel_excess = max(self.motor_accel_excess, motor_accel-1.)
        for key, value, bound in zip(self.counts, (side_speed,side_accel,motor_speed,motor_accel),(.75,1.,.75,1.)):
            if value > bound:
                self.counts[key] += 1
                if self.first_bad_ticks[key] is None:
                    self.first_bad_ticks[key] = self.tick
        if prediction is not None:
            self.max_prediction_error = max(self.max_prediction_error,
                float(np.max(np.abs(new_wheels-prediction.predicted_wheel_speeds_mps))))

    def result(self, planning_ok=True):
        return super().result(planning_ok) | dict(
            max_individual_wheel_speed_excess=max(0.,self.motor_speed_excess),
            max_individual_wheel_acceleration_excess=max(0.,self.motor_accel_excess),
            violation_ticks=self.counts.copy(), first_violation_ticks=self.first_bad_ticks.copy(),
            control_overruns=self.control_overruns, control_skipped=self.control_skipped,
            inverse_infeasible=self.inverse_infeasible, inverse_unconverged=self.inverse_unconverged,
            prediction_steps=self.prediction_steps, maximum_one_step_prediction_error=self.max_prediction_error)

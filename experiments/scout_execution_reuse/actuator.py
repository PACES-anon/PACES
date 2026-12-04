"""Validated cross-tick Jacobian reuse for the shared Scout wheel governor.

The original QP, bounds, plant, numerical inverse tolerance and termination
limit remain unchanged. Only the inverse's initial command/derivative guesses
change. Every trial command receives a full copied-state physical prediction.
The cache is controller state: identical-state replay must include its history.
"""
from time import perf_counter, process_time

import mujoco
import numpy as np

from experiments.scout_actuation.actuator import SampledWheelGovernor, ActuationResult


PARAMETERS = ('speed_limit','acceleration_limit','reference_speed_reserve',
              'acceleration_reserve','residual_tolerance','finite_difference','maximum_iterations')


class ReusedJacobianGovernor(SampledWheelGovernor):
    """Use approximate derivatives as guesses, never as safety predictions.

    A rank-one secant update follows an accepted strongly contracting step.
    Weak contraction or an exhausted line search discards the derivative; the
    next Newton iteration rebuilds all four columns from the current state.
    Failure to meet the original residual tolerance remains explicit. Failed
    or predicted-infeasible inverses discard the cross-tick derivative cache.
    """
    def reset(self, robot):
        super().reset(robot)
        self._jacobian = None
        self._previous_wheels = None
        self.last_diagnostics = {}

    def cache_state(self):
        """Copy all state needed in addition to the complete physical state."""
        return dict(jacobian=None if self._jacobian is None else self._jacobian.copy(),
                    previous_wheels=None if self._previous_wheels is None else self._previous_wheels.copy())

    def restore_cache_state(self, state):
        if set(state) != {'jacobian','previous_wheels'}:
            raise ValueError('Incomplete or unknown governor cache fields')
        recovered = {}
        for key,shape in (('jacobian',(4,4)),('previous_wheels',(4,))):
            value = state[key]
            if value is not None:
                value = np.asarray(value,dtype=float)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError('Invalid governor cache '+key)
                value = value.copy()
            recovered[key] = value
        self._jacobian = recovered['jacobian']
        self._previous_wheels = recovered['previous_wheels']
        self.last_diagnostics = {}

    def clone_for(self, robot):
        """Independent same-history governor for an independently copied plant."""
        clone = type(self)(robot,**{key:getattr(self,key) for key in PARAMETERS})
        clone.restore_cache_state(self.cache_state())
        return clone

    def work_bound(self):
        """Structural bound, not a CPU/wall deadline guarantee."""
        return dict(newton_iterations=self.maximum_iterations,
                    shadow_steps=1+9*self.maximum_iterations,
                    full_jacobian_rebuilds=self.maximum_iterations,
                    line_search_predictions=5*self.maximum_iterations)

    def command(self, robot, target_mps, *, desired_next_mps=None):
        wall_start,cpu_start = perf_counter(),process_time()
        if robot.model is not self._model:
            raise ValueError('reset before changing model')
        reference = np.clip(self._four(target_mps),-self.speed_limit,self.speed_limit)
        current = robot.data.qvel[robot._wheels].copy()*robot.radius
        max_delta = (self.acceleration_limit-self.acceleration_reserve)*robot.dt
        requested = reference if desired_next_mps is None else self._four(desired_next_mps)
        requested = np.clip(requested,-self.speed_limit+self.reference_speed_reserve,
                            self.speed_limit-self.reference_speed_reserve)
        desired = np.clip(current+np.clip(requested-current,-max_delta,max_delta),
                          -self.speed_limit+1e-7,self.speed_limit-1e-7)
        calls = refreshes = backtracks = 0
        cached = self._jacobian is not None

        def predict(target):
            nonlocal calls
            mujoco.mj_copyData(self._shadow,robot.model,robot.data)
            self._shadow.ctrl[robot._drives] = target/robot.radius
            mujoco.mj_step(robot.model,self._shadow)
            calls += 1
            return self._shadow.qvel[robot._wheels].copy()*robot.radius

        # Use the LIVE applied command, not a discarded previous proposal.
        # The measured speed change transports only the numerical initial guess.
        if self._previous_wheels is not None:
            command = robot.data.ctrl[robot._drives]*robot.radius+(current-self._previous_wheels)
        else:
            command = current.copy()
        command = np.clip(command,-self.speed_limit,self.speed_limit)
        predicted = predict(command)
        jacobian = None if self._jacobian is None else self._jacobian.copy()
        iterations = 0
        stopped_for_stagnation = False
        for iterations in range(1,self.maximum_iterations+1):
            residual = desired-predicted
            if np.max(np.abs(residual)) <= self.residual_tolerance:
                break
            rebuilt_here = jacobian is None
            if rebuilt_here:
                jacobian = np.column_stack([
                    (predict(command+self.finite_difference*self._eye[i])-predicted)
                    /self.finite_difference for i in range(4)])
                refreshes += 1
            delta = np.linalg.lstsq(jacobian,residual,rcond=1e-5)[0]
            delta = np.clip(delta,-.03,.03)
            old_error = float(residual@residual)
            for line,alpha in enumerate((1.,.5,.25,.125,.0625)):
                candidate = np.clip(command+alpha*delta,-self.speed_limit,self.speed_limit)
                candidate_prediction = predict(candidate)
                candidate_residual = desired-candidate_prediction
                new_error = float(candidate_residual@candidate_residual)
                if new_error < old_error:
                    displacement = candidate-command
                    change = candidate_prediction-predicted
                    denom = float(displacement@displacement)
                    if new_error > .25*old_error:
                        jacobian = None
                    elif denom > 1e-20:
                        jacobian += np.outer(change-jacobian@displacement,displacement)/denom
                    command,predicted = candidate,candidate_prediction
                    backtracks += line
                    break
            else:
                backtracks += 5
                jacobian = None
                # A stale or secant derivative gets a fresh same-state retry.
                # Repeating an already fresh failed line search cannot create
                # descent without changing this deterministic local problem.
                # Stop explicitly without declaring residual convergence.
                if rebuilt_here:
                    stopped_for_stagnation = True
                    break

        speed_excess = max(0.,float(np.max(np.abs(predicted)))-self.speed_limit)
        acceleration_excess = max(0.,float(np.max(np.abs(predicted-current)))/robot.dt-self.acceleration_limit)
        converged = bool(np.max(np.abs(desired-predicted)) <= self.residual_tolerance)
        feasible = bool(speed_excess <= 1e-10 and acceleration_excess <= 1e-10)
        self._jacobian = jacobian.copy() if converged and feasible and jacobian is not None else None
        self._previous_wheels = current.copy()
        self.last_diagnostics = dict(cached_jacobian=cached,fresh_jacobians=refreshes,
            line_backtracks=backtracks,stop_reason='residual' if converged else
            'stagnation' if stopped_for_stagnation else 'iteration_limit')
        return ActuationResult(command,predicted,desired,calls,iterations,converged,feasible,
            speed_excess,acceleration_excess,perf_counter()-wall_start,process_time()-cpu_start)

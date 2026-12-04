"""Untimed four-motor identity audit for deterministic physical replay.

This deliberately leaves the registered Probe's rows, timers, integration and
result schema unchanged.  It is an audit instrument, never a timing controller.
Every invoked feedback command is recomputed on an independent complete MjData
copy; applied-command hashes remain checked by the original frozen replay.
"""
from __future__ import annotations

import copy
import hashlib

import mujoco
import numpy as np

from experiments.scout_actuation.actuator import SampledWheelGovernor
from experiments.scout_actuation.plant import Probe


# INTEGRATION includes time, all physical states, controls, applied forces,
# solver warm start, equality flags, mocap, userdata and plugin integration
# state. The additional arrays reject mutations to derived physical outputs.
STATE_SIGNATURE = mujoco.mjtState.mjSTATE_INTEGRATION
DERIVED_FIELDS = ('qacc','xpos','xquat','xmat','xipos','ximat','subtree_com',
                  'qfrc_bias','qfrc_passive','qfrc_constraint','qfrc_actuator',
                  'actuator_force','efc_force')
ARRAY_RESULT_FIELDS = ('motor_targets_mps','predicted_wheel_speeds_mps','desired_wheel_speeds_mps')
SCALAR_RESULT_FIELDS = ('prediction_steps','iterations','converged','feasible',
                       'predicted_speed_excess_mps','predicted_acceleration_excess_mps2')
PARAMETERS = ('speed_limit','acceleration_limit','reference_speed_reserve',
              'acceleration_reserve','residual_tolerance','finite_difference','maximum_iterations')


def state_snapshot(model, data):
    integration = np.empty(mujoco.mj_stateSize(model,STATE_SIGNATURE))
    mujoco.mj_getState(model,data,integration,STATE_SIGNATURE)
    return {'integration':integration,**{key:getattr(data,key).copy() for key in DERIVED_FIELDS}}


def changed_state(first, second):
    return [key for key in first if not np.array_equal(first[key],second[key])]


class AuditedProbe(Probe):
    """Original Probe plus independent feedback checks outside all timings."""
    def __init__(self, model):
        super().__init__(model)
        self._clone = copy.copy(self.robot)
        self._clone.data = mujoco.MjData(self.robot.model)
        self._independent = SampledWheelGovernor(self._clone,**{
            key:getattr(self.governor,key) for key in PARAMETERS})

    def reset(self, case):
        super().reset(case)
        self._independent.reset(self._clone)
        self._audit = dict(passed=True,feedback_calls=0,exact_feedback_calls=0,
            step_calls=0,skipped_calls=0,live_state_checks=0,clone_state_checks=0,
            independent_next_step_checks=0,maximum_independent_next_step_error_mps=0.,
            inverse_infeasible_calls=0,inverse_unconverged_calls=0,
            raw_reference_error_ticks=0,maximum_raw_reference_error_mps=0.,
            post_step_torque_saturation_ticks=0,maximum_post_step_reported_torque_nm=0.,
            errors=[])
        self._computed_commands = hashlib.sha256()
        self._comparison_tick = None
        self._reference = None
        self._interface = None

    def _failure(self, kind, details):
        self._audit['passed'] = False
        item = dict(tick=self.tick,kind=kind,details=details)
        self._audit['errors'].append(item)
        raise ValueError(f'Four-motor execution audit failed: {item}')

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        self._interface = interface
        self._reference = reference.command(self.tick,interface)
        if skip:
            self._audit['skipped_calls'] += 1
            return super().control(reference,interface,recorded_ns=recorded_ns,skip=True)
        if interface != 'feedback':
            self._audit['step_calls'] += 1
            return super().control(reference,interface,recorded_ns=recorded_ns,skip=False)

        self._audit['feedback_calls'] += 1
        before = state_snapshot(self.robot.model,self.robot.data)
        mujoco.mj_copyData(self._clone.data,self.robot.model,self.robot.data)
        if changed_state(before,state_snapshot(self._clone.model,self._clone.data)):
            self._failure('copy_state', 'complete copied physical state differs')
        command,elapsed,result = super().control(reference,interface,recorded_ns=recorded_ns,skip=False)
        changed = changed_state(before,state_snapshot(self.robot.model,self.robot.data))
        self._audit['live_state_checks'] += 1
        if changed:
            self._failure('live_state_changed',changed)

        independent = self._independent.command(self._clone,self._reference,
                                                desired_next_mps=self._reference)
        changed = changed_state(before,state_snapshot(self._clone.model,self._clone.data))
        self._audit['clone_state_checks'] += 1
        if changed:
            self._failure('clone_state_changed',changed)
        changed = changed_state(before,state_snapshot(self.robot.model,self.robot.data))
        self._audit['live_state_checks'] += 1
        if changed:
            self._failure('independent_call_changed_live_state',changed)

        mismatched = [key for key in ARRAY_RESULT_FIELDS
                      if not np.array_equal(getattr(result,key),getattr(independent,key))]
        mismatched += [key for key in SCALAR_RESULT_FIELDS
                       if (type(getattr(result,key)) is not type(getattr(independent,key))
                           or getattr(result,key) != getattr(independent,key))]
        if not np.array_equal(command,result.motor_targets_mps):
            mismatched.append('probe_returned_command')
        if mismatched:
            self._failure('independent_command_result',mismatched)

        # Verify the predicted next wheel speeds using an ordinary integration
        # of the untouched independent state, not the governor's shadow data.
        self._clone.data.ctrl[self._clone._drives] = command/self._clone.radius
        mujoco.mj_step(self._clone.model,self._clone.data)
        observed = self._clone.data.qvel[self._clone._wheels]*self._clone.radius
        error = float(np.max(np.abs(observed-result.predicted_wheel_speeds_mps)))
        self._audit['independent_next_step_checks'] += 1
        self._audit['maximum_independent_next_step_error_mps'] = max(
            self._audit['maximum_independent_next_step_error_mps'],error)
        if not np.array_equal(observed,result.predicted_wheel_speeds_mps):
            self._failure('independent_next_step',error)

        self._audit['exact_feedback_calls'] += 1
        self._audit['inverse_infeasible_calls'] += int(not result.feasible)
        self._audit['inverse_unconverged_calls'] += int(not result.converged)
        self._computed_commands.update(np.asarray(command,dtype='<f8').tobytes())
        self._comparison_tick = self.tick
        return command,elapsed,result

    def physical_step(self, command, prediction=None):
        super().physical_step(command,prediction)
        # Additional diagnostics are kept outside the original row/result.
        # These are post-step reported torques, not integrated mechanical work.
        force = self.robot.data.actuator_force[self.robot._drives]
        limits = self.robot.model.actuator_forcerange[self.robot._drives]
        saturated = np.any((force<=limits[:,0]) | (force>=limits[:,1]))
        self._audit['post_step_torque_saturation_ticks'] += int(saturated)
        self._audit['maximum_post_step_reported_torque_nm'] = max(
            self._audit['maximum_post_step_reported_torque_nm'],float(np.max(abs(force))))
        if self._interface == 'feedback' and self._reference is not None:
            wheels = self.robot.data.qvel[self.robot._wheels]*self.robot.radius
            error = float(np.max(abs(wheels-np.repeat(self._reference,2))))
            self._audit['raw_reference_error_ticks'] += int(error>1e-7)
            self._audit['maximum_raw_reference_error_mps'] = max(
                self._audit['maximum_raw_reference_error_mps'],error)

    def execution_audit_result(self):
        return copy.deepcopy(self._audit) | dict(
            audited_control_calls=self._audit['exact_feedback_calls'],
            eligible_control_calls=self._audit['feedback_calls'],
            skipped_control_ticks=self._audit['skipped_calls'],
            computed_feedback_command_sha256=self._computed_commands.hexdigest(),
            state_signature='mjSTATE_INTEGRATION including solver warm start and external inputs, plus '+','.join(DERIVED_FIELDS),
            scope='Every non-skipped feedback call; identical full physical state, reference and frozen governor settings; exact arrays/status/work counts; timers excluded. Applied and held four-motor commands are independently bound by frozen physical replay hashes.',
            torque_scope='Post-step MuJoCo reported actuator force at sampled endpoints; not continuous or interval torque maxima',
            reference_scope='Unclipped release-aged high-level wheel reference versus actual four wheel speeds after the sampled tick; includes governor margins and held commands')

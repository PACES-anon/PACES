"""Strict sampled-command admission with bounded restoration and hold checks.

Each unique command is predicted once from the unchanged complete current
physical state. Within-call memoization is exact command identity, never a
cross-tick prediction cache. A failed inverse proposal cannot become an
accepted command unless its raw sampled physical bounds pass. Exhaustion is
explicit and retains the already-applied command as an uncertified hold.
"""
from time import perf_counter, process_time

import mujoco
import numpy as np

from experiments.scout_actuation.actuator import ActuationResult
from experiments.scout_execution_reuse.actuator import ReusedJacobianGovernor, PARAMETERS


def actuator_reference_reserve(robot):
    """Velocity headroom for both saturated actuator-force directions.

    This calculation is intentionally restricted to the registered direct
    joint velocity servos. It proves actuator authority at a wheel state,
    not recursive dynamic feasibility or a safe region of the full robot.
    """
    m,ids = robot.model,robot._drives
    gain = m.actuator_gainprm[ids,0]
    expected_bias = np.column_stack([np.zeros(4),np.zeros(4),-gain])
    expected_gear = np.zeros((4,6));expected_gear[:,0]=1.
    if (not np.all(m.actuator_gaintype[ids]==0) or not np.all(m.actuator_biastype[ids]==1)
        or not np.all(m.actuator_trntype[ids]==0) or not np.all(m.actuator_forcelimited[ids])
        or not np.array_equal(m.actuator_gear[ids],expected_gear)
        or not np.array_equal(m.actuator_biasprm[ids,:3],expected_bias)
        or not np.all(gain>0)):
        raise ValueError('Analytic headroom requires registered unit-gear velocity servos')
    forces = np.max(np.abs(m.actuator_forcerange[ids]),axis=1)
    return float(np.max(robot.radius*forces/gain))


class GuardedWheelGovernor(ReusedJacobianGovernor):
    def __init__(self, robot, *, hold_steps=1, restoration_iterations=6,
                 reference_speed_reserve=None, **kwargs):
        if type(hold_steps) is not int or hold_steps not in (1,3):
            raise ValueError('Only one or three sampled hold steps are supported')
        if type(restoration_iterations) is not int or not 1 <= restoration_iterations <= 6:
            raise ValueError('Restoration must be bounded by six Newton iterations')
        self.hold_steps = hold_steps
        self.restoration_iterations = restoration_iterations
        self.reference_reserve_policy = 'fixed_explicit' if reference_speed_reserve is not None else 'actuator_full_force_headroom'
        reserve = actuator_reference_reserve(robot) if reference_speed_reserve is None else reference_speed_reserve
        super().__init__(robot,reference_speed_reserve=reserve,**kwargs)

    def reset(self, robot):
        super().reset(robot)
        self._hold_data = mujoco.MjData(robot.model)

    def clone_for(self, robot):
        clone = type(self)(robot,hold_steps=self.hold_steps,
            restoration_iterations=self.restoration_iterations,
            **{key:(None if key=='reference_speed_reserve' and self.reference_reserve_policy=='actuator_full_force_headroom'
                    else getattr(self,key)) for key in PARAMETERS})
        clone.restore_cache_state(self.cache_state())
        return clone

    def work_bound(self):
        # Nominal: initial + 12*(4 Jacobian + 5 line search). Restoration:
        # two seed predictions + 6*(4+5). At most three short hold trials,
        # and one final uncertified held-command evaluation on exhaustion.
        nominal = 1+9*self.maximum_iterations
        restoration = (2+9*self.restoration_iterations)*self.hold_steps
        hold = 4*self.hold_steps if self.hold_steps>1 else 0
        return dict(nominal_shadow_steps=nominal,restoration_shadow_steps=restoration,
            hold_shadow_steps=hold,shadow_steps=nominal+restoration+hold+self.hold_steps,
            newton_iterations=self.maximum_iterations+self.restoration_iterations,
            prediction_cache_scope='exact same command and unchanged complete input within this invocation only')

    @staticmethod
    def _sides(wheels):
        return np.array([(wheels[0]+wheels[1])/2.,(wheels[2]+wheels[3])/2.])

    def raw_bounds(self, current, predicted, command, dt):
        """Use the physical evaluator's operation order, with no allowance."""
        motor_speed = float(np.max(np.abs(predicted)))
        motor_acceleration = float(np.max(np.abs(predicted-current)))/dt
        side_speed = float(np.max(np.abs(self._sides(predicted))))
        side_acceleration = float(np.max(np.abs(self._sides(predicted)-self._sides(current))))/dt
        command_speed = float(np.max(np.abs(command)))
        values = dict(command_excess=max(0.,command_speed-self.speed_limit),
            motor_speed_excess=max(0.,motor_speed-self.speed_limit),
            motor_acceleration_excess=max(0.,motor_acceleration-self.acceleration_limit),
            side_speed_excess=max(0.,side_speed-self.speed_limit),
            side_acceleration_excess=max(0.,side_acceleration-self.acceleration_limit))
        finite = bool(np.isfinite(np.r_[current,predicted,command]).all())
        feasible = finite and all(value==0. for value in values.values())
        return feasible,values

    def _nominal(self, robot, current, desired, predict):
        """The previous warm/secant inverse, with every evaluated candidate kept."""
        command = current.copy() if self._previous_wheels is None else (
            robot.data.ctrl[robot._drives]*robot.radius+(current-self._previous_wheels))
        command = np.clip(command,-self.speed_limit,self.speed_limit)
        predicted = predict(command)
        jacobian = None if self._jacobian is None else self._jacobian.copy()
        refreshes = backtracks = 0
        stopped = False
        iterations = 0
        for iterations in range(1,self.maximum_iterations+1):
            residual = desired-predicted
            if np.max(np.abs(residual)) <= self.residual_tolerance:
                break
            rebuilt = jacobian is None
            if rebuilt:
                jacobian = np.column_stack([
                    (predict(command+self.finite_difference*self._eye[i])-predicted)/self.finite_difference
                    for i in range(4)])
                refreshes += 1
            delta = np.clip(np.linalg.lstsq(jacobian,residual,rcond=1e-5)[0],-.03,.03)
            old_error = float(residual@residual)
            for line,alpha in enumerate((1.,.5,.25,.125,.0625)):
                candidate = np.clip(command+alpha*delta,-self.speed_limit,self.speed_limit)
                output = predict(candidate)
                residual_new = desired-output
                error = float(residual_new@residual_new)
                if error < old_error:
                    displacement = candidate-command
                    change = output-predicted
                    denom = float(displacement@displacement)
                    if error > .25*old_error:
                        jacobian = None
                    elif denom > 1e-20:
                        jacobian += np.outer(change-jacobian@displacement,displacement)/denom
                    command,predicted = candidate,output
                    backtracks += line
                    break
            else:
                backtracks += 5
                jacobian = None
                if rebuilt:
                    stopped = True
                    break
        return command,predicted,jacobian,iterations,dict(fresh_jacobians=refreshes,
            line_backtracks=backtracks,stop_reason='residual' if
            np.max(np.abs(desired-predicted))<=self.residual_tolerance else
            'stagnation' if stopped else 'iteration_limit')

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
        cache,forecasts = {},{}
        calls = hits = hold_calls = 0
        last_prediction_key = None

        def predict(command):
            nonlocal calls,hits,last_prediction_key
            key = np.asarray(command,dtype='<f8').tobytes()
            if key in cache:
                hits += 1
                return cache[key][1]
            mujoco.mj_copyData(self._shadow,robot.model,robot.data)
            self._shadow.ctrl[robot._drives] = command/robot.radius
            mujoco.mj_step(robot.model,self._shadow)
            output = self._shadow.qvel[robot._wheels].copy()*robot.radius
            calls += 1
            cache[key] = (command.copy(),output)
            last_prediction_key = key
            return output

        def candidates():
            return [(float((output-desired)@(output-desired)),i,command,output)
                    for i,(command,output) in enumerate(cache.values())
                    if self.raw_bounds(current,output,command,robot.dt)[0]]

        def forecast(command):
            nonlocal calls,hold_calls
            key = np.asarray(command,dtype='<f8').tobytes()
            if key in forecasts:
                return forecasts[key]
            first = predict(command)
            if self.hold_steps==1:
                forecasts[key] = first[None,:]
                return forecasts[key]
            # Normally the accepted nominal command is the last fresh shadow
            # state: continue that exact state for two extra hold intervals.
            # If it is an earlier pool candidate, reconstruct and count its
            # first state rather than inventing it from wheel speeds alone.
            if last_prediction_key==key:
                mujoco.mj_copyData(self._hold_data,robot.model,self._shadow)
                mujoco.mj_forward(robot.model,self._hold_data)
            else:
                mujoco.mj_copyData(self._hold_data,robot.model,robot.data)
                self._hold_data.ctrl[robot._drives] = command/robot.radius
                mujoco.mj_step(robot.model,self._hold_data)
                mujoco.mj_forward(robot.model,self._hold_data)
                calls += 1;hold_calls += 1
            trajectory = [first]
            for _ in range(self.hold_steps-1):
                mujoco.mj_step(robot.model,self._hold_data)
                mujoco.mj_forward(robot.model,self._hold_data)
                trajectory.append(self._hold_data.qvel[robot._wheels].copy()*robot.radius)
                calls += 1;hold_calls += 1
            forecasts[key] = np.asarray(trajectory)
            return forecasts[key]

        def admitted(command,trajectory):
            before = current
            for after in trajectory:
                if not self.raw_bounds(before,after,command,robot.dt)[0]:
                    return False
                before = after
            return True

        was_cached = self._jacobian is not None
        nominal,npred,jacobian,iterations,nominal_diagnostics = self._nominal(robot,current,desired,predict)
        # Even an overridden/testing nominal stage must supply a proposal that
        # receives this invocation's exact physical validation.
        npred = predict(nominal)
        proposal_converged = bool(np.max(abs(desired-npred))<=self.residual_tolerance)
        proposal_feasible,proposal_excess = self.raw_bounds(current,npred,nominal,robot.dt)
        proposal_hold_feasible = admitted(nominal,forecast(nominal))
        rejected = not proposal_hold_feasible
        restoration_attempted = rejected
        restoration_newton = 0
        accepted = proposal_hold_feasible
        command,predicted = nominal,npred
        fallback_kind = 'none'
        if rejected:
            # At most three stored nominal candidates are tried for complete
            # horizon admission, then two distinct physical restoration seeds.
            for _,_,candidate,output in sorted(candidates(),key=lambda item:(item[0],item[1]))[:3]:
                if admitted(candidate,forecast(candidate)):
                    command,predicted,accepted = candidate,output,True
                    fallback_kind = 'candidate_pool'
                    break
        if not accepted:
            for seed in (np.clip(current,-self.speed_limit,self.speed_limit),
                         np.clip(robot.data.ctrl[robot._drives]*robot.radius,-self.speed_limit,self.speed_limit)):
                trajectory = forecast(seed)
                if admitted(seed,trajectory):
                    command,predicted,accepted = seed,trajectory[0],True
                    fallback_kind = 'restoration_seed'
                    break
        if not accepted:
            # Linearize the vector of wheel speeds AND consecutive increments;
            # this correctly accounts for each hold interval's moving start.
            def features(trajectory):
                increments = np.diff(np.vstack([current,trajectory]),axis=0)
                return np.r_[trajectory.ravel(),increments.ravel()]
            size = 4*self.hold_steps
            low = np.r_[np.full(size,-self.speed_limit+1e-7),np.full(size,-max_delta)]
            high = -low
            def residual(trajectory):
                values = features(trajectory)
                return np.clip(values,low,high)-values
            choices = [(float(residual(trajectory)@residual(trajectory)),i,
                        cache[key][0],trajectory)
                       for i,(key,trajectory) in enumerate(forecasts.items())
                       if np.max(abs(cache[key][0]))<=self.speed_limit]
            _,_,command,trajectory = min(choices,key=lambda item:(item[0],item[1]))
            for restoration_newton in range(1,self.restoration_iterations+1):
                correction = residual(trajectory)
                nominal_features = features(trajectory)
                derivative = np.column_stack([
                    (features(forecast(command+self.finite_difference*self._eye[i]))-nominal_features)/self.finite_difference
                    for i in range(4)])
                delta = np.clip(np.linalg.lstsq(derivative,correction,rcond=1e-5)[0],-.03,.03)
                old_error = float(correction@correction)
                for alpha in (1.,.5,.25,.125,.0625):
                    candidate = np.clip(command+alpha*delta,-self.speed_limit,self.speed_limit)
                    value = forecast(candidate)
                    new_error = residual(value)
                    if float(new_error@new_error) < old_error:
                        command,trajectory = candidate,value
                        break
                else:
                    break
                if admitted(command,trajectory):
                    predicted,accepted,fallback_kind = trajectory[0],True,'restoration'
                    break
        if not accepted:
            # No unsafe newly computed proposal is installed. The existing
            # physical command persists, explicitly WITHOUT certification.
            command = robot.data.ctrl[robot._drives].copy()*robot.radius
            predicted = forecast(command)[0]
            fallback_kind = 'uncertified_hold'

        # Recheck the exact final vector against its current-call fresh
        # prediction, using the evaluator's raw operation order and no epsilon.
        predicted = predict(command)
        final_feasible,final_excess = self.raw_bounds(current,predicted,command,robot.dt)
        hold_feasible = admitted(command,forecast(command))
        if accepted and (not final_feasible or not hold_feasible):
            raise ArithmeticError('Accepted guard candidate failed final raw physical gate')
        final_converged = bool(np.max(abs(desired-predicted))<=self.residual_tolerance)
        if fallback_kind!='none' or not final_converged or not final_feasible:
            self._jacobian = None
        else:
            self._jacobian = None if jacobian is None else jacobian.copy()
        self._previous_wheels = current.copy()
        self.last_diagnostics = dict(cached_jacobian=was_cached,**nominal_diagnostics,
            proposal_converged=proposal_converged,proposal_feasible=proposal_feasible,
            proposal_hold_feasible=proposal_hold_feasible,
            proposal_excess=proposal_excess,guard_rejected=rejected,
            restoration_attempted=restoration_attempted,
            restoration_succeeded=bool(rejected and accepted),restoration_iterations=restoration_newton,
            final_accepted=accepted,final_feasible=final_feasible,final_converged=final_converged,
            final_excess=final_excess,guard_exhausted=not accepted,fallback_kind=fallback_kind,
            held_fallback_predicted_feasible=bool(not accepted and final_feasible),
            hold_feasible=hold_feasible,hold_checked_steps=self.hold_steps if hold_feasible else 0,
            hold_prediction_steps=hold_calls,within_call_prediction_cache_hits=hits,
            final_validation_scope='fresh same-input prediction, exact command identity, raw evaluator arithmetic')
        return ActuationResult(command,predicted,desired,calls,iterations+restoration_newton,
            final_converged,final_feasible,final_excess['motor_speed_excess'],
            final_excess['motor_acceleration_excess'],perf_counter()-wall_start,process_time()-cpu_start)

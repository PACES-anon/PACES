"""Original physical/clock wrapper plus explicit guarded-executor accounting."""
from experiments.scout_actuation.plant import Probe as RegisteredProbe
from .actuator import GuardedWheelGovernor


GUARD_COUNT_FIELDS = (
    'computed_calls', 'proposal_infeasible_calls', 'proposal_hold_infeasible_calls', 'proposal_unconverged_calls',
    'rejected_calls', 'restoration_attempted_calls', 'restoration_succeeded_calls',
    'exhausted_calls', 'failed_hold_calls', 'held_fallback_infeasible_calls',
    'final_infeasible_calls', 'final_unconverged_calls', 'applied_calls',
    'applied_failed_hold_calls', 'applied_infeasible_calls', 'applied_unconverged_calls')


class GuardMetrics:
    """Counters include computed overruns; application counters exclude holds.

    This mixin changes neither the inherited service timer nor its scheduler.
    Guard construction, validation and all restoration work execute inside the
    inherited timed governor.command call. Counters are outcome diagnostics.
    """
    def reset(self, case):
        super().reset(case)
        self.guard_counts = dict.fromkeys(GUARD_COUNT_FIELDS, 0)

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        returned = super().control(reference, interface, recorded_ns=recorded_ns, skip=skip)
        if interface == 'feedback' and not skip:
            result = returned[2]
            d = self.governor.last_diagnostics
            counts = self.guard_counts
            counts['computed_calls'] += 1
            for count, field in (
                ('proposal_infeasible_calls', 'proposal_feasible'),
                ('proposal_hold_infeasible_calls', 'proposal_hold_feasible'),
                ('proposal_unconverged_calls', 'proposal_converged')):
                counts[count] += int(not d[field])
            for count, field in (
                ('rejected_calls', 'guard_rejected'),
                ('restoration_attempted_calls', 'restoration_attempted'),
                ('restoration_succeeded_calls', 'restoration_succeeded'),
                ('exhausted_calls', 'guard_exhausted')):
                counts[count] += int(d[field])
            counts['failed_hold_calls'] += int(not d['final_accepted'])
            counts['held_fallback_infeasible_calls'] += int(
                not d['final_accepted'] and not d['held_fallback_predicted_feasible'])
            counts['final_infeasible_calls'] += int(not result.feasible)
            counts['final_unconverged_calls'] += int(not result.converged)
        return returned

    def physical_step(self, command, prediction=None):
        if prediction is not None:
            counts = self.guard_counts
            counts['applied_calls'] += 1
            counts['applied_failed_hold_calls'] += int(not self.governor.last_diagnostics['final_accepted'])
            counts['applied_infeasible_calls'] += int(not prediction.feasible)
            counts['applied_unconverged_calls'] += int(not prediction.converged)
        return super().physical_step(command, prediction)

    def result(self, planning_ok=True):
        return super().result(planning_ok) | dict(guard_counts=self.guard_counts.copy())


class Probe(GuardMetrics, RegisteredProbe):
    def __init__(self, model):
        super().__init__(model)
        self.governor = GuardedWheelGovernor(self.robot)

"""Untimed full-state and same-history execution identity checks."""
import numpy as np

from scripts.scout_actuation_execution import AuditedProbe
from .actuator import ReusedJacobianGovernor


class AuditedWarmProbe(AuditedProbe):
    def __init__(self, model):
        super().__init__(model)
        self.governor = ReusedJacobianGovernor(self.robot)
        self._independent = ReusedJacobianGovernor(self._clone)

    def reset(self, case):
        super().reset(case)
        self._cache_identity_checks = 0

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        eligible = interface == 'feedback' and not skip
        if eligible:
            # Copy BEFORE the live call: the cache is a part of its input.
            input_cache = self.governor.cache_state()
            self._independent.restore_cache_state(input_cache)
            copied_cache = self._independent.cache_state()
            differences = [key for key in input_cache if
                ((input_cache[key] is None) != (copied_cache[key] is None)) or
                (input_cache[key] is not None and not np.array_equal(input_cache[key],copied_cache[key]))]
            if differences:
                self._failure('independent_cache_input',differences)
        result = super().control(reference,interface,recorded_ns=recorded_ns,skip=skip)
        if eligible:
            actual,expected = self.governor.cache_state(),self._independent.cache_state()
            differences = [key for key in actual if
                ((actual[key] is None) != (expected[key] is None)) or
                (actual[key] is not None and not np.array_equal(actual[key],expected[key]))]
            if differences or self.governor.last_diagnostics != self._independent.last_diagnostics:
                self._failure('independent_cache_result',differences or ['last_diagnostics'])
            self._cache_identity_checks += 1
        return result

    def execution_audit_result(self):
        return super().execution_audit_result() | dict(
            cache_identity_checks=self._cache_identity_checks,
            cache_scope='Both numerical initial guesses (Jacobian and previous wheel observation) are independently copied before each eligible call and exactly compared afterward; skipped calls do not update cache.')

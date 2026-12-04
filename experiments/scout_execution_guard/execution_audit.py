"""Untimed complete-state, cache, guard status and four-command identity."""
import hashlib
import json
import numpy as np

from scripts.scout_actuation_execution import AuditedProbe
from .actuator import GuardedWheelGovernor
from .plant import GuardMetrics


def identical(first, second):
    """Strict recursive equality, including structure and scalar types."""
    if type(first) is not type(second):
        return False
    if isinstance(first, np.ndarray):
        return first.dtype == second.dtype and np.array_equal(first, second)
    if isinstance(first, dict):
        return set(first) == set(second) and all(identical(first[k], second[k]) for k in first)
    if isinstance(first, (list, tuple)):
        return len(first) == len(second) and all(identical(a, b) for a, b in zip(first, second))
    return first == second


class AuditedGuardProbe(GuardMetrics, AuditedProbe):
    def __init__(self, model):
        super().__init__(model)
        self.governor = GuardedWheelGovernor(self.robot)
        self._independent = GuardedWheelGovernor(self._clone)

    def reset(self, case):
        super().reset(case)
        self._cache_identity_checks = self._guard_identity_checks = 0
        self._guard_diagnostics_trace = hashlib.sha256()

    def control(self, reference, interface, *, recorded_ns=None, skip=False):
        eligible = interface == 'feedback' and not skip
        if eligible:
            before = self.governor.cache_state()
            self._independent.restore_cache_state(before)
            if not identical(before, self._independent.cache_state()):
                self._failure('independent_cache_input', 'complete copied cache differs')
        returned = super().control(reference, interface, recorded_ns=recorded_ns, skip=skip)
        if eligible:
            if not identical(self.governor.cache_state(), self._independent.cache_state()):
                self._failure('independent_cache_output', 'complete resulting cache differs')
            if not identical(self.governor.last_diagnostics, self._independent.last_diagnostics):
                self._failure('independent_guard_status', 'proposal, restoration or final diagnostics differ')
            self._cache_identity_checks += 1
            self._guard_identity_checks += 1
            self._guard_diagnostics_trace.update(json.dumps(self.governor.last_diagnostics,
                sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n')
        return returned

    def execution_audit_result(self):
        return super().execution_audit_result() | dict(
            cache_identity_checks=self._cache_identity_checks,
            guard_identity_checks=self._guard_identity_checks,
            guard_counts=self.guard_counts.copy(),
            guard_diagnostics_sha256=self._guard_diagnostics_trace.hexdigest(),
            guard_scope='Every computed feedback call, including discarded overruns: complete physical state, pre/post cache, raw proposal and final guard diagnostics, four commands and independent next step. Unaccepted held fallbacks remain explicit; identity is not a safety assertion.')

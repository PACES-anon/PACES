"""Identical ATCS/PACES policies with independently retained simplex bases."""

from ..atcs_orbital.planner import InfeasiblePlan, OrbitalPlanner, SearchLimit
from ..orbital_fast.bounds import PrefixCertificates
from ..orbital_fast.planner import Planner as PrefixPlanner
from .backend import BasisBank, WarmHorizonLP

METHODS = ("cold_atcs", "warm_atcs", "warm_envelope", "warm_prefix")


class Planner(PrefixPlanner):
    def __init__(self, model, method="warm_prefix"):
        if method not in METHODS:
            raise ValueError(f"Unknown warm-start arm: {method}")
        self.method = method
        mode = "atcs" if method.endswith("atcs") else "screen"
        OrbitalPlanner.__init__(self, model, mode=mode)
        self._canonical = self.problems
        self.bank = BasisBank(enabled=method != "cold_atcs")
        self.problems = [
            WarmHorizonLP(h, self, self.bank, template)
            for h, template in enumerate(self._canonical, 1)
        ]
        self._prefix = PrefixCertificates(self) if mode == "screen" else None

    def clear_bases(self):
        self.bank.clear()

    def _screen_plan(self, x, ref, cone_rows, cone_rhs):
        if self.method == "warm_envelope":
            return OrbitalPlanner.plan(self, x, ref, cone_rows, cone_rhs)
        return super()._screen_plan(x, ref, cone_rows, cone_rhs)

    def plan(self, *args):
        self.bank.begin_request()
        try:
            result = super().plan(*args)
        except (InfeasiblePlan, SearchLimit) as exc:
            exc.diagnostics["warm_start"] = self.bank.diagnostics()
            raise
        result.diagnostics["warm_start"] = self.bank.diagnostics()
        return result

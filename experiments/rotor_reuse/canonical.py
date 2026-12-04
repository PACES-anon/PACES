"""Recompute the selected horizon with the original solver before motor dispatch."""
from experiments.multistep_reach import common, flight
from .backend import CondensedHorizonQPs


class CanonicalHorizonQPs(CondensedHorizonQPs):
    def __init__(self, case):
        super().__init__(case)
        self.dispatch_qps = common.HorizonQPs(case)

    def finalize(self, case, result):
        horizon = result["T"]
        cost, controls, states, _ = self.dispatch_qps.solve(case, horizon, case.A @ case.x0)
        return result | dict(search_J=result["J"], J=cost, qps=result["qps"]+1,
                             queue=flight.command_queue(case, controls, states))

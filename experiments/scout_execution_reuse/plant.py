"""Reuse the registered physical/metric/clock wrapper with a shared inverse."""
from experiments.scout_actuation.plant import Probe as RegisteredProbe
from .actuator import ReusedJacobianGovernor


class Probe(RegisteredProbe):
    def __init__(self, model):
        super().__init__(model)
        self.governor = ReusedJacobianGovernor(self.robot)

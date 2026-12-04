"""Inject the engineering shared-face bounder into the unchanged AVX planner."""
from pathlib import Path

from experiments.dispatch_latency.controller import Controller as PreviousController, DISPATCH_CONFIG
from .bounder import NativeBounds


class Controller(PreviousController):
    def __init__(self,mode,config,generated):
        super().__init__(mode,config,generated)
        if mode=='paces':
            self.bounder=NativeBounds(generated,bound_engine='multirhs',stop_on_exclusion=True,pointer_mode='address')
        self.metadata.update(study='engineering shared equality-face prefixes',
            bounds=None if self.bounder is None else self.bounder.metadata,
            request_algorithm='unchanged frozen complete request and AVX canonical solvers')


def make_controller(mode,config,generated):
    return Controller(mode,config,Path(generated)/'shared')

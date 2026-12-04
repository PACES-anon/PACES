"""Local evaluation of global dual lower bounds for the Scout wheel QP."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import scout
from experiments.scout_screen.dual import EPS
from experiments.scout_settle.affine import AffinePrepared
from experiments.scout_settle.affine_cuts import AffineEnvelope

CAPTURE = Path(__file__).with_name('capture.npz')
DIGEST = 'facc5e4b47c3edf2688571fcd9acd31d5efb5880ed7a4b1b762e8749b62c3a2e'
NEIGHBORS = 16
COVER_RADIUS = .75


class LocalEnvelope(AffineEnvelope):
    def __init__(self, data, previous):
        super().__init__(data['constants'], data['coefficients'])
        self.centers = data['centers']
        self.scales = data['scales']
        self.previous = previous

    def lower(self, case, x=None):
        if x is None:
            x = case.x0
        distances = np.sum((self.centers - x[:4]/self.scales)**2, axis=1)
        # Distance determines only which valid dual witnesses to evaluate.
        if np.min(distances) > COVER_RADIUS**2:
            return self.previous.lower(case, x)
        keep = np.argpartition(distances, NEIGHBORS-1)[:NEIGHBORS]
        rhs = case.A @ x
        initial = .5 * (np.square(x) @ case.q)
        scale = self.max_coeff @ (np.abs(case.A) @ np.abs(x))
        guard = 16*(len(x)+2)*EPS*(scale + abs(initial) + self.max_constant + 1.)
        curves = self.constants[keep] + self.coefficients[keep] @ rhs
        lower = np.max(curves, axis=0) + initial - guard
        return np.where(np.isfinite(lower), lower, -np.inf)


class TailPrepared(AffinePrepared):
    """Preserve the original candidate recovery, tie rule and model fallback."""
    def __init__(self, case, platform=scout):
        start = perf_counter_ns()
        super().__init__(case, platform)
        if self.envelope is not None:
            if sha256(CAPTURE.read_bytes()).hexdigest() != DIGEST:
                raise ValueError('State-cover coefficients have changed')
            with np.load(CAPTURE, allow_pickle=False) as data:
                if str(data['model_key']) != model_key(case):
                    raise ValueError('State-cover model does not match the original bank')
                self.envelope = LocalEnvelope(data, self.envelope)
        self.setup_ms = (perf_counter_ns()-start)/1e6

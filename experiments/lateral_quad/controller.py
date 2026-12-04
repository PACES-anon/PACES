"""Shared lateral-flight prediction and feedback for ATCS and its screened search.

The outer LP plans horizontal jerk and vertical acceleration. A nonlinear inner
loop realizes this trajectory on the original four motors. Its entire nominal
5 ms queue is generated at every request from measured state and motor forces.
"""

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np
from scipy.linalg import solve_discrete_are

from ..cross_task.design import frozen_model
from ..cross_task.planner import Plan, Planner
from ..cross_task.tasks import (
    CONTROL_DT,
    G,
    PERIOD,
    PHYSICS_DT,
    _sample,
    actuator_commands,
)


@lru_cache(maxsize=1)
def _native():
    src = Path(__file__).with_name("servo.c")
    key = hashlib.sha256(src.read_bytes() + platform.machine().encode()).hexdigest()
    folder = Path(tempfile.gettempdir()) / ("paces-lateral-" + str(os.getuid()))
    folder.mkdir(mode=0o700, exist_ok=True)
    so = folder / (key + ".so")
    if not so.is_file():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            compiled = Path(tmp) / "servo.so"
            subprocess.run(
                [
                    os.environ.get("CC", "cc"),
                    "-std=c99",
                    "-O2",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(compiled),
                    "-lm",
                ],
                check=True,
            )
            os.replace(compiled, so)
    lib = ctypes.CDLL(str(so))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.rollout.argtypes = [ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ptr, ptr]
    lib.rollout.restype = None
    lib.track.argtypes = [ptr, ptr, ptr, ptr, ptr, ctypes.c_double, ptr]
    lib.track.restype = None
    return lib


@lru_cache(maxsize=1)
def guidance_model():
    # [x,z,vx,vz,ax], driven by [horizontal jerk, vertical acceleration].
    ac, bc = np.zeros((5, 5)), np.zeros((5, 2))
    ac[0, 2] = ac[1, 3] = ac[2, 4] = 1
    bc[4, 0] = bc[3, 1] = 1
    a, b = _sample(ac, bc, CONTROL_DT)
    q = np.diag([4.0, 5.0, 2.0, 2.0, 0.6])
    r = np.diag([0.6, 1.0])
    p = solve_discrete_are(a, b, q, r)
    gain = -np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)
    old = frozen_model("rotor")
    # Reserve pitch, pitch rate and thrust authority for the fast feedback loop.
    return dict(
        A=a,
        B=b,
        K=gain,
        W=np.array([0.0016, 0.0016, 0.019, 0.019, 0.022]),
        q=np.array([0.72, 0.75, 0.25, 0.25, 0.12]),
        r=np.array([0.045, 0.11]),
        cap=old["cap"],
        dt=CONTROL_DT,
        state_bounds=np.array(
            [
                old["state_bounds"][0],
                old["state_bounds"][1],
                [-2.15, 2.15],
                [-1.65, 1.65],
                [-2.25, 2.25],
            ]
        ),
        input_bounds=np.array([[-4.0, 4.0], [-1.0, 1.0]]),
    )


def physical_observation(plant):
    x, actual = np.asarray(plant.state), np.asarray(plant.actual)
    lateral_acceleration = (G + 2 * sum(actual)) * np.sin(x[2]) - 0.045 * x[3] * abs(
        x[3]
    )
    return np.array([x[0], x[1], x[3], x[4], lateral_acceleration])


def flat_reference(ref):
    return np.column_stack((ref[:, [0, 1, 3, 4]], np.zeros(len(ref))))


@dataclass(frozen=True)
class MotorPlan:
    guidance: Plan
    inputs: np.ndarray  # interval means of allocated physical pair commands
    pairs: np.ndarray  # full precomputed 5 ms allocated pair commands

    def __getattr__(self, name):
        return getattr(self.guidance, name)


class LateralController:
    def __init__(self, method):
        self.model = guidance_model()
        self.search = Planner(self.model, {"paces": "screen"}.get(method, method))
        self.native = _native()
        self._queue = None
        self._states = self._inputs = None

    @property
    def previous(self):
        return self.search.previous

    def reset(self):
        self.search.reset()

    def restore(self, history):
        self.search.restore(history)

    def commit(self, plan):
        self.search.commit(plan.guidance)

    def _nominal_pairs(self, state, actual, states, controls):
        state, actual, states, controls = [
            np.ascontiguousarray(array, dtype=float)
            for array in (state, actual, states, controls)
        ]
        n = len(controls)
        if (
            not 1 <= n <= self.model["cap"]
            or state.shape != (6,)
            or actual.shape != (2,)
            or controls.shape != (n, 2)
            or states.shape != (n + 1, 5)
            or not all(np.isfinite(a).all() for a in (state, actual, states, controls))
        ):
            raise ValueError("Invalid lateral guidance queue or measured motor state")
        pairs = np.empty((n * PERIOD, 2))
        self.native.rollout(n, PERIOD, state, actual, states, controls, pairs)
        return pairs

    def plan(self, plant, case, slot, ref):
        x0, actual = np.asarray(plant.state).copy(), np.asarray(plant.actual).copy()
        result = self.search.plan(physical_observation(plant), flat_reference(ref))
        pairs = self._nominal_pairs(x0, actual, result.states, result.inputs)
        return MotorPlan(result, pairs.reshape(-1, PERIOD, 2).mean(axis=1), pairs)

    def validate(self, plan, plant, case, slot, ref):
        x, u = plan.guidance.states, plan.guidance.inputs
        m = self.model
        original = frozen_model("rotor")
        if (
            not np.all(np.isfinite(plan.pairs))
            or not np.isfinite(plan.objective)
            or plan.pairs.shape != (plan.horizon * PERIOD, 2)
            or np.max(abs(x[0] - physical_observation(plant))) > 1e-7
            or np.max(abs(x[1:] - x[:-1] @ m["A"].T - u @ m["B"].T)) > 1e-7
            or np.any(u < m["input_bounds"][:, 0] - 1e-7)
            or np.any(u > m["input_bounds"][:, 1] + 1e-7)
            or np.any(plan.pairs @ original["C_u"].T > original["d_u"] + 1e-7)
        ):
            raise ValueError("Bad guidance dynamics or physical motor queue")

    @staticmethod
    def pack(plan):
        return dict(
            inputs=plan.inputs.tolist(),
            states=plan.states.tolist(),
            guidance_inputs=plan.guidance.inputs.tolist(),
        )

    @staticmethod
    def motor_queue(plan):
        return actuator_commands("rotor", plan.pairs)

    def motor_queue_from_log(self, row):
        pairs = self._nominal_pairs(
            row["observation"],
            row["actual_pair"],
            row["states"],
            row["guidance_inputs"],
        )
        return actuator_commands("rotor", pairs)

    def command(self, queue, tick, plant, case, ref_tick):
        # Without an installed plan, the only request is the equilibrium wrench.
        if queue is None:
            return np.zeros(2)
        if queue is not self._queue:
            self._queue = queue
            self._states = np.ascontiguousarray(queue["states"], dtype=float)
            self._inputs = np.ascontiguousarray(queue["guidance_inputs"], dtype=float)
        stage, sub = divmod(tick - queue["slot"] * PERIOD, PERIOD)
        if stage < 0:
            raise ValueError("Installed queue from the future")
        if stage >= len(self._inputs):
            # Hold the last planned position. A subsequent task reference is
            # available only after the next successful planner delivery.
            f = np.r_[self._states[-1, :2], 0.0, 0.0, 0.0]
            u, time = np.zeros(2), 0.0
        else:
            f, u, time = self._states[stage], self._inputs[stage], sub * PHYSICS_DT
        raw = np.empty(2)
        self.native.track(plant.state, plant.actual, f, u, self._states[-1], time, raw)
        return raw


def make_controller(method):
    return LateralController(method)

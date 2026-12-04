"""Moving-start wrapper and per-physics-tick task metrics; no planner changes."""
import hashlib
import math

import mujoco
import numpy as np

from experiments.adaptive_reach.closed_loop import make_plant
from experiments.scout_mujoco.run import endpoint


LIMITS = dict(position_m=.12, heading_rad=.15, speed_mps=.15, yaw_rate_radps=.15)


class Probe:
    def __init__(self, model):
        self.robot = make_plant(model)
        self.dt = self.robot.dt
        self.manifest = self.robot.manifest
        if self.dt != .002:
            raise ValueError("The frozen protocol requires the original 2 ms plant")

    def reset(self, case):
        r = self.robot
        r.reset(*case["pose"])
        v = case["speed_mps"]
        yaw = case["pose"][2]
        left, right = case["wheel_speeds_mps"]
        if left != v or right != v:
            raise ValueError("This design initializes straight body/wheel motion only")
        adr = int(r.model.joint("base").dofadr[0])
        r.data.qvel[adr:adr+3] = [v*math.cos(yaw), v*math.sin(yaw), 0.]
        r.data.qvel[adr+3:adr+6] = 0.
        r.data.qvel[r._wheels] = np.repeat([left, right], 2)/r.radius
        r.data.ctrl[r._drives] = np.repeat([left, right], 2)/r.radius
        mujoco.mj_forward(r.model, r.data)
        self.initial = {k: getattr(r.data, k).tolist() for k in ("qpos", "qvel", "ctrl")}
        self.initial["observation"] = r.observe().tolist()
        if not np.allclose(r.observe(), [*case["pose"], left, right], rtol=0, atol=1e-12):
            raise ValueError("Requested initial pose or encoder speed was not installed")
        if abs(r.body_speed()-v) > 1e-12 or abs(r.body_yaw_rate()) > 1e-12:
            raise ValueError("Requested physical initial velocity was not installed")
        self.tick = 0
        self.cost = 0.
        self.command_excess = self.speed_excess = self.accel_excess = 0.
        self.last_bad = -1
        self.trace = hashlib.sha256()
        self.command_trace = hashlib.sha256()
        self._sample()

    def observe(self):
        return self.robot.observe()

    def _sample(self):
        obs = self.observe()
        end = endpoint(self.robot)
        sample = np.r_[obs, end["speed_mps"], end["yaw_rate_radps"]]
        if not np.isfinite(sample).all():
            raise FloatingPointError("Nonfinite physical state")
        self.last_observation = obs.tolist()
        self.last_qpos = self.robot.data.qpos.tolist()
        self.last_qvel = self.robot.data.qvel.tolist()
        self.trace.update(np.asarray(sample, dtype="<f8").tobytes())
        if not all(end[k] <= limit for k, limit in LIMITS.items()):
            self.last_bad = self.tick
        self.speed_excess = max(self.speed_excess, float(np.max(np.abs(obs[3:])))-.75)
        self.last_endpoint = end
        return obs

    @staticmethod
    def stage_cost(obs, command):
        # Common physical evaluation, NOT the horizon-dependent local QP cost
        # and NOT a measurement of electrical energy. Fixed weights are shared.
        yaw = math.remainder(float(obs[2]), 2*math.pi)
        return .5*(2.*float(obs[:2] @ obs[:2]) + .4*yaw*yaw
                   + .05*float(obs[3:] @ obs[3:])
                   + .035*float(command @ command))

    def step(self, command, ticks):
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all() or ticks < 0:
            raise ValueError("Invalid applied command or duration")
        self.command_excess = max(self.command_excess, float(np.max(np.abs(command)))-.75)
        for _ in range(ticks):
            before = self.observe()
            self.cost += self.dt*self.stage_cost(before, command)
            self.command_trace.update(np.asarray(command, dtype="<f8").tobytes())
            self.robot.step(command, 1)
            self.tick += 1
            if not math.isclose(self.robot.data.time, self.tick*self.dt, rel_tol=0., abs_tol=1e-9):
                raise FloatingPointError("Physics clock reset or diverged")
            after = self._sample()
            accel = float(np.max(np.abs(after[3:]-before[3:])))/self.dt
            self.accel_excess = max(self.accel_excess, accel-1.)

    def result(self, planning_ok=True):
        settled = (self.last_bad+1)*self.dt
        if self.last_bad == self.tick or not planning_ok:
            settled = None
        return dict(ending=self.last_endpoint.copy(), execution_cost=self.cost,
                    settled_s=settled, restricted_settle_s=8. if settled is None else settled,
                    applied_command_excess=max(0., self.command_excess),
                    max_wheel_speed_excess=max(0., self.speed_excess),
                    max_wheel_acceleration_excess=max(0., self.accel_excess),
                    physics_trace_sha256=self.trace.hexdigest(),
                    applied_trace_sha256=self.command_trace.hexdigest(),
                    physics_ticks=self.tick, last_observation=self.last_observation,
                    final_qpos=self.last_qpos, final_qvel=self.last_qvel)

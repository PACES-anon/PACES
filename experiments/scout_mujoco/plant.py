"""MuJoCo Scout Mini plant with contacts, encoder speeds, and ground-truth pose."""
import hashlib
import json
import math
from operator import index
from pathlib import Path

import mujoco
import numpy as np


class Plant:
    def __init__(self, model_path):
        path = Path(model_path)
        if path.is_dir():
            path = path/"model.xml"
        self.manifest = json.loads(path.with_name("manifest.json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["xml_sha256"]:
            raise ValueError("MJCF does not match the manifest")
        for name, digest in self.manifest["obj_sha256"].items():
            if hashlib.sha256((path.parent/name).read_bytes()).hexdigest() != digest:
                raise ValueError("Converted mesh does not match manifest: "+name)
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.radius = self.manifest["wheel_radius_m"]
        self.dt = float(self.model.opt.timestep)
        self.base = self.model.body("base_link").id
        joints = ("front_left","rear_left","front_right","rear_right")
        self._wheels = np.array([int(self.model.joint(n+"_wheel").dofadr[0]) for n in joints])
        self._drives = np.array([self.model.actuator(n+"_drive").id for n in joints])
        self._velocity = np.zeros(6)
        mujoco.mj_resetData(self.model,self.data)
        mujoco.mj_step(self.model,self.data,nstep=500)
        self._rest = self.data.qpos.copy()
        self._rest[:2] = 0.
        self.reset(0.,0.,0.)

    def reset(self,x,y,yaw):
        if not np.isfinite([x,y,yaw]).all():
            raise ValueError("pose must be finite")
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:] = self._rest
        self.data.qpos[:2] = (x,y)
        q = self._rest[3:7]
        old_yaw = math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
        d = .5*(yaw-old_yaw)
        turn = np.array([math.cos(d),0.,0.,math.sin(d)])
        mujoco.mju_mulQuat(self.data.qpos[3:7],turn,q)
        mujoco.mj_forward(self.model,self.data)
        return self.observe()

    def observe(self):
        R = self.data.xmat[self.base]
        speeds = self.data.qvel[self._wheels]*self.radius
        return np.array([*self.data.xpos[self.base,:2],math.atan2(R[3],R[0]),
                         (speeds[0]+speeds[1])/2.,(speeds[2]+speeds[3])/2.])

    def step(self,targets_mps,ticks):
        targets=np.asarray(targets_mps,dtype=float)
        ticks=index(ticks)
        if targets.shape != (2,) or not np.isfinite(targets).all() or ticks<0:
            raise ValueError("expected two finite side speeds and a nonnegative tick count")
        self.data.ctrl[self._drives]=np.repeat(targets,2)/self.radius
        if ticks:
            mujoco.mj_step(self.model,self.data,nstep=ticks)
            # mj_step writes qpos/qvel at the new tick, but derived transforms
            # are evaluated earlier in that tick. Refresh before returning pose.
            mujoco.mj_forward(self.model,self.data)

    def body_speed(self):
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,
                                 self.base,self._velocity,0)
        return float(np.linalg.norm(self._velocity[3:5]))

    def body_yaw_rate(self):
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,
                                 self.base,self._velocity,0)
        return float(self._velocity[2])

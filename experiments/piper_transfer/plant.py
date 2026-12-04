"""Torque-driven MuJoCo plant and measurements for the six-axis Fig. 1 transfer."""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

from figure_source.platforms import piper

PLATFORM_DIR = Path(piper.__file__).parent
PHYSICS_DT = 0.002
DURATION = piper.DURATION


class Plant:
    """All moving bodies evolve under mj_step. The open left gripper and right arm have hold servos."""

    def __init__(self):
        self.model = model = piper.add_pads(PLATFORM_DIR / "piper_collision.xml")
        if model.opt.timestep != PHYSICS_DT:
            raise ValueError("Unexpected MuJoCo timestep")

        reference = np.genfromtxt(PLATFORM_DIR / "piper_trace.csv", delimiter=",", names=True)
        times = reference["t_s"]
        if times[0] != 0 or times[-1] != DURATION:
            raise ValueError("The reference must span the registered transfer")
        joint_path = np.column_stack([reference[f"q{i}_rad"] for i in range(1, 7)])
        self.joint_path = CubicSpline(times, joint_path, axis=0, bc_type="clamped")
        self.data = data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, model.key("preview_home").id)

        joints = [model.joint(name).id for name in piper.ARM]
        self.qpos_ids = model.jnt_qposadr[joints]
        self.dof_ids = model.jnt_dofadr[joints]
        self.motor_ids = np.array([model.actuator(name).id for name in piper.ARM])
        if not (np.array_equal(model.actuator_trnid[self.motor_ids, 0], joints)
                and np.all(model.actuator_gear[self.motor_ids, 0] == 1.0)):
            raise ValueError("The left six inputs must be direct joint torques")
        self.torque_limits = model.actuator_ctrlrange[self.motor_ids].copy()
        self.joint_limits = model.jnt_range[joints].copy()
        passive_joints = np.setdiff1d(np.flatnonzero(model.jnt_limited), joints)
        self.parked_positions = model.jnt_qposadr[passive_joints]
        self.parked_joint_limits = model.jnt_range[passive_joints].copy()
        self.parked_motors = np.setdiff1d(np.flatnonzero(model.actuator_ctrllimited), self.motor_ids)
        self.site = model.site("left_grasp_center").id
        self.moving_geoms = np.array([i for i in range(model.ngeom)
                                      if model.geom(i).name.startswith("left_")
                                      and model.geom_group[i] == 3])
        if len(self.moving_geoms) != 10:
            raise ValueError("Expected ten original moving left-arm collision shapes")

        self.arm_geoms = set(self.moving_geoms.tolist())
        right = [model.joint(f"right_joint{i}").id for i in range(1, 7)]
        self.right_qpos = model.jnt_qposadr[right]
        self.right_dofs = model.jnt_dofadr[right]
        self.right_motors = [model.actuator(f"right_joint{i}").id for i in range(1, 7)]
        self.right_home = data.qpos[self.right_qpos].copy()
        self.jaw_holds = []
        for side, opening in (("left", float(reference["jaw7_m"][0])),
                              ("right", float(data.qpos[model.joint("right_joint7").qposadr[0]]))):
            j7, j8 = (model.joint(f"{side}_joint{i}").id for i in (7, 8))
            self.jaw_holds.append((model.actuator(f"{side}_gripper").id, j7, j8, opening))
        data.qpos[self.qpos_ids] = joint_path[0]
        for _, j7, j8, opening in self.jaw_holds:
            data.qpos[model.jnt_qposadr[[j7, j8]]] = [opening, -opening]
        mj.mj_forward(model, data)
        base = model.body("left_piper_base").id
        self.origin = data.xpos[base].copy()
        self.frame = data.xmat[base].reshape(3, 3).copy()
        self.target_rotation = self.frame @ np.diag([-1., 1., -1.])
        self.goal = self.origin + self.frame @ piper.PLACE
        table = model.geom("worktable_top").id
        self.table_top = data.geom_xpos[table, 2] + model.geom_size[table, 2]
        pads = [model.geom(f"{name}_pad_top").id for name in ("pick", "place")]
        self.pad_top = max(data.geom_xpos[i, 2] + model.geom_size[i, 1] for i in pads)

        self._mass = np.empty((model.nv, model.nv))
        data.ctrl[self.motor_ids] = data.qfrc_bias[self.dof_ids]
        self._hold_background()
        mj.mj_forward(model, data)

    def _hold_background(self):
        """Park the partner with joint PD plus bias torque; opposed jaw 8 moves with jaw 7."""
        m, d = self.model, self.data
        d.ctrl[self.right_motors] = (d.qfrc_bias[self.right_dofs] + 26.*(self.right_home-d.qpos[self.right_qpos])
                                     - 4.*d.qvel[self.right_dofs])
        for actuator, j7, j8, opening in self.jaw_holds:
            dof7, dof8 = m.jnt_dofadr[[j7, j8]]
            aperture_error = opening - d.qpos[m.jnt_qposadr[j7]]
            d.ctrl[actuator] = (d.qfrc_bias[dof7] - d.qfrc_bias[dof8]
                                + 80.*aperture_error - 4.*d.qvel[dof7])

    def reference(self, times):
        """Spline through the archived IK angles, with zero velocity on both endpoint holds."""
        t = np.clip(np.asarray(times, dtype=float), 0., DURATION)
        moving = (t > 0.) & (t < DURATION)
        return self.joint_path(t), np.where(moving[..., None], self.joint_path(t, 1), 0.)

    def observe(self):
        return self.data.qpos[self.qpos_ids].copy(), self.data.qvel[self.dof_ids].copy()

    def frozen_dynamics(self):
        """M qdd = torque - bias - diag(damping) qdot, before contact and dry friction."""
        mj.mj_fullM(self.model, self.data, self._mass)
        return (self._mass[np.ix_(self.dof_ids, self.dof_ids)].copy(),
                self.data.qfrc_bias[self.dof_ids].copy(),
                self.model.dof_damping[self.dof_ids].copy())

    def step(self, torque):
        tau = np.asarray(torque, dtype=float)
        if tau.shape != (6,) or not np.isfinite(tau).all():
            raise ValueError("Expected six finite commanded joint torques")
        self._hold_background()
        self.data.ctrl[self.motor_ids] = tau
        mj.mj_step(self.model, self.data)
        # Forward updates TCP, inertia and contacts to the newly integrated state.
        mj.mj_forward(self.model, self.data)
        return self.sample()

    def sample(self):
        """Count out-of-range samples by strict comparisons, including raw pre-clamp inputs."""
        m, d = self.model, self.data
        q, dq = self.observe()
        tcp = d.site_xpos[self.site]
        twist = np.empty(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_SITE, self.site, twist, 0)
        t = float(d.time)
        target = self.origin + self.frame @ piper.cartesian_target(np.clip(t/DURATION, 0., 1.))
        rotation = d.site_xmat[self.site].reshape(3, 3)
        error = piper.orientation_error(self.target_rotation, rotation)
        bottom = min(piper.bottom_height(m, d, i) for i in self.moving_geoms)
        pairs = {tuple(sorted((int(c.geom1), int(c.geom2)))) for c in d.contact}
        arm_pairs = sum((a in self.arm_geoms or b in self.arm_geoms) for a, b in pairs)
        tau = d.ctrl[self.motor_ids]
        parked = d.qpos[self.parked_positions]
        bounds = self.parked_joint_limits
        controls_outside = ((d.ctrl < m.actuator_ctrlrange[:, 0]) | (d.ctrl > m.actuator_ctrlrange[:, 1]))
        return {
            "t_s": t, "q_rad": q.tolist(), "dq_rad_s": dq.tolist(),
            "torque_nm": tau.tolist(), "applied_torque_nm": d.actuator_force[self.motor_ids].tolist(),
            "tcp_world_m": tcp.tolist(), "target_world_m": target.tolist(),
            "tracking_error_m": float(np.linalg.norm(tcp-target)),
            "goal_error_m": float(np.linalg.norm(tcp-self.goal)),
            "orientation_error_rad": float(np.linalg.norm(error)),
            "tcp_speed_m_s": float(np.linalg.norm(twist[3:])),
            "max_joint_speed_rad_s": float(np.max(np.abs(dq))),
            "table_clearance_m": float(bottom-self.table_top),
            "pad_plane_clearance_m": float(bottom-self.pad_top),
            "joint_limit_violation": bool(np.any((q < self.joint_limits[:, 0]) | (q > self.joint_limits[:, 1]))),
            "torque_limit_violation": bool(np.any(controls_outside[self.motor_ids])),
            "other_joint_limit_violation": bool(np.any((parked < bounds[:, 0]) | (parked > bounds[:, 1]))),
            "other_ctrl_limit_violation": bool(np.any(controls_outside[self.parked_motors])),
            "collision": bool(arm_pairs),
            "arm_contact_pairs": arm_pairs, "background_contact_pairs": len(pairs)-arm_pairs,
            "table_clearance_violation": bool(bottom <= self.table_top),
            "pad_plane_clearance_violation": bool(bottom <= self.pad_top),
        }

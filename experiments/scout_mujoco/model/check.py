"""Independent frame checks and deterministic off-benchmark pulses on the four-wheel plant."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plant import Plant


def rpy(angles):
    """Fixed-axis rotations as defined by URDF."""
    r,p,y = angles
    cr,cp,cy = np.cos((r,p,y))
    sr,sp,sy = np.sin((r,p,y))
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def dae_points(file):
    doc = ET.parse(file)
    xyz = []
    for mesh in doc.findall(".//{*}geometry/{*}mesh"):
        vertex_positions = mesh.find("{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
        positions = mesh.find(f"{{*}}source[@id='{vertex_positions}']/{{*}}float_array")
        xyz.append(np.fromstring(positions.text,sep=" ").reshape(-1,3))
    return np.vstack(xyz)


def frame_check(model, source):
    """Compare raw DAE points under URDF rotations with MuJoCo's compiled meshes at q=0."""
    pkg = source/"scout/scout_description"
    source_root = ET.parse(pkg/"urdf/mini.xacro")
    chassis = dae_points(pkg/"meshes/scout_mini_base_link2.dae")
    wheel = dae_points(pkg/"meshes/wheel.dae")
    props = {e.get("name"):float(e.get("value")) for e in source_root.findall("{*}property")}
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = data.xpos[model.body("base_link").id]
    frames = []
    for role in ("collision", "visual"):
        o = source_root.find(f"link[@name='base_link']/{role}/origin")
        R = rpy(np.fromstring(o.get("rpy"),sep=" "))
        frames.append(("chassis_"+role,chassis@R.T+base))
    max_wheel_axis_err = 0.
    for i in range(1,5):
        instance = source_root.find(f"{{*}}scout_mini_wheel_{i}")
        loc = instance.get("wheel_prefix")
        o = instance.find("origin")
        R = rpy(np.fromstring(o.get("rpy"),sep=" "))
        offset = [props["wheelbase"]/2*(1 if loc.startswith("front") else -1),
                  props["track"]/2*(1 if loc.endswith("left") else -1),
                  props["wheel_vertical_offset"]+(0 if loc.endswith("left") else .001)]
        frames.append((loc+"_tire",wheel@R.T+base+offset))
        macro = ET.parse(pkg/f"urdf/scout_mini_wheel_{i}.xacro")
        axis = np.fromstring(macro.find(".//joint/axis").get("xyz"),sep=" ")
        j = model.joint(loc+"_wheel").id
        err = float(np.max(np.abs(data.xaxis[j]-R@axis)))
        max_wheel_axis_err = max(max_wheel_axis_err,err)
        assert data.xaxis[j,1] > .999
    errors = {}
    for name, expected in frames:
        g = model.geom(name).id
        mesh = model.geom_dataid[g]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        actual = model.mesh_vert[start:start+count]@data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g]
        errors[name] = max(float(np.max(np.abs(op(actual,axis=0)-op(expected,axis=0)))) for op in (np.max,np.min))
    assert max(errors.values()) < 1.e-6 and max_wheel_axis_err < 1.e-10
    return dict(mesh_aabb_max_error_m=errors, hinge_axis_max_error=max_wheel_axis_err)


def pulse(plant, left, right):
    plant.reset(0.,0.,0.)
    samples = []
    for _ in range(300):
        plant.step((left,right),5)
        obs = plant.observe()
        samples.append([plant.data.time, *obs[3:], plant.body_speed(), plant.body_yaw_rate()])
    samples = np.array(samples)
    means = samples[-100:].mean(axis=0)
    is_turn = left != right
    is_straight = left == right and left != 0
    # This reports a crossing time even if a short initial slip overshoots.
    first_crossing = lambda y: float(samples[np.flatnonzero(y >= (1.-math.exp(-1))*y[-100:].mean())[0],0])
    wheel_lag = first_crossing(abs(samples[:,1:3].mean(axis=1))) if is_straight else None
    body_lag = first_crossing(samples[:,3]) if is_straight else None
    return dict(command_mps=[left,right], final_pose=plant.observe()[:3].tolist(),
                mean_left_mps=means[1], mean_right_mps=means[2], mean_body_speed_mps=means[3],
                mean_yaw_rate_rps=means[4], yaw_over_encoder_difference_per_m=means[4]/(means[2]-means[1]) if is_turn else None,
                effective_track_m=(means[2]-means[1])/means[4] if is_turn else None,
                wheel_speed_step_t63_s=wheel_lag, body_speed_step_t63_s=body_lag)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True,type=Path)
    ap.add_argument("--source",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args = ap.parse_args()
    plant = Plant(args.model)
    metrics = frame_check(plant.model,args.source)
    trials = {name:pulse(plant,*u) for name,u in (("zero",(0,0)),("forward",(.3,.3)),("reverse",(-.3,-.3)),
               ("turn_left",(-.2,.2)),("turn_right",(.2,-.2)),("arc_left",(.15,.4)),("arc_right",(.4,.15)))}
    result = dict(mujoco=mujoco.__version__,dt_s=plant.dt,settle_s=1,pulse_s=3,mean_window_s=[2,3],
                  sample_period_s=5*plant.dt,mesh_sha256=plant.manifest["obj_sha256"],
                  mjcf_sha256=plant.manifest["xml_sha256"],frame=metrics,probes=trials)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(trials,indent=2))


if __name__=="__main__":
    main()

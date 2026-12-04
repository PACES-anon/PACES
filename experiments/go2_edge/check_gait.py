"""Developer-only gait transfer check on one offset outside the registered starts.

Use deterministic 4 ms publication delay and a 5 ms software consumer. This
does not measure Jetson wall time. The zero-input run overrides only consumption.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from . import course_run as cr
from . import plan


def trial(folder,method,zero):
    cr.verify_assets(folder)
    offset=np.array([.018,-.025,.018])
    plant=cr.Plant(folder,offset)
    xy0=plant.data.qpos[:2].copy()
    rows=[]; ctrl=[]; applied=[]; forces=[]; contacts=[]; n=17500
    vel=(0.,0.,0.); active=None; pending=None; control=0
    shape_hash=hashlib.sha256()
    for k in range(n):
        t=k*.002
        rows.append(plant.data.qpos.copy())
        if k%100==0:
            result=plan.plan(method,plant.observe(),t,vel)
            pending=k,result["queue"]
        if k*2>=control:
            if pending is not None and 2*pending[0]+4<=control:
                active=pending; pending=None
            index=(control-2*active[0])//50 if active else -1
            vel=active[1][index] if active and 0<=index<len(active[1]) and not zero else (0.,0.,0.)
            control+=5
        cm,tq,hit=plant.step(t,vel)
        shape_hash.update(plant.target.u.astype("<f8").tobytes())
        ctrl.append(cm); forces.append(tq); contacts.append(hit);applied.append(vel)
    rows.append(plant.data.qpos.copy());q=np.array(rows)
    arr=dict(qpos=q,base_xy_m=q[:,:2],time_s=np.arange(n+1)*.002,ctrl_Nm=np.array(ctrl),
             torque_Nm=np.array(forces),nonfoot_contacts=np.array(contacts))
    if zero:
        assert np.count_nonzero(applied)==0 and np.count_nonzero(plant.target.u)==0
    stats=cr.course_metrics(plant,arr,35.)
    return dict(offset=list(offset),method=method,zero_control=zero,assumed_publication_ms=4,
                source_sha256=cr.digest(Path(cr.__file__)),plan_sha256=cr.digest(Path(plan.__file__)),
                gait_velocity_sha256=shape_hash.hexdigest(),
                measured_max_displacement_from_start_m=float(np.linalg.norm(q[:,:2]-xy0,axis=1).max()),
                **stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True); parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--method",choices=("paces","fixed","full"),default="paces")
    parser.add_argument("--zero",action="store_true")
    a=parser.parse_args()
    result=trial(a.model,a.method,a.zero)
    with a.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps(result))

"""Free-base Go2 walking in MuJoCo, using world-frame foot placement and motor torques."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

PERIOD = 35.
DT = .002
SETTLE = 1.15
STRIDE = .72
DUTY = .77
OFFSETS = np.array([0., .5, .75, .25])
LEGS = ("FL", "FR", "RL", "RR")
HIPS = np.array([[.1934,.0465], [.1934,-.0465], [-.1934,.0465], [-.1934,-.0465]])
SOLE = HIPS.copy()
SOLE[:,1] += np.sign(SOLE[:,1])*.10


def rotation(yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def course(t):
    s=np.clip(t/PERIOD,0.,1.)
    x=4.25*s-2.125
    angle=2*np.pi*s-.15*np.pi
    y=.37*x+1.11*np.sin(angle)
    derivative=np.array([4.25, .37*4.25+2*np.pi*1.11*np.cos(angle)])
    velocity=derivative/PERIOD if 0<t<PERIOD else np.zeros(2)
    return np.array([x,y]), np.arctan2(derivative[1],derivative[0]), velocity


def footprints_at(t):
    xy,yaw,_=course(t)
    return xy+SOLE@rotation(yaw).T


def inverse_legs(foot, xy, yaw):
    relative=(foot[:,:2]-xy)@rotation(yaw)-HIPS
    x,y=relative.T
    z=foot[:,2]-.300
    side=.0955*np.sign(HIPS[:,1])
    depth=np.sqrt(np.maximum(.005,y*y+z*z-side*side))
    abduction=np.arctan2(y,-z)-np.arctan2(side,depth)
    knee=-2*np.arccos(np.clip(np.hypot(x,depth)/.426,.01,.999))
    thigh=np.arctan2(-x,depth)-knee/2
    return np.column_stack((abduction,thigh,knee)).ravel()


def cross_matrix(x):
    return np.array([[0.,-x[2],x[1]],[x[2],0.,-x[0]],[-x[1],x[0],0.]])


def setup(folder):
    tree=ET.parse(folder/"go2.xml")
    root=tree.getroot()
    root.find("compiler").set("meshdir",str((folder/"assets").resolve()))
    ET.SubElement(root.find("worldbody"),"geom",dict(name="ground",type="plane",size="0 0 .1",friction=".9 .01 .001",group="5"))
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    model.opt.timestep=DT
    feet=np.array([model.geom(k).id for k in LEGS])
    model.geom_solref[feet]=[.007,1.]
    model.geom_solimp[feet,:3]=[.96,.995,.001]
    return model,feet


class Gait:
    def __init__(self,model,feet):
        self.radii=model.geom_size[feet,0].copy()
        self.stance=np.column_stack((footprints_at(0),self.radii))
        self.liftoff=self.stance.copy()
        self.touchdown=self.stance.copy()
        self.previous=np.ones(4,dtype=bool)
        self.mass=model.body_mass.sum()

    def targets(self,t,actual):
        phase=(max(t,0)/STRIDE+OFFSETS)%1.
        on=phase<DUTY if t>=0 else np.ones(4,dtype=bool)
        for i in np.flatnonzero(self.previous & ~on):
            self.liftoff[i]=actual[i]
            self.touchdown[i,:2]=footprints_at(t+STRIDE*(1-phase[i]+DUTY/2))[i]
        self.stance[~self.previous & on]=self.touchdown[~self.previous & on]
        self.previous=on.copy()
        u=np.clip((phase-DUTY)/(1-DUTY),0.,1.)
        blend=(u**3*(10-15*u+6*u*u))[:,None]
        foot=np.where(on[:,None],self.stance,(1-blend)*self.liftoff+blend*self.touchdown)
        foot[:,2]+=.045*np.sin(np.pi*u)**2*~on
        return on,foot

    def command(self,m,d,t,feet,jacobians):
        pos,yaw,vel=course(t)
        yaw_rate=(course(t+DT)[1]-course(t-DT)[1])/(2*DT)
        foot=d.geom_xpos[feet]
        on,targets=self.targets(t,foot)
        joint= inverse_legs(targets,pos,yaw)
        cur=d.xmat[m.body("base").id].reshape(3,3)
        expected=np.eye(3);expected[:2,:2]=rotation(yaw)
        error=.5*sum(np.cross(a,b) for a,b in zip(cur.T,expected.T))
        force=self.mass*np.r_[7*(pos-d.qpos[:2])+3.1*(vel-d.qvel[:2]),9.81+110*(.30-d.qpos[2])-14*d.qvel[2]]
        moment=np.array([42.,52.,22.])*error+np.array([3.,4.,2.3])*(np.array([0.,0.,yaw_rate])-cur@d.qvel[3:6])
        active=np.flatnonzero(on)
        moment_arms=[cross_matrix(foot[i]-d.subtree_com[1]) for i in active]
        mapping=np.vstack((np.tile(np.eye(3),(1,len(active))),np.hstack(moment_arms)))
        support=(mapping.T@np.linalg.solve(mapping@mapping.T+.001*np.eye(6),np.r_[force,moment])).reshape(-1,3)
        support[:,2]=np.clip(support[:,2],0,180)
        torque=(115*(joint-d.qpos[7:])-2.8*d.qvel[6:]+d.qfrc_bias[6:]).reshape(4,3)
        for i,grf in zip(active,support):
            mj.mj_jacGeom(m,d,jacobians[i],None,feet[i])
            torque[i]-=.25*jacobians[i][:,6+3*i:9+3*i].T@grf
        d.ctrl[:]=np.clip(torque.ravel(),m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
        return pos


def physical_observation(m,d,feet,floor,foot_mesh,vertices,jac):
    """Force, tangential material speed and clearance from one forward solve."""
    force=np.zeros(4); slip=np.zeros(4); touches=np.full((4,3),np.nan)
    nonfoot=0
    for j in range(d.ncon):
        contact=d.contact[j]
        pair=(contact.geom1,contact.geom2)
        if floor not in pair:
            continue
        other=pair[pair.index(floor)^1]
        index=np.flatnonzero(feet==other)
        wrench=np.zeros(6)
        mj.mj_contactForce(m,d,j,wrench)
        if not len(index):
            nonfoot+=int(wrench[0]>.1)
            continue
        i=index[0]
        if wrench[0]<=0:
            continue
        mj.mj_jac(m,d,jac,None,contact.pos,m.geom_bodyid[other])
        contact_velocity=jac@d.qvel
        slip[i]+=wrench[0]*np.linalg.norm(contact_velocity[:2])
        force[i]+=wrench[0]
        touches[i]=contact.pos
    np.divide(slip,force,out=slip,where=force>0)
    visual_z=np.array([d.geom_xpos[g,2]+np.min(vertices @ d.geom_xmat[g].reshape(3,3)[2]) for g in foot_mesh])
    return force,slip,touches,nonfoot,visual_z


def panel_frames(q,loads):
    """Select equally spaced poses with at least two load-bearing feet."""
    pose_count = 18
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1))]
    support = np.flatnonzero((loads >= 5.).sum(axis=1) >= 2)
    if len(support) < pose_count:
        raise ValueError(f"Fewer than {pose_count} samples have at least two load-bearing feet")
    targets = np.linspace(.02, .981, pose_count) * arc[-1]
    supported_arc = arc[support]
    selected = np.array([support[np.argmin(np.abs(supported_arc - target))] for target in targets])
    if np.any(np.diff(selected) <= 0):
        raise ValueError("The nearest supported states must be distinct and ordered")
    return selected


def verify_trace(folder,trace):
    """Independently rebuild pictured positions and ground reactions at the saved tick."""
    m,feet=setup(folder); d=mj.MjData(m); floor=m.geom("ground").id
    max_spatial=max_force=0.
    with np.load(trace,allow_pickle=False) as data:
        ids=panel_frames(data["qpos"],data["normal_force"])
        if not np.array_equal(ids,data["panel_indices"]):raise ValueError("Frame selection changed")
        q=data["qpos"]; ctrl=data["control_Nm"]; velocity=data["panel_qvel"]; warm=data["panel_qacc_warmstart"]
        feet_xyz=data["foot_xyz"];loads=data["normal_force"]
        for j,k in enumerate(ids):
            d.qpos[:]=q[k];d.qvel[:]=velocity[j];d.qacc_warmstart[:]=warm[j];d.ctrl[:]=ctrl[k]
            mj.mj_forward(m,d); force=np.zeros(4)
            for ci in range(d.ncon):
                c=d.contact[ci];pair=(c.geom1,c.geom2)
                if floor not in pair:continue
                leg=np.flatnonzero(feet==pair[pair.index(floor)^1])
                if len(leg):
                    wrench=np.zeros(6);mj.mj_contactForce(m,d,ci,wrench);force[leg[0]]+=max(wrench[0],0.)
            max_spatial=max(max_spatial,float(np.abs(d.geom_xpos[feet]-feet_xyz[k]).max()))
            max_force=max(max_force,float(np.abs(force-loads[k]).max()))
    if max_spatial>1e-11 or max_force>1e-7:
        raise ValueError(f"Forward check failed, {max_spatial} m and {max_force} N")
    return dict(max_foot_position_difference_m=max_spatial,max_normal_force_difference_N=max_force)


def simulate(folder,trace):
    m,feet=setup(folder); d=mj.MjData(m);gait=Gait(m,feet)
    xy,yaw,_=course(0)
    d.qpos[:3]=[*xy,.300];d.qpos[3:7]=[np.cos(yaw/2),0,0,np.sin(yaw/2)]
    d.qpos[7:]=inverse_legs(gait.stance,xy,yaw)
    meshid=m.mesh("foot").id
    foot_mesh=[next(i for i in range(m.ngeom) if m.geom_type[i]==mj.mjtGeom.mjGEOM_MESH and
                    m.geom_bodyid[i]==m.geom_bodyid[f] and m.geom_dataid[i]==meshid) for f in feet]
    start=m.mesh_vertadr[meshid];n=m.mesh_vertnum[meshid]
    vertices=m.mesh_vert[start:start+n].astype(float)
    vertices=vertices[ConvexHull(vertices).vertices]
    floor=m.geom("ground").id; jac=np.empty((3,m.nv)); joints=np.empty((4,3,m.nv))
    scores={k:[] for k in ("time_s","qpos","reference_xy","foot_xyz","normal_force","contact_xyz","contact_slip_m_s",
                            "visual_foot_lowest_m","control_Nm","nonfoot_floor","motor_joint_margin_rad","tilt_deg","qvel","qacc_warmstart")}
    # Split-step ordering puts position, contact velocity, applied torque and solved
    # reaction forces at the same instant, before integrating the following interval.
    for k in range(round((SETTLE+PERIOD)/DT)+1):
        t=k*DT-SETTLE
        mj.mj_forward(m,d)
        ref=gait.command(m,d,t,feet,joints)
        mj.mj_forward(m,d)
        if t>=0.:
            f,v,contacts,nonfoot,low=physical_observation(m,d,feet,floor,foot_mesh,vertices,jac)
            margin=np.minimum(d.qpos[7:]-m.jnt_range[1:,0],m.jnt_range[1:,1]-d.qpos[7:])
            tilt=np.rad2deg(np.arccos(np.clip(d.xmat[1,8],-1,1)))
            values=(t,d.qpos.copy(),ref,d.geom_xpos[feet].copy(),f,contacts,v,low,d.ctrl.copy(),nonfoot,margin,tilt,d.qvel.copy(),d.qacc_warmstart.copy())
            for key,value in zip(scores,values):scores[key].append(value)
        mj.mj_step(m,d)
    data={key:np.array(value) for key,value in scores.items()}
    feet_xyz=data["foot_xyz"];f=data["normal_force"];v=data["contact_slip_m_s"]
    err=np.linalg.norm(data["qpos"][:,:2]-data["reference_xy"],axis=1)
    sole=feet_xyz[:,:,2]-gait.radii
    actual=f>=5.
    stance=[]; swing=[]
    for i in range(4):
        edges=np.diff(np.r_[False,actual[:,i],False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if b-a>=15:stance.append(float(np.sum(v[a:b,i])*DT))
        edges=np.diff(np.r_[False,~actual[:,i],False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if a and b<len(f) and b-a>=25:swing.append(float(sole[a:b,i].max()))
    error=float(err.max())
    stats=dict(dt_s=DT,samples=len(f),course_duration_s=PERIOD,planar_tracking_rms_m=float(np.sqrt(np.mean(err**2))),
               max_planar_reference_error_m=error, nonfoot_loaded_floor_contacts=int(data["nonfoot_floor"].sum()),
               max_body_tilt_deg=float(data["tilt_deg"].max()),minimum_base_height_m=float(data["qpos"][:,2].min()),
               minimum_joint_limit_margin_rad=float(data["motor_joint_margin_rad"].min()),
               peak_actuator_torque_ratio=float(np.max(np.abs(data["control_Nm"])/m.actuator_ctrlrange[:,1])),
               max_foot_collision_penetration_mm=float(np.maximum(-sole,0.).max()*1000),
               max_mesh_foot_penetration_mm=float(np.maximum(-data["visual_foot_lowest_m"],0.).max()*1000),
               airborne_samples_at_0p1_N=int((f.max(axis=1)<=.1).sum()),single_or_more_loaded_percent=float(100*actual.any(axis=1).mean()),
               stance_windows_at_least_30ms=len(stance),stance_surface_slip_mm_median_p95_max=(1000*np.percentile(stance,[50,95,100])).tolist(),
               peak_clearance_mm_min_median_max_for_swings_at_least_50ms=(1000*np.percentile(swing,[0,50,100])).tolist(),
               foot_order=list(LEGS),stride_period_s=STRIDE,duty_factor=DUTY,foot_radius_m=gait.radii.tolist())
    if error>.45 or stats["nonfoot_loaded_floor_contacts"] or stats["minimum_joint_limit_margin_rad"]<0:
        raise RuntimeError(f"Walking diagnostics failed: {stats}")
    # Keep full-rate force, foot positions and slip so touchdown/sliding can be verified.
    data["foot_radius"]=gait.radii
    ids=panel_frames(data["qpos"],f)
    data["panel_indices"]=ids
    data["panel_qvel"]=data.pop("qvel")[ids]
    data["panel_qacc_warmstart"]=data.pop("qacc_warmstart")[ids]
    np.savez_compressed(trace,**data)
    stats["pictured_state_check"]=verify_trace(folder,trace)
    stats["pictured_time_s"]=data["time_s"][ids].tolist()
    stats["pictured_loaded_feet_at_5N"]=actual[ids].sum(axis=1).tolist()
    trace.with_name("go2_contact_summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    return stats

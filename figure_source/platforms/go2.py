"""Render equal-scale Unitree Go2 meshes on a simulated contact-supported walking course."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ELEVATION = np.deg2rad(30.)
AZIMUTH = np.deg2rad(-5.)
RIGHT = np.array([np.cos(AZIMUTH), np.sin(AZIMUTH), 0.])
FAR = np.array([-np.sin(AZIMUTH), np.cos(AZIMUTH), 0.])
VERTICAL = np.array([0.,0.,1.])
UP = np.sin(ELEVATION)*FAR + np.cos(ELEVATION)*VERTICAL
OUT = -np.cos(ELEVATION)*FAR + np.sin(ELEVATION)*VERTICAL
FIELD = 1.07
CENTER_Z = .22


def model_files(folder):
    manifest = json.loads((HERE / "go2_assets.json").read_text())
    for name, expected in manifest["sha256"].items():
        path = folder / name
        if not path.is_file():
            with urlopen(manifest["source"] + name, timeout=90) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f"Downloaded mesh differs: {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model file: {name}")
    return mujoco.MjModel.from_xml_path(str(folder / "go2.xml"))


def sprites(model, qposes):
    px=272
    data = mujoco.MjData(model)
    model.vis.global_.offwidth=model.vis.global_.offheight=px
    model.vis.headlight.ambient[:] = .48
    model.vis.headlight.diffuse[:] = .64
    model.vis.headlight.specular[:] = .08
    option=mujoco.MjvOption()
    option.geomgroup[:]=0;option.geomgroup[2]=1
    with mujoco.Renderer(model,height=px,width=px) as renderer:
        for q in qposes:
            data.qpos[:] = q;data.qpos[:2]=0
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,scene_option=option)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            for camera in renderer.scene.camera:
                camera.orthographic=1
                camera.pos[:] = np.array([0.,0.,CENTER_Z])+2*OUT
                camera.forward[:] = -OUT;camera.up[:] = UP
                camera.frustum_center=0.;camera.frustum_width=FIELD/2
                camera.frustum_bottom=-FIELD/2;camera.frustum_top=FIELD/2
                camera.frustum_near=.1;camera.frustum_far=4.
            rgb=renderer.render().copy()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
            renderer.disable_segmentation_rendering()
            mask = segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)
            if not mask.any(): raise ValueError("Missing Go2 geometry")
            yield rgb, mask


def support_prints(xyz, loads):
    """One mark per measured touchdown, merging local pressure chatter per foot."""
    result = []
    for leg in range(4):
        on = loads[:,leg] >= 5.
        edges = np.diff(np.r_[False,on,False].astype(int))
        last = None
        for first, after in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            if after-first < 15:
                continue
            point = np.median(xyz[first:after,leg,:2],axis=0)
            if last is None or np.linalg.norm(point-last) > .052:
                result.append(point)
                last = point
    return np.array(result)


def render(model, trace, path):
    with np.load(trace,allow_pickle=False) as data:
        q, contacts, loads = data["qpos"], data["contact_xyz"], data["normal_force"]
    from figure_source.platforms.go2_contact import panel_frames
    selected=panel_frames(q,loads)
    poses=q[selected]
    anchors = {0, len(poses) // 2, len(poses) - 1}
    tiles=list(sprites(model,poses))
    prints=support_prints(contacts,loads)
    def projection(xyz):
        return np.column_stack((xyz@RIGHT,xyz@UP))
    centers=projection(np.c_[poses[:,:2],np.full(len(poses),CENTER_Z)])
    plan_marks=projection(np.c_[prints,np.zeros(len(prints))])
    bounds=[plan_marks]
    for center,(_,mask) in zip(centers,tiles):
        rr,cc=np.where(mask); h,w=mask.shape
        bounds.append(center + FIELD*np.c_[cc/w-.5,.5-rr/h])
    all_points=np.concatenate(bounds)
    lo,hi=all_points.min(axis=0)-.08,all_points.max(axis=0)+.08
    canvas=np.array([1550,830]);scale=min((canvas-24)/(hi-lo))
    def px(points):return (points-(lo+hi)/2)*np.array([scale,-scale])+canvas/2
    scene=Image.new("RGBA",tuple(canvas),(255,255,255,255))
    # A feathered contact strip and a local shadow under each stance locate the
    # pads on the horizontal support plane without adding a wall, horizon or grid.
    ground=Image.new("L",tuple(canvas),0)
    plane=ImageDraw.Draw(ground)
    base_points=projection(np.c_[q[::25,:2],np.zeros(len(q[::25]))])
    plane.line([tuple(a) for a in px(base_points)],fill=120,width=round(.54*scale),joint="curve")
    wash=Image.new("RGBA",tuple(canvas),(228,236,240,255))
    scene=Image.composite(wash,scene,ground.filter(ImageFilter.GaussianBlur(.095*scale)))
    shadows=Image.new("L",tuple(canvas),0); shadow_draw=ImageDraw.Draw(shadows)
    for i, frame in enumerate(selected):
        a,b=px(projection(np.array([[*q[frame,:2],0.]])))[0]
        shadow_draw.ellipse((a-.18*scale,b-.055*scale,a+.18*scale,b+.055*scale),
                            fill=93 if i in anchors else 28)
    shadow_color=Image.new("RGBA",tuple(canvas),(183,199,210,255))
    scene=Image.composite(shadow_color,scene,shadows.filter(ImageFilter.GaussianBlur(.037*scale)))
    draw=ImageDraw.Draw(scene)
    # Circular support pads on the horizontal plane appear as compressed ellipses.
    for point in px(plan_marks):
        dx,dy=.024*scale,.024*scale*np.sin(ELEVATION)
        x,y=point;draw.ellipse((x-dx,y-dy,x+dx,y+dy),fill=(168,184,196,255))
    for i in sorted(anchors):
        frame = selected[i]
        for point in contacts[frame, loads[frame]>=5.]:
            x,y=px(projection(np.array([[point[0],point[1],0.]])))[0]
            dx,dy=.038*scale,.032*scale*np.sin(ELEVATION)
            draw.ellipse((x-dx,y-dy,x+dx,y+dy),fill=(165,182,192,255))
    # Composite the translucent history back to front, then expose the three key poses.
    depth = poses[:, :2] @ FAR[:2]
    for i in sorted(range(len(poses)), key=lambda i: (i in anchors, -depth[i])):
        rgb, mask = tiles[i]
        opacity = 255 if i in anchors else round(.38 * 255)
        tile = Image.fromarray(rgb)
        tile.putalpha(Image.fromarray(mask.astype(np.uint8) * opacity))
        span=round(scale*FIELD)
        tile=tile.resize((span,span),Image.Resampling.LANCZOS)
        u,v=px(centers[i]);scene.alpha_composite(tile,(round(u-span/2),round(v-span/2)))
    rgb=scene.convert("RGB");ys,xs=np.where(np.asarray(rgb).min(axis=2)<245)
    rgb.crop((max(0,xs.min()-14),max(0,ys.min()-14),min(rgb.width,xs.max()+15),min(rgb.height,ys.max()+15))).save(path,dpi=(600,600))
    print("Rendered equal-scale frames",selected,"with measured physical support",[(loads[k]>=5.).sum() for k in selected],"and",len(prints),"touchdown marks.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,default=ROOT/"build/platform-figures/go2-model")
    ap.add_argument("--trace",type=Path,default=HERE/"go2_trace.npz")
    ap.add_argument("--out",type=Path,default=ROOT/"figures/platforms/go2.png")
    ap.add_argument("--simulate",action="store_true")
    ap.add_argument("--verify-contact",action="store_true",help="Recompute contact forces in every displayed state")
    args=ap.parse_args()
    robot=model_files(args.model)
    if args.simulate:
        from figure_source.platforms.go2_contact import simulate
        simulate(args.model,args.trace)
    if args.verify_contact:
        from figure_source.platforms.go2_contact import verify_trace
        print(verify_trace(args.model,args.trace))
    render(robot,args.trace,args.out)

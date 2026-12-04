"""Render the left MineTwin PiPER-L during a joint-limited tabletop transfer."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np


WORLD_HASH = "3e7babfdb8ef0722888c7c4ac1b48ced45ac9d9f6f0976a985e9da9f6c493980"
MANIFEST_HASH = "4316e8ea327eb89ee003bdea0e27eee567dc851c5b6995be0032ae74c466e53c"
ARM_PREVIEW_HASH = "8714e878e83da640dc0f78083e68ae54e08009a96a47781903d73c765debb18b"
DURATION, SAMPLES = 6.0, 241
ARM = [f"left_joint{i}" for i in range(1, 7)]
FINGERS = ["left_joint7", "left_joint8"]
PICK = np.array([.245, -.345, .030])
PLACE = np.array([.280, .315, .030])
SWEEP_START, SWEEP_END = .15, .85
SIDE_BOW, VERTICAL_LIFT, CROWN = .160, .045, .025
EXPOSURE_COUNT = 18
HERO_EXPOSURE = 10
LINEAR = np.arange(256) / 255.
SRGB = np.rint(255 * np.where(LINEAR <= .0031308, 12.92 * LINEAR,
                             1.055 * LINEAR**(1/2.4) - .055)).astype(np.uint8)
TRACE_HEADER = ["t_s", *[f"q{i}_rad" for i in range(1, 7)], "jaw7_m", "jaw8_m",
                "tcp_base_x_m", "tcp_base_y_m", "tcp_base_z_m",
                "tcp_world_x_m", "tcp_world_y_m", "tcp_world_z_m",
                "target_base_x_m", "target_base_y_m", "target_base_z_m",
                "position_error_m", "orientation_error_rad", "table_clearance_m", "pad_clearance_bound_m"]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, *, preview_materials=False):
    source, manifest = root / "physics/world.xml", root / "source-manifest.json"
    if checksum(source) != WORLD_HASH or checksum(manifest) != MANIFEST_HASH:
        raise ValueError("Expected the registered MineTwin dual-PiPER world and source manifest")
    assets = json.loads(Path(__file__).with_name("piper_assets.json").read_text())
    for name, expected in assets.items():
        if checksum(root / name) != expected:
            raise ValueError(f"MineTwin asset checksum mismatch: {name}")
    return add_pads(source, root / "arm-asset.json.gz" if preview_materials else None)


def add_pads(source, preview_asset=None):
    spec = mj.MjSpec.from_file(str(source))
    nominal = spec.compile()
    data = mj.MjData(nominal)
    mj.mj_forward(nominal, data)
    base = nominal.body("left_piper_base").id
    frame = data.xmat[base].reshape(3, 3)
    tabletop = nominal.geom("worktable_top").id
    top = data.geom_xpos[tabletop, 2] + nominal.geom_size[tabletop, 2]
    for tag, target in (("pick", PICK), ("place", PLACE)):
        xy = (data.xpos[base] + frame @ target)[:2]
        # A 104-mm foot supports a 90-mm insert. Both are static physical fixtures.
        for part, r, z, half, color in (
            ("rim", .052, .0025, .0025, [.42,.50,.54,1]),
            ("top", .045, .0055, .0005, [.77,.82,.81,1]),
        ):
            spec.worldbody.add_geom(name=f"{tag}_pad_{part}", type=mj.mjtGeom.mjGEOM_CYLINDER,
                                    size=[r,half,0], pos=[*xy,top+z], rgba=color, group=0)
    if preview_asset is not None:
        add_preview_surfaces(spec, nominal, preview_asset)
    return spec.compile()


def add_preview_surfaces(spec, model, path):
    """Display the exact split normals and material groups used in the MineTwin web preview."""
    if checksum(path) != ARM_PREVIEW_HASH:
        raise ValueError("Expected the registered MineTwin arm-asset.json.gz")
    with gzip.open(path, "rt") as source:
        meshes = json.load(source)["meshes"]
    originals = {g.meshname: g for g in spec.geoms if g.name.startswith("left_") and g.meshname}
    for asset in meshes:
        if "materialGroups" not in asset:
            continue
        name = asset["name"]
        mesh = model.mesh(name).id
        vertices = np.reshape(asset["positions"], (-1,3))
        faces = np.reshape(asset["indices"], (-1,3))
        normals = np.reshape(asset["normals"], (-1,3))
        physical_faces = model.mesh_face[model.mesh_faceadr[mesh]:][:model.mesh_facenum[mesh]]
        physical_vertices = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
        source_faces = np.asarray(asset["triangleSourceIndices"])
        np.testing.assert_array_equal(np.sort(source_faces), np.arange(len(physical_faces)))
        np.testing.assert_array_equal(vertices[faces], physical_vertices[physical_faces[source_faces]])
        # Browser vertices are already in the compiled mesh frame. Undo its principal-axis alignment
        # before the scene compiler computes the independent reference frames of the material groups.
        rotation = np.zeros(9)
        mj.mju_quat2Mat(rotation, model.mesh_quat[mesh])
        vertices = vertices @ rotation.reshape(3,3).T + model.mesh_pos[mesh]
        normals = normals @ rotation.reshape(3,3).T
        original = originals[name]
        for group in asset["materialGroups"]:
            start, end = group["start"], group["start"] + group["count"]
            material = asset["materials"][group["materialIndex"]]
            selected, local_faces = np.unique(faces[start//3:end//3], return_inverse=True)
            local_faces = local_faces.ravel()
            part = f"preview_{name}_{group['materialIndex']}"
            spec.add_mesh(name=part, uservert=vertices[selected].ravel(), usernormal=normals[selected].ravel(),
                          userface=local_faces, userfacenormal=local_faces)
            original.parent.add_geom(name=f"left_{part}", type=mj.mjtGeom.mjGEOM_MESH, meshname=part,
                                     pos=original.pos, quat=original.quat, rgba=material["rgba"],
                                     mass=0., contype=0, conaffinity=0, group=2)
        # Only this display model is altered. Kinematics and contacts are checked in the original model.
        spec.delete(original)


def smoothstep(x):
    t = np.clip(x, 0., 1.)
    return t**3 * (10. - 15.*t + 6.*t*t)


def cartesian_target(t):
    progress = smoothstep((t-SWEEP_START)/(SWEEP_END-SWEEP_START))
    arch = 4.*progress*(1.-progress)
    point = (1.-progress)*PICK + progress*PLACE
    # Bow away from the pedestal. The jaws lift and settle vertically over each pad.
    point[0] += SIDE_BOW * arch
    point[2] += VERTICAL_LIFT * smoothstep(t/.27) * smoothstep((1.-t)/.27) + CROWN * arch
    return point


def orientation_error(target, actual):
    relative = target @ actual.T
    v = .5 * np.array([relative[2,1]-relative[1,2], relative[0,2]-relative[2,0], relative[1,0]-relative[0,1]])
    sine = np.linalg.norm(v)
    angle = np.arctan2(sine, .5*(np.trace(relative)-1))
    if angle > 3.13:
        raise ValueError("IK seed outside the local orientation chart")
    return v if sine <= 1e-12 else (angle/sine)*v


def solve_pose(model, data, idx, dofs, site, target_position, target_rotation):
    linear = np.zeros((3, model.nv))
    angular = np.zeros_like(linear)
    for _ in range(40):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        position = target_position-data.site_xpos[site]
        rotation = orientation_error(target_rotation, data.site_xmat[site].reshape(3,3))
        if np.linalg.norm(position) <= 1e-11 and np.linalg.norm(rotation) <= 1e-11:
            return
        mj.mj_jacSite(model, data, linear, angular, site)
        jac = np.vstack((linear[:,dofs], angular[:,dofs]))
        increment = np.linalg.solve(jac, np.r_[position, rotation])
        data.qpos[idx] += increment / max(1., np.linalg.norm(increment)/.24)
    raise ValueError("The bounded-step pose IK did not reach its registered accuracy")


def bottom_height(model, data, i):
    size = model.geom_size[i]
    zrow = abs(data.geom_xmat[i].reshape(3,3)[2])
    if model.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE:
        below = size[0] + size[1]*zrow[2]
    elif model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
        below = zrow @ size
    else:
        raise ValueError("Unexpected moving collision shape")
    return data.geom_xpos[i, 2] - below


def trajectory(model):
    """Solve full-pose IK, then audit FK, contacts and all moving collision volumes."""
    data = mj.MjData(model)
    joints = [model.joint(name).id for name in ARM + FINGERS]
    idx, limits = model.jnt_qposadr[joints], model.jnt_range[joints]
    dofs = model.jnt_dofadr[joints[:6]]
    base, site = model.body("left_piper_base").id, model.site("left_grasp_center").id
    mj.mj_resetDataKeyframe(model, data, model.key("preview_home").id)
    mj.mj_forward(model, data)
    origin, frame = data.xpos[base].copy(), data.xmat[base].reshape(3,3).copy()
    target_rotation = frame @ np.diag([-1.,1.,-1.])
    table = model.geom("worktable_top").id
    table_z = data.geom_xpos[table,2] + model.geom_size[table,2]
    pad_tops = [model.geom(f"{tag}_pad_top").id for tag in ("pick", "place")]
    pad_z = [data.geom_xpos[i,2] + model.geom_size[i,1] for i in pad_tops]
    if abs(pad_z[0]-pad_z[1]) > 1e-12:
        raise ValueError("Source and destination fixtures must have the same height")
    moving = [g for g in range(model.ngeom) if (model.geom(g).name or "").startswith("left_")
              and model.geom_group[g] == 3]
    if len(moving) != 10:
        raise ValueError("Expected ten original moving collision geoms")
    data.qpos[idx] = [-.65,1.65,-.9,0,.85,-.65,.025,-.025]
    times = np.linspace(0, DURATION, SAMPLES)
    rows = []
    for clock in times:
        target = cartesian_target(clock/DURATION)
        solve_pose(model, data, idx[:6], dofs, site, origin + frame@target, target_rotation)
        mj.mj_forward(model, data)
        q, world = data.qpos[idx].copy(), data.site_xpos[site].copy()
        local = frame.T@(world-origin)
        pos_error = np.linalg.norm(local-target)
        angle_error = np.linalg.norm(orientation_error(target_rotation, data.site_xmat[site].reshape(3,3)))
        bottom = min(bottom_height(model, data, geom) for geom in moving)
        if not np.all((limits[:,0] < q) & (q < limits[:,1])) or data.ncon or bottom <= max(pad_z):
            raise ValueError(f"Limit, contact or fixture-clearance failure at {clock:.3f} s")
        if pos_error > 1e-10 or angle_error > 1e-10:
            raise ValueError(f"Unverified complete pose at {clock:.3f} s")
        rows.append(np.r_[clock, q, local, world, target, pos_error, angle_error, bottom-table_z, bottom-max(pad_z)])
    return np.asarray(rows), idx


def trace_csv(out, rows):
    with out.open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(TRACE_HEADER)
        writer.writerows([[format(v, ".12g") for v in row] for row in rows])


def exposure_indices(xyz):
    """Choose recorded samples closest to 18 evenly spaced grasp-centre arc lengths."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    targets = np.linspace(0., arc[-1], EXPOSURE_COUNT)
    indices = np.abs(arc[:, None] - targets).argmin(axis=0)
    indices[0], indices[-1] = 0, len(arc)-1
    if np.any(np.diff(indices) <= 0):
        raise ValueError("The trace does not resolve the requested distinct exposures")
    return indices


def exposure_opacities():
    """Quiet intermediate poses and periodic stronger silhouettes on the white page."""
    opacity = np.full(EXPOSURE_COUNT, .14)
    opacity[[3, 6, 12, 15]] = .30
    opacity[[0, -1]] = .42
    return opacity


def view_meshes(model):
    base = model.body("left_piper_base").id
    for geom in range(model.ngeom):
        name = model.geom(geom).name or ""
        visible = name.startswith("left_") and model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH
        fixture = (name.startswith(("pick_pad_", "place_pad_")) or name == "left_mount_plate"
                   or (visible and model.geom_bodyid[geom] == base))
        model.geom_group[geom] = 1 if fixture else 2 if visible else 5
        if name == "left_mount_plate":
            model.geom_rgba[geom] = [.77,.79,.79,1.]
    model.light_diffuse[:] = .285
    model.light_specular[:] = .10
    model.vis.headlight.ambient[:] = .27
    model.vis.headlight.diffuse[:] = .42
    model.vis.headlight.specular[:] = .055


def overview_scene(model):
    """Select the left arm, fixtures and paper camera on the MineTwin workbench."""
    view_meshes(model)
    options = mj.MjvOption()
    options.geomgroup[:] = 0
    options.geomgroup[1] = 1
    options.geomgroup[2] = 1
    options.sitegroup[:] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 1.35, 138., -54.
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    base = model.body("left_piper_base").id
    camera.lookat[:] = data.xpos[base] + data.xmat[base].reshape(3,3) @ [.18, .0, .21]
    return data, camera, options


def exposure_layer(renderer, data, camera, options, joints, qpos, *, moving, fixtures):
    """Render one registered pose or the static fixtures, with linear camera depth."""
    data.qpos[joints] = qpos
    mj.mj_forward(data.model, data)
    options.geomgroup[1:3] = [int(fixtures), int(moving)]
    renderer.update_scene(data, camera=camera, scene_option=options)
    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG, mj.mjtRndFlag.mjRND_SKYBOX,
                 mj.mjtRndFlag.mjRND_HAZE, mj.mjtRndFlag.mjRND_REFLECTION):
        renderer.scene.flags[flag] = False
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    colors = SRGB[rgb]
    colors[depth >= 10.] = 255
    return colors, depth


def blend_history(canvas, rgb, depth, fixed_depth, opacity):
    """Keep overlapping temporal exposures translucent while preserving the fixture outline."""
    visible = (depth < 10.) & (depth <= fixed_depth + 1e-4)
    layer = 255. - opacity * (255. - rgb[visible])
    canvas[visible] = np.minimum(canvas[visible], layer)


def render(model, states, xyz, idx):
    from PIL import Image

    width, height = 2000, 1540
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    data, camera, options = overview_scene(model)
    indices = exposure_indices(xyz)
    hero = indices[HERO_EXPOSURE]
    with mj.Renderer(model, width=width, height=height) as renderer:
        def layer(index, *, moving=True, fixtures=False):
            return exposure_layer(renderer, data, camera, options, idx, states[index],
                                  moving=moving, fixtures=fixtures)

        fixed, fixed_depth = layer(0, moving=False, fixtures=True)
        canvas = fixed.astype(np.float32)
        for i, opacity in zip(indices, exposure_opacities(), strict=True):
            if i != hero:
                rgb, depth = layer(i)
                blend_history(canvas, rgb, depth, fixed_depth, opacity)
        rgb, depth = layer(hero)
        visible = (depth < 10.) & (depth <= fixed_depth + 1e-4)
        canvas[visible] = rgb[visible]
    image = Image.fromarray(canvas.round().astype(np.uint8))
    mask = np.any(np.asarray(image) < 249, axis=2)
    yy, xx = np.where(mask)
    if len(xx) == 0 or min(xx.min(), yy.min(), width-1-xx.max(), height-1-yy.max()) < 3:
        raise ValueError("Transfer figure empty or clipped")
    image = image.crop((xx.min(), yy.min(), xx.max()+1, yy.max()+1))
    ratio = min(1150/image.width, 800/image.height)
    image = image.resize((round(ratio*image.width), round(ratio*image.height)), Image.Resampling.LANCZOS)
    result = Image.new("RGB", (1200, 840), "white")
    result.paste(image, ((1200-image.width)//2, (840-image.height)//2))
    return result


def render_wrist(model, config, rows, idx, out):
    """RGB output of the registered left wrist sensor during approach to the destination."""
    from PIL import Image

    sensor = model.camera("left_piper_wrist_camera").id
    width, height = config["resolution"]
    sample = 170
    sensor_frame = rows[sample,0] * config["fps"]
    if not np.isclose(sensor_frame, round(sensor_frame)):
        raise ValueError("The chosen trajectory sample falls between sensor exposures")
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.map.znear = config["nearMeters"] / model.stat.extent
    model.vis.map.zfar = config["farMeters"] / model.stat.extent
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("preview_home").id)
    data.qpos[idx] = rows[sample,1:9]
    mj.mj_forward(model, data)
    options = mj.MjvOption()
    options.geomgroup[:] = [1,1,1,0,0,0]
    options.sitegroup[:] = 0
    with mj.Renderer(model, width=width, height=height) as renderer:
        renderer.update_scene(data, camera=sensor, scene_option=options)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        segments = renderer.render()
    geoms = np.where(segments[:,:,1] == mj.mjtObj.mjOBJ_GEOM, segments[:,:,0], -1)
    counts = [np.isin(geoms, [model.geom(f"{pad}_pad_{part}").id for part in ("rim","top")]).sum()
              for pad in ("pick","place")]
    if counts[0] or not counts[1]:
        raise ValueError("Expected only the destination pad in the recorded wrist view")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out)
    print(f"Wrist RGB at {rows[sample,0]:.2f} s, exposure {sensor_frame:.0f} at {config['fps']} Hz. "
          f"Visible source and destination pixels: {counts[0]} and {counts[1]}.")


def verify_trace(path):
    fixture = Path(__file__).with_name("piper_collision.xml")
    model = add_pads(fixture)
    expected, _ = trajectory(model)
    with path.open() as source:
        if next(csv.reader(source)) != TRACE_HEADER:
            raise ValueError("Unrecognized trace columns")
    saved = np.loadtxt(path, delimiter=",", skiprows=1)
    np.testing.assert_allclose(saved, expected, rtol=0, atol=1e-10)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, model.key("preview_home").id)
    mj.mj_forward(model, data)
    site = model.site("left_grasp_center").id
    base = model.body("left_piper_base").id
    rotation = data.xmat[base].reshape(3,3).copy() @ np.diag([-1.,1.,-1.])
    idx = model.jnt_qposadr[[model.joint(k).id for k in ARM + FINGERS]]
    for row in saved:
        data.qpos[idx] = row[1:9]
        mj.mj_forward(model, data)
        np.testing.assert_allclose(data.site_xpos[site], row[12:15], atol=1e-10, rtol=0)
        np.testing.assert_allclose(data.site_xmat[site].reshape(3,3), rotation, atol=1e-10, rtol=0)
        if data.ncon:
            raise ValueError("Contact when replaying the serialized joints")
    sample_time = saved[:,0] / DURATION
    for region, target in ((sample_time <= SWEEP_START, PICK), (sample_time >= SWEEP_END, PLACE)):
        np.testing.assert_allclose(saved[region,9:11] - target[:2], 0., atol=1e-10, rtol=0)
    # Recover progress from the measured y coordinate; check the complete planar bow,
    # endpoint heights and a single raised crown using the recorded FK coordinates.
    progress = (saved[:,10] - PICK[1]) / (PLACE[1] - PICK[1])
    chord_x = PICK[0] + progress * (PLACE[0] - PICK[0])
    np.testing.assert_allclose(saved[:,9] - chord_x, SIDE_BOW*4.*progress*(1.-progress),
                               atol=1e-10, rtol=0)
    apex = len(sample_time)//2
    np.testing.assert_allclose([saved[apex,9] - chord_x[apex], saved[apex,11] - PICK[2]],
                               [SIDE_BOW, VERTICAL_LIFT+CROWN], atol=1e-10, rtol=0)
    if (np.any(np.diff(progress) < -1e-10) or np.any(np.diff(saved[:apex+1,11]) < -1e-10)
            or np.any(np.diff(saved[apex:,11]) > 1e-10)):
        raise ValueError("The recorded TCP must advance from pad to pad with one rise and descent")
    np.testing.assert_allclose(saved[[0,-1],11], [PICK[2], PLACE[2]], rtol=0, atol=1e-10)
    for row, pad in ((saved[0], "pick_pad_top"), (saved[-1], "place_pad_top")):
        np.testing.assert_allclose(row[12:14], data.geom_xpos[model.geom(pad).id,:2], rtol=0, atol=1e-10)
    print(f"Verified {len(expected)} full-pose IK solutions and contacts. Minimum gap above the table "
          f"{1000*expected[:,-2].min():.3f} mm and above the pad top planes {1000*expected[:,-1].min():.3f} mm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-trace", type=Path, help="Replay the released trace using the mesh-free collision world")
    parser.add_argument("--assets", type=Path, help="MineTwin dual-piper-lab asset directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--wrist-rgb", type=Path, help="Save an independent native wrist-sensor exposure")
    args = parser.parse_args()
    if args.verify_trace is not None:
        verify_trace(args.verify_trace)
        return
    if any(x is None for x in (args.assets, args.out, args.trace)):
        parser.error("Rendering requires --assets, --out and --trace")
    model = load(args.assets)
    rows, idx = trajectory(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    trace_csv(args.trace, rows)
    verify_trace(args.trace)
    preview = add_pads(args.assets / "physics/world.xml", args.assets / "arm-asset.json.gz")
    np.testing.assert_array_equal(preview.jnt_qposadr, model.jnt_qposadr)
    if args.wrist_rgb:
        config = json.loads((args.assets / "source-manifest.json").read_text())["cameraConfiguration"]
        render_wrist(model, config, rows, idx, args.wrist_rgb)
    render(preview, rows[:,1:9], rows[:,12:15], idx).save(args.out)
    print(f"{np.linalg.norm(np.diff(rows[:,12:15],axis=0),axis=1).sum():.6f} m path, "
          f"{rows[:,11].max()-rows[0,11]:.6f} m lift, same-height endpoints")


if __name__ == "__main__":
    main()

"""Convert the pinned AgileX Scout Mini Xacro/Collada assets into a flat MJCF scene."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np


COMMIT = "9d7888affce35321c657c1c8528307f3115b9d41"
REPOSITORY = "https://raw.githubusercontent.com/agilexrobotics/ugv_gazebo_sim/" + COMMIT
PKG = "scout/scout_description/"
FILES = ["scout/scout_gazebo_sim/launch/scout_mini_spawn.launch.py", PKG+"package.xml",
         PKG+"urdf/mini.xacro", PKG+"urdf/scout_mini.gazebo",
         *(PKG+f"urdf/scout_mini_wheel_{i}.xacro" for i in range(1, 5)),
         PKG+"meshes/scout_mini_base_link2.dae", PKG+"meshes/wheel.dae"]
XACRO = "{http://ros.org/wiki/xacro}"
E = ET.SubElement


def numbers(values):
    return " ".join(f"{x:.12g}" for x in values)


def fetch(source):
    source_hashes = {}
    for name in FILES:
        path = source / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(REPOSITORY+"/"+name, timeout=40) as response:
                        data = response.read()
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(attempt+1)
            path.write_bytes(data)
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = json.loads(Path(__file__).with_name("source_hashes.json").read_text())
    if source_hashes != expected:
        raise ValueError("The upstream input files do not match the pinned content.")
    return source_hashes


def mesh(source, obj):
    root = ET.parse(source).getroot()
    assert root.find("{*}asset/{*}up_axis").text == "Z_UP"
    assert float(root.find("{*}asset/{*}unit").get("meter")) == 1.
    scene = root.find("{*}library_visual_scenes/{*}visual_scene")
    attached = {node.find("{*}instance_geometry").get("url")[1:] for node in scene}
    assert all(len(node)==1 for node in scene)  # All global transforms in this CAD are identity.
    vertices, faces = [], []
    offset = 0
    for part in root.findall("{*}library_geometries/{*}geometry"):
        assert part.get("id") in attached
        item = part.find("{*}mesh")
        vertex_ref = item.find("{*}vertices/{*}input[@semantic='POSITION']").get("source")[1:]
        coords = np.fromstring(item.find(f"{{*}}source[@id='{vertex_ref}']/{{*}}float_array").text, sep=" ").reshape(-1,3)
        vertices.append(coords)
        for group in item.findall("{*}triangles"):
            inputs = group.findall("{*}input")
            stride = 1 + max(int(p.get("offset")) for p in inputs)
            col = int(group.find("{*}input[@semantic='VERTEX']").get("offset"))
            indices = np.fromstring(group.find("{*}p").text, sep=" ", dtype=np.int64)
            faces.append(indices.reshape(-1,stride)[:,col].reshape(-1,3) + offset)
        offset += len(coords)
    verts = np.vstack(vertices)
    triangles = np.vstack(faces)
    with obj.open("w") as stream:
        np.savetxt(stream, verts, fmt="v %.10g %.10g %.10g")
        np.savetxt(stream, triangles + 1, fmt="f %d %d %d")
    return verts, len(triangles)


def value(expr, properties):
    # Only numeric constants, declared names, unary minus, addition and division appear here.
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int,float):
            return node.value
        if isinstance(node, ast.Name):
            return properties[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add)):
            a,b = visit(node.left),visit(node.right)
            return a/b if isinstance(node.op, ast.Div) else a+b
        raise ValueError(expr)
    return visit(ast.parse(expr.removeprefix("${").removesuffix("}"), mode="eval").body)


def inertia(parent, src):
    inertial = src.find("inertial")
    tensor = inertial.find("inertia")
    E(parent,"inertial",pos=inertial.find("origin").get("xyz"), mass=inertial.find("mass").get("value"),
      fullinertia=" ".join(tensor.get(k) for k in ("ixx","iyy","izz","ixy","ixz","iyz")))


def build(source, out):
    hashes = fetch(source)
    package = source/PKG
    launch = (source/FILES[0]).read_text()
    assert 'urdf/mini.xacro' in launch
    description = ET.parse(package/"urdf/mini.xacro").getroot()
    properties = {e.get("name"):float(e.get("value")) for e in description.findall(XACRO+"property")}
    out.mkdir(exist_ok=True, parents=True)
    root = ET.Element("mujoco", model="agilex_scout_mini")
    E(root,"compiler",angle="radian",eulerseq="XYZ",inertiafromgeom="false")
    E(root,"option",timestep="0.002",integrator="implicitfast",gravity="0 0 -9.81",cone="elliptic")
    asset = E(root,"asset")
    mesh_summary = {}
    for name, fname in (("chassis","scout_mini_base_link2"),("wheel","wheel")):
        vs, n = mesh(package/f"meshes/{fname}.dae", out/f"{name}.obj")
        E(asset,"mesh",name=name,file=name+".obj",inertia="shell")
        mesh_summary[name] = dict(vertices=len(vs),triangles=n,
                                  bounds=[vs.min(axis=0).tolist(),vs.max(axis=0).tolist()])
        if name=="wheel":
            radius = float(np.hypot(vs[:,0],vs[:,1]).max())
    world = E(root,"worldbody")
    E(world,"geom",name="ground",type="plane",size="8 8 .05",rgba=".88 .89 .90 1",friction=".2 .005 .0001")
    E(world,"light",pos="0 -2 3",dir="0 .3 -1")
    chassis = E(world,"body",name="base_link",pos="0 0 .2")
    E(chassis,"freejoint",name="base")
    inertia(chassis, description.find("link[@name='inertial_link']"))
    base = description.find("link[@name='base_link']")
    for role in ("visual","collision"):
        origin = base.find(role+"/origin")
        E(chassis,"geom",type="mesh",mesh="chassis",name="chassis_"+role,
          pos=origin.get("xyz"),euler=origin.get("rpy"),rgba=".38 .43 .48 1" if role=="visual" else "0 0 0 0",
          contype="0" if role=="visual" else "1",conaffinity="0" if role=="visual" else "1")
    ground = ET.parse(package/"urdf/scout_mini.gazebo").getroot()
    actuator = E(root,"actuator")
    for i in range(1,5):
        tag = f"scout_mini_wheel_{i}"
        inst = description.find(XACRO+tag)
        name = inst.get("wheel_prefix")
        origin = inst.find("origin")
        xyz = [value(e,properties) for e in origin.get("xyz").split()]
        wheel = E(chassis,"body",name=name+"_wheel_link",pos=numbers(xyz),euler=origin.get("rpy"))
        macro = ET.parse(package/f"urdf/{tag}.xacro").getroot().find(XACRO+"macro")
        inertia(wheel, macro.find("link"))
        E(wheel,"joint",name=name+"_wheel",type="hinge",axis=macro.find("joint/axis").get("xyz"))
        friction = ground.find(f"gazebo[@reference='{name}_wheel_link']/mu1").text
        E(wheel,"geom",name=name+"_tire",type="mesh",mesh="wheel",rgba=".16 .17 .18 1",
          friction=friction+" .005 .0001",priority="1")
        E(actuator,"velocity",name=name+"_drive",joint=name+"_wheel",kv="20",forcerange="-20 20")
    data = dict(commit=COMMIT,sources=hashes,mesh=mesh_summary,wheel_radius_m=radius,
                xml_sha256=None,track_m=properties["track"],wheelbase_m=properties["wheelbase"])
    ET.indent(root)
    xml = out/"model.xml"
    ET.ElementTree(root).write(xml,encoding="utf-8",xml_declaration=True)
    data["xml_sha256"] = hashlib.sha256(xml.read_bytes()).hexdigest()
    data["obj_sha256"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.obj")}
    (out/"manifest.json").write_text(json.dumps(data,indent=2)+"\n")
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True,help="cache directory for authenticated upstream inputs")
    p.add_argument("--out",type=Path,required=True,help="local MJCF and converted mesh directory")
    args = p.parse_args()
    print(json.dumps(build(args.source,args.out),indent=2))

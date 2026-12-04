"""Recover the diffuse color of each face from the pinned AgileX Collada sources."""
import hashlib
import io
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image


MESH_FILES = {
    "chassis": "scout_mini_base_link2.dae",
    "wheel": "wheel.dae",
}


def face_colors(path, expected_digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"Unexpected source mesh content in {path}")
    root = ET.fromstring(raw)
    if root.find("{*}library_images/{*}image") is not None:
        raise ValueError("This converter expects untextured Collada materials")
    effects = {}
    for effect in root.findall("{*}library_effects/{*}effect"):
        diffuse = effect.find(".//{*}diffuse/{*}color")
        effects["#" + effect.get("id")] = tuple(map(float, diffuse.text.split()))
    materials = {
        "#" + material.get("id"): effects[material.find("{*}instance_effect").get("url")]
        for material in root.findall("{*}library_materials/{*}material")
    }
    bindings = {}
    for instance in root.findall("{*}library_visual_scenes/{*}visual_scene/{*}node/{*}instance_geometry"):
        bindings[instance.get("url")] = {
            item.get("symbol"): materials[item.get("target")]
            for item in instance.findall(".//{*}instance_material")
        }
    # prepare.mesh() serializes the triangles in exactly this geometry and primitive order.
    runs = []
    for geometry in root.findall("{*}library_geometries/{*}geometry"):
        bound = bindings["#" + geometry.get("id")]
        for triangles in geometry.findall("{*}mesh/{*}triangles"):
            runs.append((int(triangles.get("count")), bound[triangles.get("material")]))
    return runs


def colored_faces(obj, runs, palette):
    vertex_data, separator, rest = obj.partition(b"\nf ")
    if not separator:
        raise ValueError("The verified Scout OBJ must contain faces")
    faces = iter((b"f " + rest).splitlines())
    result = io.BytesIO()
    result.write(vertex_data + b"\n")
    for index in range(len(palette)):
        u = (index + .5) / len(palette)
        result.write(f"vt {u:.12g} 0.5\n".encode())
    for count, rgba in runs:
        texcoord = b"/" + str(palette.index(rgba) + 1).encode()
        for _ in range(count):
            entries = next(faces).split()
            if len(entries) != 4 or entries[0] != b"f":
                raise ValueError("Unexpected face layout in the verified Scout OBJ")
            result.write(b"f " + b" ".join(v + texcoord for v in entries[1:]) + b"\n")
    if next(faces, None) is not None:
        raise ValueError("The Collada material partition does not cover this mesh")
    return result.getvalue()


def visual_model(folder, source):
    """Load the replay model with the same mesh coordinates and a color swatch per face."""
    manifest = json.loads((folder / "manifest.json").read_text())
    xml = ET.parse(folder / "model.xml")
    runs = {}
    for name, dae in MESH_FILES.items():
        path = "scout/scout_description/meshes/" + dae
        runs[name] = face_colors(source / path, manifest["sources"][path])
    palette = list(dict.fromkeys(rgba for groups in runs.values() for _, rgba in groups))
    if any(rgba[3] != 1. for rgba in palette):
        raise ValueError("Source opacity changed")
    # Sample the centre of a constant 32-pixel swatch for each triangle. A face
    # receives its source diffuse color at the renderer's 8-bit RGB precision.
    stripes = np.rint(255 * np.asarray(palette)[:, :3]).astype(np.uint8)
    texels = np.tile(np.repeat(stripes, 32, axis=0)[None, :, :], (32, 1, 1))
    png = io.BytesIO()
    Image.fromarray(texels).save(png, format="PNG")
    assets = {"agilex_colors.png": png.getvalue()}
    for name, groups in runs.items():
        obj = name + ".obj"
        assets[obj] = colored_faces((folder / obj).read_bytes(), groups, palette)
    asset = xml.getroot().find("asset")
    ET.SubElement(asset, "texture", name="source_colors", type="2d", file="agilex_colors.png")
    ET.SubElement(asset, "material", name="agilex", texture="source_colors",
                  rgba="1 1 1 1", specular="1", shininess="0")
    for geom in xml.iter("geom"):
        if geom.get("name") == "chassis_visual" or geom.get("name", "").endswith("_tire"):
            geom.set("material", "agilex")
            geom.set("rgba", "1 1 1 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"), assets)
    # Confirm that MuJoCo's OBJ loader retained the material assignment for every face.
    for name, groups in runs.items():
        mesh = model.mesh(name)
        uv = model.mesh_texcoord[int(mesh.texcoordadr[0]):][:len(palette)]
        start = int(mesh.faceadr[0])
        count = int(mesh.facenum[0])
        corners = model.mesh_facetexcoord[start:start + count]
        if (corners < 0).any() or not np.all(corners == corners[:, :1]):
            raise ValueError("Incomplete native per-face material coordinates")
        actual = np.floor(uv[corners[:, 0], 0] * len(palette)).astype(int)
        expected = np.repeat([palette.index(rgba) for _, rgba in groups], [n for n, _ in groups])
        if not np.array_equal(actual, expected):
            raise ValueError("Compiled material order differs from the pinned Collada")
    return model

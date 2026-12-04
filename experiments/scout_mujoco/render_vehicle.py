"""Render the converted AgileX CAD in MuJoCo for the paper's platform inset."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from plant import Plant


def render(model_path, output):
    plant = Plant(model_path)
    plant.reset(0., 0., 0.)
    model, data = plant.model, plant.data
    model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 900
    model.vis.headlight.ambient[:] = (.42, .42, .42)
    model.vis.headlight.diffuse[:] = (.63, .63, .63)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0., 0., .15]
    camera.distance, camera.azimuth, camera.elevation = 1.52, 135., -18.
    with mujoco.Renderer(model, height=900, width=1280) as renderer:
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        geom = renderer.render()
    foreground = ((geom[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) &
                  (geom[:, :, 0] != model.geom("ground").id))
    if not np.any(foreground):
        raise ValueError("No robot in camera view")
    rgba = np.dstack([rgb, foreground.astype(np.uint8)*255])
    img = Image.fromarray(rgba)
    img = img.crop(img.getbbox())
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.model, args.out)

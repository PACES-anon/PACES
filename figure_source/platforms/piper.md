# PiPER-L tabletop transfer

A single left PiPER-L moves its parallel gripper between two circular locating pads on the MineTwin workbench. Both pads stand 6 mm above the physical tabletop. Their centres are 660.93 mm apart. The motion represents an unloaded pick-and-place transfer with the jaws held open and the tool axis pointing straight down. The right arm stays at its home configuration.

The gripper centre lifts vertically above the source pad, sweeps outward from the pedestal and descends vertically above the destination pad. Both endpoints are at world height 0.904 m, 38 mm above their pad tops. At the midpoint the curve lies 160 mm beyond the straight interpolation in the base x direction (159.78 mm perpendicular to the line joining the pads in plan view). A 45 mm lift and a 25 mm arch raise the gripper 70 mm above the endpoints. Its sampled path length is 0.833791 m.

Panel (d) overlays 18 arm poses on a single fixed base. The poses span 0 to 6 s and are selected by cumulative three-dimensional distance across the 241 recorded positions of the MuJoCo site `left_grasp_center`. One pose is emphasized during the outward sweep. The README animation overlays the same 18 arm poses. The silver wrist housing is the mounted RealSense D435i. Both locating pads and the base mount mark fixed positions on the tabletop.

A separate 640 × 480 simulated RGB image records the approach to the destination at 4.25 s under the native `left_piper_wrist_camera`, with 58° vertical field of view and nominal clipping distances of 8 mm and 50 m. This is trajectory sample 170 at 40 Hz and sensor exposure 85 at 20 Hz, counting from zero. The frame shows the gripper fingers and the destination pad. MuJoCo geometry segmentation assigns 34,160 pixels to the destination pad and zero to the source pad. The saved RGB image shows the native sensor frame. [Wrist RGB image](../../figures/platforms/piper_wrist_rgb.png)

A separate MuJoCo closed-loop run uses this arc as the six-axis reference. It records the measured tool motion and every full-scan torque queue. [Closed-loop results and reproduction](../../experiments/piper_transfer/README.md)

## Verify the motion

From the repository root, run the following with MuJoCo 3.10.0 and NumPy.

```sh
python figure_source/platforms/piper.py --verify-trace figure_source/platforms/piper_trace.csv
```

At each 25 ms sample, six-axis inverse kinematics uses the position and angular site Jacobians. The solver continues from the preceding solution and keeps the complete tool orientation fixed. The trace records the arm and jaw positions, desired and actual site position, pose errors, and geometric clearances. The verifier solves the trajectory in the released collision fixture, independently runs forward kinematics from the serialized joint commands, checks endpoint registration, and checks the lateral offset from the straight interpolation, the peak height and the vertical portions above the pads.

All six arm joints and both jaws stayed within their limits at all 241 samples. The smallest angular margin across the six arm joints was 0.0790 rad. MuJoCo reported zero contacts. The minimum clearance of the ten moving collision boxes and capsules was 14.00 mm above the table and 8.00 mm above the horizontal planes through the pad tops (rounded to 0.01 mm). The pad-plane measurement is conservative where a link extends outside the pad footprint. The maximum gripper position and orientation errors were 8.53 × 10⁻¹² m and 9.96 × 10⁻¹³ rad, respectively. These are sampled kinematic checks of an open, unloaded gripper.

`piper_collision.xml` retains the original MuJoCo joint hierarchy, collision geometry, table, mounts, right arm and home keyframe. It omits only mesh declarations and non-colliding visual mesh geoms. The script adds identical static fixtures to this model and to the original full-mesh scene used for rendering.

## Reproduce the full-mesh image

Set `PIPER_LAB` to the MineTwin scene directory `public/scene-library/dual-piper-lab`. The original deployment is under `/mnt/wala_data/minetwin-loft/project` on the lab workstation. The renderer uses the original scene and verifies every mesh against `piper_assets.json`. In addition to NumPy and MuJoCo, rendering uses Pillow and an OpenGL context.

```sh
python figure_source/platforms/piper.py --assets "$PIPER_LAB" \
  --trace figure_source/platforms/piper_trace.csv --out figures/platforms/piper.png \
  --wrist-rgb figures/platforms/piper_wrist_rgb.png
```

The source manifest identifies the ten PiPER-L STL files from the Go2Grasp deployment of the AgileX PiPER-L, including its customized gripper and wrist bracket. The original arm assembly in Go2Grasp is `deploy/mujoco/models/go2_piper_l.xml` at SHA-256 `f89d4cf8e209360326448985ff19dbddb08d0c3da64beedb1bc4e7e0139ea1f3`. MineTwin references AgileX's official CAD at commit `680fa925cd00db7e2628563d2edc5540963045de`. [AgileX CAD](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de/piper_l)

MineTwin's browser preview uses the file `public/scene-library/dual-piper-lab/arm-asset.json.gz` (SHA-256 `8714e878e83da640dc0f78083e68ae54e08009a96a47781903d73c765debb18b`). Keep this file directly under `$PIPER_LAB`, alongside the scene's `physics` directory. The browser's `src/dual-piper-studio.js` assigns the manufacturer diffuse colors and split normals by triangle group to the base and links 1–5. The standalone physics XML gives these links a uniform white color. The renderer loads the browser asset, checks that its triangle indices form a permutation of the original faces, and matches the vertex positions of each triangle exactly before applying its material and normals. This restores the neutral housing panels, dark joint covers and white sections of the base. The customized gripper housing, fingers and wrist bracket use their original geom colors. All poses retain the same materials under neutral illumination on a white background.

The wrist camera uses nine original MuJoCo Menagerie D435i OBJ files. The released image and trace can be inspected directly. Vertex-level rendering requires access to the listed lab assets. [D435i CAD](https://github.com/google-deepmind/mujoco_menagerie/tree/62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35/realsense_d435i)

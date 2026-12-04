# Go2 on an open ground course

Eighteen equal-scale poses show a simulated Unitree Go2 walking through two broad turns. The renderer sets 18 equally spaced targets between 2.0% and 98.1% of the recorded path length and selects the nearest supported state at each target. Successive displayed poses are 0.460–0.462 m apart along the path. The pale marks are measured footfalls on a horizontal plane. Each displayed instant has two or three feet bearing at least 5 N each. A fixed orthographic camera looks down at 30°. MuJoCo renders the model's original black, white, gray and metal materials under neutral light. The first, middle and last displayed poses are opaque. The other 15 use 38% opacity. [Go2 panel](../../figures/platforms/go2.png)

## Walking model

MuJoCo advances the free base and twelve torque-driven joints at 2 ms intervals. A four-beat gait sets world-frame stance targets and a smooth swing-foot trajectory. Joint feedback and a support-force term command the motors, subject to the model's torque limits. Gravity and frictional contact determine the motion of the base. Only the initial pose is prescribed. The walker settles for 1.15 s, then follows the 35 s open S course. The recorded base has a planar RMS error of 0.185 m against the moving reference. The figure shows the simulated motion and footfalls. PACES, Full and fixed-horizon planning comparisons are evaluated separately. [Controller and contact checks](go2_contact.py) · [Recorded simulation](go2_trace.npz)

The MJCF, joint limits, actuator limits and 16 visual meshes come from the pinned Go2 model. The scene adds the horizontal plane and sets the four foot contacts to `solref=(0.007, 1)` and `solimp=(0.96, 0.995, 0.001, 0.5, 2)` for the stiff ground surface. Model geometry and license are credited to Unitree Robotics. [MuJoCo Menagerie source](https://github.com/google-deepmind/mujoco_menagerie/tree/ac6b2b09983786f3036cab1000221017fa2193b4/unitree_go2) · [Asset hashes](go2_assets.json) · [Model license](https://github.com/google-deepmind/mujoco_menagerie/blob/ac6b2b09983786f3036cab1000221017fa2193b4/unitree_go2/LICENSE)

## Ground-contact checks

Positions, contact wrenches and motor commands come from the **same** forward-dynamics evaluation before integration. The archive contains all 17,501 course states. Each displayed state also preserves its generalized velocity and constraint-solver warm start for an independent contact-force replay. [Contact summary](go2_contact_summary.json)

| Measured quantity | Result |
|---|---:|
| Loaded floor contacts by torso or other nonfoot parts (>0.1 N) | 0 |
| Largest base tilt from vertical | 5.174° |
| Smallest angular distance to a leg joint limit | 0.646 rad |
| Largest torque magnitude relative to the configured limit | 1.000 |
| Maximum penetration of any collision pad / visual foot mesh | 0.963 / 1.444 mm |
| Stance surface slip, median / 95th percentile / maximum | 0.874 / 3.064 / 5.807 mm |
| Peak pad clearance in swing, minimum / median / maximum | 1.91 / 31.98 / 49.08 mm |

MuJoCo's compliant contact admits the small reported penetrations. Stance slip integrates the horizontal speed of the foot material at the stationary plane contact point over 681 intervals with at least 5 N of support for at least 30 ms. Swing clearance is the maximum pad-to-plane separation within a complete unloading interval of at least 50 ms. Across the full trace, 448 samples had no foot force greater than 0.1 N. Every displayed pose was sampled in loaded stance. To draw footprints, the renderer groups nearby contacts on the same foot, then plots the median world-plane contact position for each group. The faint band follows the ground course. [Renderer and pose selection](go2.py)

## Reproduce

Run from the repository root with MuJoCo 3.10.0, NumPy, SciPy, Pillow and an available OpenGL context. The first command redraws the archived trajectory and checks the displayed forces and foot positions independently. The second repeats the simulation and regenerates the trace, checks and panel. A Linux host with EGL can set `MUJOCO_GL=egl` before invoking Python.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -Bm figure_source.platforms.go2 --verify-contact
python -Bm figure_source.platforms.go2 --simulate --verify-contact
```

The first run downloads and checks the pinned MJCF and meshes into `build/platform-figures/go2-model/`. To work offline, pass `--model PATH` to a preloaded copy of that directory. The compact trace stores full joint positions, motor torques, foot and contact positions, normal forces and measured contact-point speeds in FL, FR, RL, RR order.

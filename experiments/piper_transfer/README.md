# PiPER-L closed-loop arc transfer

This full-scan baseline drives the six left-arm torque motors in MuJoCo along the tabletop transfer in Fig. 1. Starting over the source pad, the open gripper tracks the six-second arc and holds the destination pose for another two seconds. The reference ends 38 mm above the destination pad. The arm carries no payload. The figure and gallery depict the reference motion. This directory contains the measured motion under feedback. [Fig. 1 reference and model](../../figure_source/platforms/piper.md)

## Measured result

One nominal episode used immediate plan delivery, 400 replans and 4,000 simulation steps. Full evaluated every integer horizon from 4 to 12 on every release. All 3,600 candidates returned feasible solutions. All nine horizons were selected during the episode.

| Measured quantity | Result |
| --- | ---: |
| TCP position error at the end of the eight-second episode | 0.251 mm |
| Final orientation error / TCP linear speed | 0.168° / 0.155 mm/s |
| TCP tracking error over the six-second arc, RMS / peak | 1.486 / 3.225 mm |
| TCP tracking error over the full eight seconds, RMS | 1.319 mm |
| Entry into sustained goal tolerance / confirmation after 400 ms | 5.684 / 6.084 s |
| Physical steps outside a left-arm joint limit / requested torque limit | 0 / 0 |
| Steps with a moving left-arm contact / table clearance violation / pad-plane clearance violation | 0 / 0 / 0 |
| Smallest clearance over the table / the planes through the pad tops | 14.00 / 8.00 mm |

Settling uses elapsed simulation time from release zero. At each 2 ms tick, the TCP must be within 5 mm and 0.035 rad of the destination, with linear speed at most 15 mm/s and all six joint speeds at most 0.05 rad/s. The entry is the beginning of the final uninterrupted run of qualifying samples. Confirmation requires at least 400 ms in that run. The gripper remained inside the tolerances through 8.000 s. Violations count affected physics steps, with separate counters for each condition. The contact counter includes contacts involving any of the ten moving collision shapes on the left arm. The free workpiece can contact the table in the background. [Episode metrics and horizon histogram](data/summary.json)

## Planning and execution

The simulator uses the released collision model, its original motors, gravity, joint damping, friction and collision geometry. The partner arm and the open jaws use hold controllers. The six moving arm motors receive the first six-axis torque command from each plan directly and hold it for ten physical steps. Physical joint angles, requested torques before actuator limiting, actual motor forces, geometric clearances and contacts are observed on every step. The XML torque limits are ±32 N·m for joints 1–3 and ±8 N·m for joints 4–6. The joint-speed threshold above is part of the settling test. The simulation clock advances independently of host solve time.

Every 20 ms the planner reads the actual joint angles and velocities, freezes the current six-axis inertia matrix, bias torque and viscous damping, and discretizes that local model for a constant torque per stage. A clamped cubic spline through the published IK samples supplies the joint position and velocity preview. The reported Cartesian tracking errors use the analytical Fig. 1 arc. The nonlinear plant continues to evolve under MuJoCo dynamics during execution.

For a horizon of N stages, the score includes a time charge and the integrated squared tracking and bias-relative torque errors, plus a terminal joint position and velocity penalty. All nine candidates in one request target the same state at the end of the longest preview (240 ms). Predicted joint-position bounds and motor torque bounds apply at every stage. Full visits the horizons in increasing order and selects the smallest score, keeping the shorter horizon on an exact tie. For bounds that become active, the solver uses SLSQP to identify the active constraints, refines the solution on them and checks feasibility and stationarity. An unresolved candidate aborts the scan. In this episode the unconstrained minimum of each strictly convex QP satisfied all its bounds. [Weights, bounds protocol and versions](data/protocol.json) · [Planner](planner.py)

## Reproduce and replay

From the repository root, use CPython 3.13 and the pinned CPU dependencies. The collision model and the Fig. 1 reference ship in the repository. The run is headless.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_transfer.run --out rerun/piper-full
python -B -m experiments.piper_transfer.audit --data rerun/piper-full
```

Choose a fresh output directory for each run. To independently verify the published archive, run `python -B -m experiments.piper_transfer.audit --data experiments/piper_transfer/data`. The verifier checks file hashes, re-solves every saved request and rolls out each selected torque queue in the frozen prediction model to check its score and bounds. For the plant replay it uses the recorded first torques. It checks the resulting physical measurements and derives the settling and violation counts. The verification report records within-tolerance comparisons and separate bitwise equality counts for the selected scores and full command queues. [Published verification](data/verification.json)

## Inputs for the PACES comparison

Each line of the compressed JSONL file is a separate frozen request. The `input` object contains all arguments to the full scan, including measured angles and rates, inertia, bias, damping, the entire reference preview, physical joint and torque bounds, stage duration and ordered candidate list. The record also carries the previous applied command request, release tick and simulation time. Each `candidates` entry contains a horizon, score, solve status and numerical backend. The winning `horizon`, `objective` and all `horizon × 6` motor torques in `commands` are stored at full float64 round-trip precision. All releases together contain 19,710 selected torque values. The [three-method comparison](../piper_screening/README.md) restores each input independently and checks the complete return, including commands after the executed row. [Frozen requests](data/replans.jsonl.gz) · [Per-tick physics data](data/physics.npz)

```python
import gzip
import json
import numpy as np
from experiments.piper_transfer.planner import scan

with gzip.open("experiments/piper_transfer/data/replans.jsonl.gz", "rt") as stream:
    request = json.loads(next(stream))
replayed = scan(**request["input"])
assert replayed.horizon == request["horizon"]
np.testing.assert_allclose(replayed.objective, request["objective"], atol=1e-9, rtol=0)
np.testing.assert_allclose(replayed.commands, request["commands"], atol=1e-8, rtol=0)
```

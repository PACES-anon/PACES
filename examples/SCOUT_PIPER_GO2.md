# Scout Mini, PiPER-L and Go2 simulation

Run commands from the unpacked package root. These three experiments use Python 3.13, MuJoCo 3.10.0, NumPy 2.4.4 and SciPy 1.17.1. Scout also uses Clarabel 0.11.1. Installation and timing should use the same interpreter. Choose unused directories under `rerun/` for new results.

```sh
python -m pip install -r requirements_reviewer.txt -r requirements_experiments.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p rerun
```

## Scout Mini docking

`experiments/scout_fixed_mpc/inputs.json` contains the 24 development and 48 test starts. `experiments/task_value_measured/runner.py` applies the selected N=10 baseline to the same test starts as Full and PACES. The 576-episode schedule crosses 48 test starts, three methods, two deadlines (50 and 100 ms) and two run orders. `experiments/task_value/guard_selection.py` implements the immediate-delivery comparison. `experiments/scout_return_course/run.py` also implements a separate obstacle-course demonstration.

```sh
python -B - <<'PY'
from collections import Counter
from experiments.task_value_measured.runner import registration, schedule
_, inputs, selection = registration()
jobs = schedule(inputs, selection)
print(Counter(case['split'] for case in inputs['cases']))
print(len(jobs), Counter(job['method'] for job in jobs), selection['selected_horizon'])
PY
MODEL=build/reviewer-dependencies/scout/plant
python -B experiments/scout_mujoco/model/check.py --model "$MODEL" \
  --source build/reviewer-dependencies/scout/source --out rerun/scout-model-check.json
python -B -m experiments.task_value_measured.runner smoke --model "$MODEL" --out rerun/scout-smoke
```

The registration reports 24 development starts, 48 test starts, 576 jobs and 192 jobs per method. `smoke` runs six jobs, covering all three methods and both deadlines on the first start. For the measured campaign, select an allowed Linux CPU and run the following in sequence.

```sh
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$CPU" python -B -m experiments.task_value_measured.runner measure --model "$MODEL" --out rerun/scout-measured
python -B -m experiments.task_value_measured.verify audit --data rerun/scout-measured --model "$MODEL" --proof rerun/scout-proof --workers 4
python -B -m experiments.task_value_measured.verify summary --data rerun/scout-measured --proof rerun/scout-proof --out rerun/scout-proof/summary.json
```

The prepared plant and all ten upstream inputs match the experiment manifests. The package includes AgileX Xacro, DAE, Gazebo and launch sources and the original file-level notices. The upstream `scout_description/package.xml` leaves the package-wide license field as `TODO: License declaration`. [AgileX model revision](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/9d7888affce35321c657c1c8528307f3115b9d41/scout/scout_description)

## PiPER-L six-axis transfer

The nominal archive in `experiments/piper_transfer/data` includes each of the 400 replanning inputs and 4,001 physical samples including the initial state. The first command of each selected torque queue drives the MuJoCo plant. The audit re-solves every candidate, checks all six torques at every stage in the winning queue, and replays the applied torques on the plant. The nominal archive also supplies the inputs for the motion-tail experiment.

```sh
python -B -m experiments.piper_transfer.audit --data experiments/piper_transfer/data
python -B -m experiments.piper_screening.frozen --verify experiments/piper_screening/data/frozen
python -B -m experiments.piper_transfer.run --out rerun/piper-full
```

`experiments/piper_motion_tail` contains the C11 certificate kernel. `experiments/piper_proposal_gate` contains the proposal-defer gate and a frozen, release-interleaved comparison. The two predecessor call logs in `experiments/piper_screening/data/frozen` and `experiments/piper_no_gain/data/frozen` determine the registered subgroup. The package's hash-checked inputs yield 300 motion requests, 100 hold requests, 147 registered unproductive motion requests and 146 direct fallbacks. To reproduce the registered timing study, use Linux with a C11 compiler and the active interpreter's headers.

```sh
python -B -m experiments.piper_motion_tail.second --build-native
python -B -m experiments.piper_direct_fallback.frontend
CPU=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$CPU" python -B -m experiments.piper_proposal_gate.frozen run --rounds 96 --cpu "$CPU" --out rerun/piper-frozen
python -B -m experiments.piper_proposal_gate.frozen verify --data rerun/piper-frozen
```

## Go2 course

`experiments/go2_edge/plan.py` implements Full, PACES and the fixed-N=10 controller. `course_run.py` runs a local MuJoCo free-base plant with a body-velocity queue and 12 joint actuators. `models/unitree_go2` contains the XML, the 16 OBJ assets and the upstream Unitree license. All 17 model files match `figure_source/platforms/go2_assets.json`. [Pinned MuJoCo Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/ac6b2b09983786f3036cab1000221017fa2193b4/unitree_go2)

```sh
python -B -m experiments.go2_edge.course_run --model models/unitree_go2 --method paces --duration-s 1 --out rerun/go2-smoke
python -B -m experiments.go2_edge.course_run --model models/unitree_go2 --replay rerun/go2-smoke
python -B -m experiments.go2_edge.course_run --model models/unitree_go2 --method paces --duration-s 35 --out rerun/go2-course
```

The one-second run checks the installation and replays 500 model intervals, five planner requests and 6,000 motor torque values. Use the 35-second run for course outcomes. `experiments/go2_edge/protocol.json` specifies the ten offsets and method order of the registered campaign. Timing and course outcomes depend on the host and scheduling configuration.

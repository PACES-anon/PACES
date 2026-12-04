# Certified horizon screening on the PiPER-L transfer

The six-axis arm follows the Fig. 1 arc for six seconds, then holds the open gripper over the destination pad for two seconds in MuJoCo. All four planners use the same local dynamics, 240 ms reference preview, motor and joint bounds, numerical solver, precision and queue checks. Full enumerates horizons 4 through 12. Time-only uses the nonnegative time charge to exclude later horizons. PACES can also certify a lower bound on four or eight shared running-cost stages. Both early-stop methods require a verified feasible incumbent and strict separation before skipping a suffix. [Plant and full-scan archive](../piper_transfer/README.md) · [Derivation and numerical fallback](certificate.md)

A [follow-up on when to run certification](../piper_gate/README.md) uses the archived 147 full-work motion requests to evaluate a decision rule selected on four separate development conditions.

## Same-input decisions and latency

On one sweep of the 400 archived inputs, PACES saved **1,314 of 3,600 candidate solves (36.50%)**. It saved 330 additional solves over the time charge alone. Every method actually ran on each input, in all six method orders. In all 2,400 comparisons per screened method the selected horizon, objective and entire six-axis torque queue matched the simultaneous full-scan reference bit for bit on the benchmark host. Each sweep checked 19,710 torque values per method, including unused rows. Every early stop also passed the comparison against the observed objective of **each** skipped candidate.

| Input phase | Inputs | Candidate solves, Full / Time / PACES | Full P95 (ms) | Time P95 (ms) | PACES P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moving along the arc | 300 | 2,700 / 2,436 / 2,183 | 2.030 | 2.100 | 2.341 |
| Holding above the pad | 100 | 900 / 180 / 103 | 2.032 | 0.921 | 0.694 |
| Whole episode | 400 | 3,600 / 2,616 / 2,286 | 2.031 | 2.094 | 2.335 |

During motion, 147 of 300 PACES decisions still required all nine solves. For those inputs, the median paired difference in request time was +188 µs across the six sweeps. During the hold, PACES returned after the first solve on 97 of 100 inputs and after the second on the other three. The whole-episode P95 increased by 14.93%, while the hold P95 fell by 65.84%.

Frozen-input timing starts with the numerical request available in memory. It includes model discretization, prediction, candidate solves, all screening, the feasible-upper check and validation and copying of the returned queue. Ordinary GC was enabled. Measurements used a single logical CPU (23) on a shared AMD Threadripper PRO 7965WX with single-threaded numerical libraries. Per-sweep P95s varied on this host. Full's six whole-episode values ranged from 1.054 to 2.062 ms. These are repeated timings of one trajectory. Compared with the original macOS archive, all 400 horizons agreed, with maximum absolute differences of 9.29e-17 in score and 1.98e-13 N·m in torque. [Frozen-input results and per-sweep P95s](data/frozen/summary.json) · [Timing environment](data/frozen/protocol.json) · [Every timed call](data/frozen/calls.jsonl.gz)

## Choosing the fixed horizon

Before testing the nominal transfer, we ranked all nine fixed horizons on four development conditions. We crossed transfer durations of 5.4 and 6.6 seconds with signed initial offsets on joint 1. All 36 episodes succeeded with zero violation ticks. The registered ranking used success, then confirmed settling time, then execution cost. It selected **N=4**, with mean confirmed settling at 6.028 s and mean execution cost 1.6050. **N=9** had the lowest development cost, 0.1332, and settled at 6.126 s on average. The nominal fixed-horizon results below apply to the settling-prioritized choice. [Selection rule](data/development/protocol.json) · [Ranking for all nine horizons](data/development/selection.json)

## Measured-delay execution

Each method ran four times on the same nominal start and reference at each budget, with interleaved method order. At each 20 ms release, the timer starts before observation, local dynamics and reference acquisition. The simulator makes the validated queue available on the first 2 ms physics tick at or after the measured completion time. Queue rows retain their original release timestamps. The arm uses its prior queue or the current gravity/bias hold until the next valid command is available. Execution cost integrates tracking, velocity and bias-relative torque penalties over the actual applied trajectory, including hold commands.

| Budget (ms) | Method | Plan P95 (ms) | Valid on time / scheduled | Settled | Confirmed settling (s) | Final TCP error (mm) | Execution cost |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | Full | 1.462 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.305 | 0.1828 |
| 50 | Time-only | 1.345 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.305 | 0.1829 |
| 50 | PACES | 2.054 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.305 | 0.1856 |
| 50 | Fixed N=4 | 0.601 | 1,600 / 1,600 | 4 / 4 | 6.042 | 0.288 | 1.6306 |
| 100 | Full | 2.189 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.306 | 0.1875 |
| 100 | Time-only | 2.043 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.306 | 0.1851 |
| 100 | PACES | 2.201 | 1,600 / 1,600 | 4 / 4 | 6.102 | 0.305 | 0.1899 |
| 100 | Fixed N=4 | 0.632 | 1,600 / 1,600 | 4 / 4 | 6.042 | 0.288 | 1.6306 |

Plan P95 pools the launched requests in a group. Settling, final tool-center-point error and execution cost are medians across its four episodes. All 32 first queues reached the actuator at 2 ms. All seven violation counters stayed at zero over 128,000 physics steps. Both budgets had sufficient headroom for all methods on this task. Independently enumerating the eight trajectories that PACES actually visited matched all 3,200 decisions and all 158,802 torque scalars bitwise on the benchmark host. Across these trajectories, PACES evaluated 18,514 of 28,800 candidates. [Grouped results and per-episode P95s](data/delayed/summary.json) · [Physical replay](data/delayed_verification.json) · [Same-input closed-loop audit](data/delayed_decision_audit.json)

## Reproduce

Run from the repository root with CPython 3.13 and the reviewer dependencies. Select a fresh directory for each measured campaign. On Linux, add `--cpu N` to the frozen and delayed measurement commands using an available logical CPU. The published timing used `--cpu 23`.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_transfer.fixed_development --out rerun/piper-dev
python -B -m experiments.piper_transfer.fixed_development --verify --out rerun/piper-dev
N=$(python -c 'import json; print(json.load(open("rerun/piper-dev/selection.json"))["selected_horizon"])')
python -B -m experiments.piper_screening.frozen --out rerun/piper-frozen
python -B -m experiments.piper_screening.frozen --verify rerun/piper-frozen
python -B -m experiments.piper_transfer.delayed run --out rerun/piper-delay --fixed-horizon "$N" --rounds 4
python -B -m experiments.piper_transfer.delayed verify --data rerun/piper-delay
python -B -m experiments.piper_screening.audit_closed_loop --data rerun/piper-delay
```

For verification of the published measurements, use the same verify and audit commands with `experiments/piper_screening/data/frozen` and `experiments/piper_screening/data/delayed`. The frozen archive contains call order, timing, stop bounds, canonical scores and complete winning queues. Each delayed episode contains the input and entire returned queue at each launch, measured timing and status, plus the per-tick command source and resulting physics. The physical replay reconstructs row ownership from completion times and applies those torques in MuJoCo. The decision audit separately runs the original exhaustive solver on the observations visited by PACES. [Source code for the three-way comparison](frozen.py) · [Closed-loop scheduler and replay](../piper_transfer/delayed.py)

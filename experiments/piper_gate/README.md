# When to run prefix certification during a PiPER transfer

PACES can save candidate solves while adding latency to a request that eventually needs every horizon. This experiment uses information already in the planning request to decide whether to pay for the existing prefix certificate. It keeps the original solver, numerical tolerances, constraints, terminal preview, tie rule and six-axis torque recovery. The operating point was frozen on four development trajectories before timing the nominal Fig. 1 transfer. [Original benchmark](../piper_screening/README.md) · [Scheduling rule](../piper_screening/gated.py)

## Why the original 147 requests required a full scan

There were 147 moving requests on which original PACES solved every horizon from 4 through 12. The exhaustive winner was N=12 in 139 cases and N=11 in eight. An ascending search must reach the winning candidate to recover its entire torque queue. On these inputs the original search built 294 prefix bounds. None exceeded the current best score, so none triggered the feasible-upper validation. In the earlier six balanced sweeps the median paired overhead over full enumeration on this subgroup was 188 µs. The subgroup is defined by the prior measurement archive. [Frozen release IDs and diagnosis](data/original_motion_diagnosis.json) · [Reproduce the diagnosis](diagnose.py)

## Scheduling and decision preservation

Let $M$ be the current six-axis inertia, $\Delta q=q_1-q_0$ and $v_0,v_1$ the velocities at the two endpoints of the common reference preview. The gate estimates the squared torque effort needed to connect these endpoints in the middle horizon $T=8\,dt=0.16$ s. Under a constant-inertia double integrator, the minimum-effort cubic gives the following dimensionless feature, where $r$ and $p$ are the planner's torque and time weights.

$$
z=\frac{r}{(N_{\max}-N_{\min})\,dt\,p}
\left[\frac{12}{T^3}\left\|M\left(\Delta q-\tfrac{T}{2}(v_0+v_1)\right)\right\|^2
+\frac{1}{T}\left\|M(v_1-v_0)\right\|^2\right].
$$

A value $z\le 0.25$ starts original PACES. Higher values or unsupported inputs select canonical full enumeration. A stationary reference with zero endpoint velocities gives $z=0$. The gate uses two matrix-vector products and has no access to the release index, phase label, future observations or solver outcomes. Only the original strict lower/upper comparison can eliminate a candidate. Provided the canonical scan returns normally and the original certificate assumptions hold, either branch returns its winning horizon, objective and complete torque queue. [Certificate assumptions and fallback](../piper_screening/certificate.md)

Development used the original four combinations of transfer duration (5.4 or 6.6 s) and signed initial joint-1 position and velocity offset. Among 12 candidate thresholds, the registered rule required retaining every hold saving and bypassing certification on at least 90% of the original full-work motion requests in **each** development condition. It then maximized retained motion candidate savings. On 1,600 development releases, the chosen threshold bypassed 552/586 full-work motion requests and retained 1,988/1,990 original motion savings and all 3,188 hold savings. The nominal 6 s trajectory and measured latencies played no role in selection. [Development protocol](../piper_screening/data/gate_development/protocol.json) · [All thresholds and per-condition counts](../piper_screening/data/gate_development/selection.json)

## Frozen inputs

All three methods ran in each of six orders on each of the original 400 inputs. The timer starts from identical available arrays and includes the gate, certification, discretization, candidate solves, torque validation and queue copying. Full, original PACES and gated PACES used the same shared Threadripper PRO 7965WX workstation, logical CPU 23, single-threaded numerical libraries and ordinary GC. All timings below come from this repeat. [Environment and order](data/frozen/protocol.json) · [Per-request timings and stop witnesses](data/frozen/calls.jsonl.gz) · [Results by group and sweep](data/frozen/summary.json)

| Inputs | Full P95 (ms) | Original PACES P95 (ms) | Gated PACES P95 (ms) | Solves per sweep, full / original / gated | Requests routed to PACES |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motion (300) | 1.040 | 1.200 | 1.147 | 2,700 / 2,183 / 2,183 | 161/300 |
| Prior full-work motion subset (147) | 1.069 | 1.236 | 1.193 | 1,323 / 1,323 / 1,323 | 8/147 |
| Hold at destination (100) | 1.018 | 0.372 | 0.379 | 900 / 103 / 103 | 100/100 |
| Whole episode (400) | 1.032 | 1.194 | 1.112 | 3,600 / 2,286 / 2,286 | 261/400 |

![Frozen motion and hold P95 for all three planners, with the candidate counts and gate cost.](frozen_gate.png)

The gated method lowered motion P95 relative to original PACES in all six sweeps. With the gate included, its pooled motion P95 fell by 4.4%. Full enumeration was still 0.106 ms faster at that percentile. On the 147 targeted inputs, median paired request time fell by 167 µs. The gate itself cost 10.23 µs at the motion P95. The eight remaining full-work requests admitted by the gate incurred the original certification costs as well. On the hold inputs, both screened methods returned after one solve 97 times and after two solves three times. The gate added 7.54 µs to the pooled hold P95.

On the benchmark host each screened method matched full enumeration bitwise in all 2,400 same-input comparisons, including every torque row beyond the first. The producer archive contained 19,710 torque scalars per sweep. Every early stop passed an additional check against all omitted canonical candidate costs. The cross-host maximum differences against the original macOS archive were below 9.29e-17 in objective and 1.98e-13 N·m in torque. [Per-input canonical scores and queues](data/frozen/decisions.jsonl.gz)

## Measured-delay closed loop

The first campaign rotated methods between whole episodes on the shared host. Each budget includes all six method orders on the same nominal, unloaded transfer. Motion and hold are assigned by the time of the observation. The simulator charges measured elapsed time from observation to validated queue copy to each controller, rounds delivery up to its next 2 ms actuator tick and advances the nonlinear plant using the installed torque queue. The 20 ms planning release and 50/100 ms delivery budgets have different roles. [Full input and actuator logs](data/delayed) · [Scheduler](delayed.py)

| Budget | Motion P95 (ms), full / original / gated | Hold P95 (ms), full / original / gated | Rounds with lower gated motion P95 than original |
| --- | ---: | ---: | ---: |
| 50 ms | 2.176 / 1.423 / 1.411 | 2.152 / 0.580 / 0.597 | 3/6 |
| 100 ms | 2.162 / 2.493 / 1.481 | 2.165 / 0.820 / 0.585 | 5/6 |

There was substantial between-episode variation. At 100 ms, the six original-PACES motion P95s ranged from 1.389 to 2.566 ms. At 50 ms, gated PACES improved the pooled motion P95 by 0.012 ms while half the rounds favored original PACES. These pooled timing differences include variation across the sequential service windows.

All 36 episodes succeeded and all 14,400 scheduled releases installed within budget. Every controller's median confirmed settling time was 6.102 s. There were zero observed joint, torque, contact or clearance violations across 144,000 physics steps. At both budgets gated PACES had median execution cost 0.1828 and median final tool position error 0.305 mm. On the 4,800 closed-loop inputs actually encountered by gated PACES, a fresh full scan reproduced every horizon, objective and all 238,188 torque scalars bitwise. Re-running original PACES on all 1,200 of its hold inputs also reproduced every stop location and candidate count. [Grouped and per-round metrics](data/delayed/summary.json) · [Independent physics and decision replay](data/delayed_verification.json)

### Confirmation with interleaved planning releases

To examine the variation between whole-episode timing windows, we kept the algorithm and threshold fixed and repeated both budgets. Three independent simulated arms each retained their own observations, queues, physics state and measured service delay. At each 20 ms planning release the three methods ran successively on CPU 23. The order rotated by release and across six rounds, giving every release index all six permutations. Each simulated arm incurred only its own measured planning time. This pairing gives all methods closer service windows, with a different cache and runtime context from the whole-episode runs. [Measurement and reconstruction code](interleaved.py)

| Budget | Phase | Full P95 (ms) | Original PACES P95 (ms) | Gated PACES P95 (ms) | Gated change vs original |
| --- | --- | ---: | ---: | ---: | ---: |
| 50 ms | Motion | 1.586 | 1.625 | 1.474 | −9.3% |
| 100 ms | Motion | 1.367 | 1.528 | 1.413 | −7.5% |
| 50 ms | Hold | 1.647 | 0.634 | 0.647 | +2.1% |
| 100 ms | Hold | 2.323 | 0.813 | 0.837 | +2.9% |

At each budget gated PACES reduced motion P95 relative to original PACES in all six rounds. Its hold P95 remained 61–64% below full enumeration, with 14–24 µs overhead relative to original PACES in the pooled hold measurements. At 50 ms, gated PACES delivered 2,397/2,400 scheduled updates. At simulated times 7.10 and 7.28 s in two different repeats, two hold requests took 44.10 and 27.16 ms. They finished within the 50 ms budget but kept the worker occupied at three subsequent 20 ms releases. Both plans needed one candidate solve. Recorded certification including the gate took 0.232 and 0.194 ms respectively. These logs do not identify the cause of the remaining service time. All three methods had 2,400/2,400 effective deliveries in the 100 ms group. Across both budgets all 36 confirmation episodes settled with zero violation ticks. For gated PACES the independent full-scan replay matched every one of 4,797 launched decisions and all 238,104 torque scalars bitwise. On its 1,197 hold inputs, original and gated PACES had identical stops on every request, each solving 1,341 candidates. [Grouped results and six round values](data/interleaved/summary.json) · [Compact per-release archives](data/interleaved) · [Verification report](data/interleaved_verification.json)

The subsequent hold-tail investigation reconstructs both slow inputs, separates Linux run-queue wait, QP thread time and GC pauses in complete episodes, and evaluates a preallocated physics recorder with the same three planners. [Diagnostic clocks and 12-round release-interleaved confirmation](../piper_hold_tail/README.md)

## Reproduce

Run at the repository root with CPython 3.13. Use fresh output directories for new measurements. The published runs ran on logical CPU 23 of a shared workstation with ordinary GC. On Linux, append `--cpu 23` to each measurement command if CPU 23 is available, or select another available CPU and report the change.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_gate.diagnose
python -B -m experiments.piper_screening.gate_development --out rerun/piper-gate-dev
python -B -m unittest discover -s tests -p 'test_piper*.py'
python -B -m experiments.piper_gate.frozen run --out rerun/piper-gate-frozen
python -B -m experiments.piper_gate.frozen verify --data rerun/piper-gate-frozen
python -B -m experiments.piper_gate.delayed run --out rerun/piper-gate-delayed
python -B -m experiments.piper_gate.delayed verify --data rerun/piper-gate-delayed --require-bitwise
python -B -m experiments.piper_gate.interleaved run --out rerun/piper-gate-interleaved
python -B -m experiments.piper_gate.interleaved verify --data rerun/piper-gate-interleaved --require-bitwise
```

The solver uses the published threshold of 0.25. A fresh development run writes the candidate rankings and selection to its own directory. To check the published files, supply the corresponding `experiments/piper_gate/data` subdirectory to each verifier. The compact confirmation archive records full-precision torque queues, wall times and SHA-256 digests of frozen inputs and physical channels. It uses bitwise physical replay on a compatible numerical platform. Append `--expand-to rerun/piper-gate-expanded` to confirmation verification to retain all reconstructed six-axis input and physics arrays. The whole-episode archive includes the original arrays directly.

For the frozen-input figure, install Matplotlib and run `python -m experiments.piper_gate.plot`. Pass `--summary rerun/piper-gate-frozen/summary.json --out rerun/piper-gate.png` to plot a new run.

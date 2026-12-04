# PiPER full-scan fallback

This benchmark measures the cost of choosing whether to certify a PiPER replan. The 147 motion inputs were registered using an exhaustive outcome of the original ungated prefix search. The previous PACES gate sent 146 of these directly to full scan and attempted certification on one. The subgroup definition, the 0.125 gate threshold and all nine candidate horizons were fixed before timing. [Previous benchmark](../piper_no_gain/README.md)

## What accounted for the previous 8.7 µs?

Across the 24 previous frozen sweeps, the difference between the two planners' P95s was +8.73 µs on the 147 inputs. Restricting both planners to the 146 direct fallbacks gave +2.21 µs. Even the two observations bracketing the pooled gated P95 were direct fallbacks. What makes the single open input consequential is where its 24 observations enter the ordered distribution. Replacing those times with the paired full-scan times while keeping all other observations fixed changed the difference from +8.73 to +2.25 µs. This retrospective calculation describes rank sensitivity. A planner would still have to decide whether to attempt certification. [Historical ranks and stage clocks](data/profile_summary.json)

Probes on `soar` counted one dynamics build, one prediction and nine candidate solves on each direct fallback in both planners. On the previous gated path the endpoint feature acquired the mass and reference buffers before the full scan checked them again. In the lightly probed replay the gated wrapper outside the canonical scan cost an extra 2.18 µs (paired median). The identical scan itself varied by +4.22 µs, and queue validation and copy differed by −0.01 µs. On the one input where the gate opened, generating a dual proposal took 38.6 µs (median) and eliminated no candidate. Probe clocks and marginal P95s measure different quantities. [Probes and raw samples](data/profile) · [Profiler](profile.py)

## Shared input validation and a cheaper rejection

A native function acquires each of the nine input buffers once. It checks shapes, finite values, mass symmetry, nonnegative damping and ordered joint and torque limits. For ordinary binary64 inputs on the canonical grid it also evaluates the gate from the same mass and reference views. The full-scan baseline uses the identical validator with the gate switched off. Unusual inputs and unsupported floating-point modes use the original canonical input checks. Both paths use the existing dynamics, QP solver, feasible-control checks, objective, candidate order and tie rule. [Planner](planner.py) · [Native input checks](frontend.c)

The effort estimate accumulates nonnegative squares over six rows. When the first row's partial ratio strictly exceeds 0.125, subsequent finite terms cannot restore admission. An invalid final ratio would also reject admission. All other cases use the full expression in its original arithmetic order, including equality at the threshold. The shortcut can only direct the planner to a full scan. Dropping a candidate still requires the original strict separation between a certified lower bound and a feasible upper bound. We retained the threshold chosen on four development transfers. [Certificate and numerical assumptions](../piper_motion_tail/native_certificate.md) · [Gate selection](../piper_no_gain/data/selection.json) · [Boundary and equivalence tests](../../tests/test_piper_direct_fallback_planner.py)

## Protocol

The frozen crossover uses four planners in each sweep: the archived full scan, full scan with the shared validator, the previous PACES gate and the new PACES gate. We repeat all 24 execution orders twice, alternating input order by sweep. Wall time starts before dispatch and ends after validating and copying the selected queue. An exhaustive reference verifies the horizon, binary64 objective, all six-axis commands, every candidate score in the evaluated prefix and the actual scores of each certified suffix. The paired 95% intervals resample whole sweeps 2,000 times on the fixed input population. [Frozen protocol and per-request records](data/frozen)

The primary MuJoCo campaign uses the shared-validator full scan. A second campaign uses the archived full scan. Both include the previous and new PACES planners. Within a campaign, three independent plants start at the same state each round, and their methods alternate order at each 20 ms release. Each plant receives the latency of its own planner and installs the valid queue at the next eligible 2 ms tick. We compare overall motion P95, and separately compare requests whose complete observed state matches for all three planners at the same release. Live membership is determined offline by running the original ungated planner on the observed inputs. Each budget has twelve rounds. The experiments use single-threaded numerical libraries and normal GC on the shared `soar` workstation (Threadripper PRO 7965WX, logical CPU 23, SMT sibling 47). Physical core exclusivity was unverified. [Release and matching logic](closed_loop.py)

## Frozen results

| Inputs | Archived full P95 (ms) | Shared-validator full P95 (ms) | Previous PACES P95 (ms) | New PACES P95 (ms) | New minus shared-validator full (µs, 95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 147 unproductive motion inputs | 1.97382 | 1.89784 | 1.97905 | 1.90040 | +2.55 [−1.49, +10.71] |
| 146 direct fallbacks within that group | 1.97380 | 1.89809 | 1.97835 | 1.89987 | +1.78 [−2.35, +9.17] |
| All 300 moving inputs | 1.97365 | 1.89713 | 1.95465 | 1.87598 | −21.15 [−70.41, −10.10] |
| All 100 hold inputs | 1.96996 | 1.89727 | 0.55408 | 0.47366 | −1,423.62 [−1,431.93, −1,357.17] |

In the same four-way run the previous gate was 5.23 µs slower than its archived full scan on the 147 inputs. The new gate beat that archived full scan by 73.43 µs. Giving both methods the same validator narrowed the difference to +2.55 µs, with an interval spanning zero. The paired median overhead on the 146 direct fallbacks was 1.14 µs. The single input admitted for certification still required all nine solves. Across its 48 repetitions, its paired median overhead relative to shared-validator full scan was 89.73 µs. Physical-host scheduling and frequency were uncontrolled. Even the archived full scan's per-sweep P95 on the 147 inputs ranged from 0.99 to 2.09 ms in this run. Each reported comparison uses planners timed in the same crossover. [Raw timings, checksums, decisions and intervals](data/frozen/summary.json)

All 76,800 timed returns matched the canonical horizon, objective and full torque queue. Both PACES versions produced the same gate outcomes, evaluated prefix, strict bounds and stopping positions throughout the 400 frozen inputs. The first-row test triggered on 145 of the 146 direct fallbacks. All 100 frozen hold requests retained their early stops. [Frozen verifier](frozen.py)

A separate three-arm microbenchmark timed native validation alone, validation with the full six-row feature, and validation with the first-row cutoff. It compared the same 400 frozen inputs and checked their hashes and gate outcomes before and after 921,600 calls. On the 146 direct fallbacks, the paired median incremental cost over validation alone was 31.8 ns for all six rows and 15.8 ns for the cutoff. The arithmetic shortcut saved 16.0 ns per call in this isolated test. The larger service-time gain over the archived solver includes the input-validation improvement shared with full scan. [Batched timings and paired differences](data/frontend_probe_summary.json)

## Closed-loop results

The primary comparison gives both full scan and new PACES the shared input validator. Each row contains 3,600 moving and 1,200 hold releases per planner.

| Budget | Motion P95 (ms), shared full / previous PACES / new PACES | New minus shared full, µs (95% interval) | Hold P95 (ms), shared full / new PACES | New queues installed |
| --- | --- | --- | --- | ---: |
| 50 ms | 1.2243 / 1.2309 / 1.1792 | −45.1 [−92.3, +36.5] | 1.2165 / 0.4574 | 4,800/4,800 |
| 100 ms | 1.1817 / 1.2031 / 1.1547 | −27.0 [−52.5, −9.2] | 1.1685 / 0.4539 | 4,800/4,800 |

All 24 optimized transfers settled, with median confirmed settling at 6.102 s, zero constraint-violation ticks and zero missed releases. Each budget retained all 1,200 hold stops and used 1,344 candidate solves during hold, compared with full scan's 10,800. Motion required 26,484 solves versus 32,400. New PACES also beat the previous PACES motion P95 by 51.7 and 48.4 µs at the two budgets. [Outcomes, round statistics and measured latencies](data/closed_loop_matched/summary.json)

Independent physical replay of the primary campaign checked 288,000 MuJoCo steps. A fresh canonical full scan on each of the optimized planner's 9,600 actual requests reproduced every selected horizon, objective and all 476,352 torque scalars bitwise. All 2,400 hold stopping positions and candidate counts also matched the original ungated PACES solver. [Producer-side verification](data/verified_matched.json)

None of the motion observations from the new closed loop exactly matched a frozen member of the 147. Within the three-way, same-input intersection the original ungated solver needed all nine candidates on 1,702 requests at 50 ms and 1,788 at 100 ms. The new-minus-shared-full P95 differences on those requests were +5.6 µs [−9.2, +37.1] and −12.1 µs [−29.3, +10.4]. Restricting further to the previous gate's observed direct fallbacks gave +4.4 µs [−10.4, +38.9] on 1,690 and −14.4 µs [−30.8, +7.2] on 1,776. These intervals measure the uncertainty of the difference. Establishing equivalence would require a declared tolerance. [Per-round same-input intersections](data/closed_loop_matched/subgroups.json)

In the separate campaign with the archived full scan, its motion P95 was 1.8061/1.1907 ms at 50/100 ms. New PACES measured 1.4797/1.1367 ms in those same runs. Both budgets again returned all 4,800 optimized plans on time and reproduced all hold stops. At 50 ms one round had no three-way matched no-gain inputs, so the protocol reports the observed subgroup quantiles and leaves the paired interval empty. [Archived-frontend sensitivity run](data/closed_loop_canonical/summary.json) · [Round coverage and matched observations](data/closed_loop_canonical/subgroups.json) · [Independent replay of the archived-frontend comparison](data/verified_canonical.json)

## Reproduce

Use the repository root, the pinned reviewer dependencies and a C11 compiler with the active Python development headers. The recorded environment used CPython 3.13.9. Use a free logical CPU on your host in place of 23. Run the timing commands sequentially with fresh output directories.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_motion_tail.second --build-native
python -B -m experiments.piper_direct_fallback.frontend
python -B -m unittest discover -s tests -p 'test_piper*.py'
pkg=experiments.piper_direct_fallback
out=rerun/piper-direct
python -B -m "$pkg.profile" run --cpu 23 --out "$out/profile"
python -B -m "$pkg.profile" report --data "$out/profile" --out "$out/profile_summary.json"
python -B -m "$pkg.frozen" run --cpu 23 --rounds 48 --out "$out/frozen"
python -B -m "$pkg.frozen" verify --data "$out/frozen"
for reference in matched canonical; do
    python -B -m "$pkg.closed_loop" run --cpu 23 --rounds 12 --reference "$reference" --out "$out/closed_loop_$reference"
    python -B -m "$pkg.closed_loop" verify --data "$out/closed_loop_$reference" --out "$out/verified_$reference.json"
done
python -B -m "$pkg.frontend_probe" run --cpu 23 --out "$out/frontend_probe"
python -B -m "$pkg.frontend_probe" report --data "$out/frontend_probe" --out "$out/frontend_probe_summary.json"
```

The closed-loop verifier uses the producer's numerical environment to replay the physics and independently re-solve the actual optimized inputs with the archived full scan. Frozen result fingerprints and summary statistics can also be checked from the recorded files on a different host.

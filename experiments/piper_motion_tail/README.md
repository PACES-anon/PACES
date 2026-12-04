# PiPER motion-phase planning latency

The previous array-recorder campaign measured a motion P95 gap of 17.99 µs at the 50 ms budget and 40.83 µs at the 100 ms budget between gated PACES and full scan. These values subtract the two marginal percentiles. The request at one method's 95th percentile can differ from the request at the other's. We reconstructed ranks in that archive, profiled identical inputs separately, then measured the complete planner without profiling wrappers. [Original archive](../piper_hold_tail/data/paired/array)

In the final release-interleaved confirmation, optimized motion P95 was 1.188 ms at the 50 ms budget and 1.189 ms at 100 ms. Full scan was 1.194 and 1.197 ms in the same runs. Gated PACES installed every scheduled queue and retained every hold stop. The scheduling-only experiment and the final compiled checker have separate timing populations. [Final closed-loop measurements](data/native_closed_loop/summary.json)

## Where the time went

In the historical 93rd–97th percentile band, 92/144 gated requests at 50 ms and 118/144 at 100 ms opened the gate. Among those open requests, median gate time was about 11 µs at both budgets. Median certification after the gate was 202 µs. Full scan evaluated nine candidates on every request in this band.

A separate paired probe run on the same shared workstation used all 300 frozen motion inputs and alternated full scan and gated PACES four times per input. The QP call and the certificate's nested dual proposal were timed separately from the rest of bound validation. The table gives medians within groups, including observer overhead.

| Original gate decision on a motion input | Inputs | Gated minus full, paired median |
| --- | ---: | ---: |
| Bypass certification and enumerate | 139 | +11.4 µs |
| Start certification and still solve all nine QPs | 8 | +197.1 µs |
| Start certification and stop early | 153 | −31.3 µs |

Among the 161 gate-open inputs, median request time inside the dual proposal was 62.7 µs, exclusive prefix-floor validation 48.6 µs, feasible upper validation 33.1 µs, applicability checks 16.3 µs and time-floor evaluation 13.0 µs. These are per-stage medians over requests. They do not sum to the difference between the pooled P95s. [Profiling code](profile.py) · [Raw clocks](data/profile) · [Attribution and historical percentile bands](data/profile_summary.json)

## Schedule the expensive checks

For the shared prefix of length $k$, evaluate its running tracking cost at **zero bias-relative torque**. This is a trial point for the unconstrained prefix relaxation, so in exact arithmetic its cost upper-bounds the best possible lower bound from that relaxation. If even this estimate plus the horizon's time charge fails to reach the incumbent, solve the next canonical candidate and reconsider at the next horizon. The floating-point estimate only schedules proof work. An inaccurate estimate can lead to another solve or another attempted certificate. Pruning still requires the published, outward-guarded lower bound to exceed the validated upper bound strictly.

The implementation defers the domain check until a stop is plausible and caches the downward-rounded time terms by horizon grid, sample period and time price. The state-dependent estimate, witnesses and upper bound are local to each request. All methods call the same canonical QP routine. The previous gate threshold, constraints, tie rule and solver tolerances are retained. [Planner](optimized.py) · [Original bound and rounding argument](../piper_screening/certificate.md)

## Scheduling-only frozen replay

The three methods used all 400 published inputs in six sweeps, giving every input each of the six service orders. The timer includes dispatch, all certification, all QPs, queue validation and a full queue copy. The verifier compares the selected horizon, objective and all six torque columns bitwise with full scan on the same numerical backend. It also checks each solved objective prefix, and checks every reported lower bound against the minimum of the exhaustively solved suffix.

| Frozen inputs | Full scan P95 | Previous gate P95 | Optimized P95 | Candidates per sweep, full / prior / optimized |
| --- | ---: | ---: | ---: | ---: |
| 300 motion | 1.014 ms | 1.107 ms | 1.049 ms | 2,700 / 2,183 / 2,183 |
| 100 hold | 1.016 ms | 0.378 ms | 0.385 ms | 900 / 103 / 103 |

The 153 motion stops and all 100 hold stops were retained. Motion certification P95 fell from 198.3 to 142.2 µs. The remaining optimized-minus-full motion P95 gap on frozen inputs was 35.3 µs. The same-backend decisions were bitwise identical in all six sweeps. The largest differences against the older archived numerical platform were 9.3 × 10⁻¹⁷ in objective and 2.0 × 10⁻¹³ N m in torque. [Frozen inputs, decisions and timings](data/frozen) · [Rebuild and verify](frozen.py)

## Scheduling-only closed loop

Full scan, the previous gate and the optimized gate each drive an independent MuJoCo arm from the same nominal start on the published unloaded transfer. At every 20 ms planning release, the three methods run successively on logical CPU 23 of the shared AMD Threadripper PRO 7965WX workstation. Their order rotates across releases and rounds. Each simulated actuator installs a valid queue on a 2 ms tick using that arm's own measured turnaround. The numeric physics recorder, single-threaded linear algebra and ordinary GC apply to all three arms. Each budget has 12 rounds. The prespecified interval is a 2,000-draw paired round bootstrap of the difference in pooled motion P95, resampling complete runs together. It describes timing variability on this transfer and host.

| Budget | Motion P95, full / prior gate / optimized | Optimized minus full, paired 95% interval | Hold P95, full / prior / optimized | Optimized deliveries |
| --- | --- | --- | --- | ---: |
| 50 ms | 1.186 / 1.252 / 1.206 ms | +19.9 µs [+16.6, +22.7] | 1.185 / 0.543 / 0.546 ms | 4,800/4,800 |
| 100 ms | 1.185 / 1.250 / 1.205 ms | +19.8 µs [+13.6, +29.1] | 1.179 / 0.541 / 0.550 ms | 4,800/4,800 |

At both budgets, the scheduling change alone reduced motion P95 by about 46 µs relative to the previous gate, in 12/12 rounds. In the hold, gated methods solved 1,344 candidates per budget versus 10,800 for full scan. All 72 episodes settled with zero violation ticks. All 28,800 planned releases across the three methods installed within budget. The previous archive and this campaign each have their own full-scan baseline. [Per-release queues, clocks and pooled and per-round statistics](data/closed_loop) · [Producer-side independent verification](data/closed_loop_verification.json)

## Final compiled checker

The final version retains the scheduling rule and the candidate QP backend. A CPython extension fuses the small array reductions for the effort gate, numerical support check, prefix lower validation and feasible-witness upper validation. SciPy still supplies the unconstrained dual proposal. The implementation reads the original strided arrays and uses a larger floating-point safety allowance for the new reduction order. An unsupported numerical domain or failure to establish strict bound separation continues enumeration. The benchmark checks each optimized request reached the intended implementation. Building and loading the extension precede formal timing. All per-request work required to return the queue stays inside the timer. [Implementation](second.py) · [Numerical contract](native_certificate.md)

The second campaign repeated the frozen comparison for twelve balanced sweeps (14,400 total calls), followed by twelve release-interleaved closed-loop rounds at each budget. Each method ran on the same logical CPU with the original recorder fix and ordinary GC. Within this frozen comparison, motion P95 was 1.0199 ms for full scan, 1.1068 ms for the previous gate and 1.0206 ms for the final implementation. The remaining gap to full scan was +0.74 µs. The final method retained all 153 motion stops with 2,183 candidate solves per sweep and all 100 hold stops with 103 solves. Motion certification P95 fell from 199.5 to 72.2 µs. For the 147 motion inputs previously identified as unproductive for certification, full-scan P95 was 1.009 ms and the final method was 1.062 ms. [Frozen decisions, timings and checked suffixes](data/native_frozen)

| Budget | Motion P95, full / previous gate / final | Final minus full, paired 95% interval | Hold P95, full / previous gate / final | Final plans installed within budget |
| --- | --- | --- | --- | ---: |
| 50 ms | 1.194 / 1.267 / 1.188 ms | −6.2 µs [−10.4, −2.3] | 1.185 / 0.545 / 0.484 ms | 4,800/4,800 |
| 100 ms | 1.197 / 1.270 / 1.189 ms | −8.0 µs [−11.6, −5.3] | 1.184 / 0.552 / 0.481 ms | 4,800/4,800 |

The final planner's motion P95 was lower than the previous gate in 12/12 rounds at both budgets, and lower than full scan in 10/12 and 12/12 rounds, respectively. Gated motion required 26,412 candidate solves per budget versus 32,400 for full scan. All 1,200 hold requests per budget stopped early, reducing the hold count from 10,800 to 1,344 solves. The three methods settled in every episode with zero recorded violation ticks or missed releases. The results characterize this unloaded nominal transfer on a shared host. [Round-by-round timings, status and checksums](data/native_closed_loop) · [Independent physical and numerical replay](data/native_closed_loop_verification.json)

A fresh full scan on all 9,600 optimized closed-loop inputs matched every horizon, objective and all 476,352 commanded torque scalars bitwise. All 2,400 hold inputs matched the original PACES stopping position and candidate count. The median confirmed settling time was 6.102 s at both budgets, and the final tool-position error was 0.305 mm (median).

The producer's compiled binary also passed 16 positive prefix lower-bound checks and three feasible upper-bound checks against exact rational arithmetic, together with 32 boundary and fallback checks. The audit records the same binary digest as the measured run. [Independent oracle](audit_kernel.py) · [Producer-side report](data/kernel_rational_soar.json)

## Reproduce

Use the repository root with the pinned reviewer dependencies. The compiled implementation also needs a C11 compiler and the development headers for the active CPython interpreter. Use a fresh output directory and an available logical CPU. CPU 23 was used on the measurement host with CPython 3.13.9. Run each timing campaign separately.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_piper*.py'
python -B -m experiments.piper_motion_tail.profile run --cpu 23 --out rerun/motion-profile
python -B -m experiments.piper_motion_tail.profile report --data rerun/motion-profile --out rerun/motion-profile.json
python -B -m experiments.piper_motion_tail.frozen run --cpu 23 --out rerun/motion-frozen
python -B -m experiments.piper_motion_tail.frozen verify --data rerun/motion-frozen
python -B -m experiments.piper_motion_tail.closed_loop run --cpu 23 --rounds 12 --out rerun/motion-loop
python -B -m experiments.piper_motion_tail.closed_loop verify --data rerun/motion-loop --out rerun/motion-loop-verification.json

python -B -m experiments.piper_motion_tail.second --build-native
python -B -m experiments.piper_motion_tail.confirm_native frozen --rounds 12 --cpu 23 --out rerun/native-frozen
python -B -m experiments.piper_motion_tail.confirm_native verify-frozen --data rerun/native-frozen
python -B -m experiments.piper_motion_tail.confirm_native closed-loop --rounds 12 --cpu 23 --out rerun/native-loop
python -B -m experiments.piper_motion_tail.audit_kernel --out rerun/rational.json
python -B -m experiments.piper_motion_tail.confirm_native verify-closed-loop --data rerun/native-loop --out rerun/native-loop-verification.json
```

The closed-loop verifier reconstructs the physics and exact inputs from the selected queues and measured returns on the producer's numerical platform. It independently re-solves the optimized requests by full scan and the hold requests by original PACES. The archive retains per-release wall time, gate/certificate time, candidate count, stop position, full queue and fingerprints for the comparison.

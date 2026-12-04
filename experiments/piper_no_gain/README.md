# PiPER motion inputs where certification saves no solves

The original prefix search solved all nine candidate horizons on 147 of the 300 moving inputs in the frozen PiPER transfer. We identified this group using the archived ungated search, then retained its membership for all comparisons. This experiment measures the cost of deciding whether to certify a request when a full scan is ultimately necessary. [Registered input selection](../piper_gate/frozen.py) · [Original input archive](../piper_transfer/README.md)

## Where the previous 52.9 µs went

In the previous twelve-sweep campaign the 147-input P95 was 1,008.9 µs for full scan and 1,061.8 µs for native gated PACES. That gate sent 139 inputs straight to full scan. Their paired median overhead was 6.3 µs. It opened certification on the other eight inputs and still solved all nine candidates. Their paired median overhead was 87.5 µs. These eight inputs contributed 51 of the 71 observations between the 93rd and 97th latency percentiles of the gated run. The two P95s rank requests separately, so their difference measures the effect on the distribution. [Original timings](../piper_motion_tail/data/native_frozen) · [Rank and stage analysis](data/profile_summary.json)

An eight-sweep instrumented replay isolated the largest extra operation. Each open request generated one dual proposal at a median cost of 37.72 µs. Native prefix validation took 3.36 µs and checking the numerical domain took 4.06 µs. None reached the feasible-upper-bound check. The same nine QP calls also took a paired median of 12.58 µs longer in the probed open group. These are stage medians measured with probes. The formal timings below use the ordinary planner. [Exclusive stage clocks](data/profile) · [Profiler](profile.py)

## Gate and numerical contract

The gate uses the existing normalized endpoint-effort estimate. Four development transfers vary speed and initial joint offsets. We required the gate to bypass every unproductive motion check and retain all hold savings in each development transfer. Of the thresholds meeting both conditions, we selected the one with the largest total motion solve savings, with ties going to the smaller threshold. This selected 0.125, down from 0.25. On the four development transfers the new gate bypassed 586/586 unproductive checks, retained 1,958 of the previous gate's 1,988 avoided motion solves, and kept all 3,188 avoided hold solves. The nominal transfer was held out. [Development cases and selection rule](selection.py) · [Threshold sweep](data/selection.json)

When the estimate exceeds the threshold, the planner immediately calls the canonical full scan with the original inputs. Only requests admitted for certification pay for its numerical contract checks. The estimate can select a code path. Only a validated lower bound strictly above the incumbent's feasible upper bound can eliminate candidates. Unsupported inputs fall back to enumeration. Both paths use the same candidate QP, bounds, precision and tie rule. [Planner](planner.py) · [Numerical contract](../piper_motion_tail/native_certificate.md)

## Frozen input replay

Each of 24 sweeps ran all three methods on the same 400 inputs. The schedule balanced the six method orders and alternated sweep direction. Timing includes dispatch, certification, candidate solves and copying the selected queue. The intervals below resample whole paired sweeps 2,000 times with the inputs held fixed. They describe timing variation on this workstation. [Protocol](data/frozen/protocol.json) · [Raw calls, decisions and verification inputs](data/frozen)

| Population | Full scan P95 (ms) | Previous gate P95 (ms) | New gate P95 (ms) | Candidate solves per sweep, full / previous / new |
| --- | ---: | ---: | ---: | ---: |
| Registered 147 unproductive motion inputs | 1.0195 | 1.0693 | 1.0282 | 1,323 / 1,323 / 1,323 |
| All 300 motion inputs | 1.0225 | 1.0330 | 1.0034 | 2,700 / 2,183 / 2,191 |
| All 100 hold inputs | 1.0239 | 0.3121 | 0.3132 | 900 / 103 / 103 |

On the 147 inputs, unnecessary certificate openings fell from eight to one. Gate and certificate P95 fell from 60.53 to 2.92 µs. The gap to full scan shrank by 82.5% in this repeat, from 49.83 to 8.73 µs. The new gate was faster than the previous gate in all 24 sweeps. The remaining difference from full scan had a paired 95% interval of +0.99 to +16.58 µs. Over all motion inputs the new gate gave up eight marginal early stops (153 became 145) and reduced P95 by 19.10 µs relative to full scan. All 100 hold stops and their candidate counts matched. Verification compared every timed return to the exhaustive solution and checked the certified bound against each omitted candidate's actual score. Horizon, objective and every entry of the six-axis queue matched bitwise on the same backend. [Results and paired intervals](data/frozen/summary.json)

## Release-interleaved MuJoCo closed loop

Each budget ran twelve rounds. Three independent plants started from the same state in each round, with the planners interleaved at each 20 ms release. Each plant experienced its own planner's measured delay on a 2 ms control tick. Both formal campaigns ran on shared `soar`, an AMD Threadripper PRO 7965WX, pinned to logical CPU 23 with single-threaded BLAS and ordinary Python GC. The recorded configuration identifies SMT sibling 47. Physical-host exclusivity was unverified. [Schedule, environment and method identities](data/closed_loop/protocol.json)

| Budget | Motion P95 (ms), full / previous / new | New minus full, µs (paired 95% interval) | Hold P95 (ms), full / previous / new | New plans installed on time |
| --- | --- | --- | --- | ---: |
| 50 ms | 1.220 / 1.213 / 1.198 | −21.8 [−50.7, −10.8] | 1.202 / 0.489 / 0.480 | 4,800/4,800 |
| 100 ms | 1.214 / 1.207 / 1.195 | −18.9 [−42.8, −10.0] | 1.215 / 0.506 / 0.503 | 4,800/4,800 |

At each budget all 1,200 new hold requests stopped early, requiring 1,344 candidate solves versus 10,800 for full scan. Each planner settled in all 12 episodes at each budget, with a median confirmed settling time of 6.102 s, zero violation ticks and zero missed releases. An independent replay checked all 288,000 physics steps and compared a fresh full scan to all 9,600 new-gate requests. All selected horizons, objectives and 476,352 torque entries matched bitwise. The original ungated prefix solver independently matched the stopping position and work on all 2,400 new-gate hold requests. [Timing and task outcomes](data/closed_loop/summary.json) · [Independent verification](data/closed_loop_verification.json)

Execution delays change the state in the closed loop. None of the optimized motion inputs had an exact hash match to the registered 147. We therefore reran the original ungated search offline on every distinct observed optimized motion input (397), then compared the requests that needed all nine candidates and whose complete input matched for all three controllers at the same release and round. At 50 ms there were 1,776 such releases. Their P95s were 1,217.2 / 1,265.1 / 1,233.4 µs for full / previous / new. At 100 ms the corresponding 1,788 releases measured 1,217.7 / 1,254.9 / 1,219.6 µs. The remaining new-minus-full differences were +16.2 µs [−0.2, +42.5] and +1.9 µs [−20.5, +20.4]. Both intervals span zero. These data support a narrower gap on the difficult subset and a lower P95 across the complete motion phase. Formal latency equivalence would require a prespecified tolerance. [Membership, intersections and round intervals](data/closed_loop/subgroups.json)

## Reproduce

Run from the repository root with the reviewer dependencies, a C11 compiler and the matching CPython development headers. The host used CPython 3.13.9. Choose an available logical CPU on another host and substitute its ID for 23. Run the three timing campaigns sequentially and use fresh output directories.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_motion_tail.second --build-native
python -B -m unittest discover -s tests -p 'test_piper*.py'
python -B -m experiments.piper_no_gain.selection --out rerun/no-gain-selection.json
python -B -m experiments.piper_no_gain.profile run --cpu 23 --out rerun/no-gain-profile
python -B -m experiments.piper_no_gain.profile report --data rerun/no-gain-profile --out rerun/no-gain-profile.json
python -B -m experiments.piper_no_gain.frozen run --cpu 23 --rounds 24 --out rerun/no-gain-frozen
python -B -m experiments.piper_no_gain.frozen verify --data rerun/no-gain-frozen
python -B -m experiments.piper_no_gain.closed_loop run --cpu 23 --rounds 12 --out rerun/no-gain-loop
python -B -m experiments.piper_no_gain.closed_loop verify --data rerun/no-gain-loop --out rerun/no-gain-loop-verification.json
```

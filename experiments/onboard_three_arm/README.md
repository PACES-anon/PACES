# Onboard replay: Full, PACES and fixed N=30 SQP

This experiment compares Full, PACES and fixed-horizon SQP using the same 144 frozen input records as the [completed two-arm board replay](../onboard_results_20261122/README.md), with all three methods interleaved on one pinned CPU per board. The Orange Pi 5 Max 16 GB and Jetson AGX Orin 64 GB acquisitions use the same frozen numerical protocol and remain separate; their timings are not pooled. The earlier Orange Pi two-arm acquisition also remains separate.

## Orange Pi 5 Max 16 GB

**Status: completed and verified, 22 November 2026 (Mac client date).** All 864 Full/PACES pairs preserve the complete return bitwise. All 2,592 returns are valid; the fixed N=30 arm passes its independent complete-queue, nominal-objective and residual checks. The board's source-bound verifier and the independent reporting `--check` pass. All six repetitions are deterministic within each method. The complete three-arm acquisition is retained separately from the earlier two-arm run.

| Cohort | Method | P50 (ms) | P95 (ms) | Valid complete queue within 5 ms |
| --- | --- | ---: | ---: | ---: |
| First / no prior queue | Full | 23.086 | 24.863 | 0/288 (0%) |
| First / no prior queue | PACES | 12.844 | 14.024 | 0/288 (0%) |
| First / no prior queue | Fixed N=30 SQP | 6.218 | 7.199 | 0/288 (0%) |
| Later / history restored | Full | 13.965 | 14.810 | 0/576 (0%) |
| Later / history restored | PACES | 5.051 | 6.218 | 286/576 (49.65%) |
| Later / history restored | Fixed N=30 SQP | 3.058 | 3.323 | 576/576 (100%) |

PACES reduces first/later P95 relative to Full by 10.838/8.591 ms; fixed SQP is faster than PACES by 6.825/2.895 ms at those marginal P95 values. No method reaches 5 ms on the first requests in this acquisition. Ordinary GC remains enabled; no in-timer collection was observed, which does not establish that future interpreter pauses are absent.

First requests select N=40 with Full/PACES and N=30 with fixed SQP. The consistently re-priced feasible rollout score is higher for fixed SQP by a mean 11.790722 (range 4.657064–16.749934): Full/PACES mean 459.128062 versus fixed mean 470.918785, a **2.568% difference relative to the Full mean**. The common physical rollout score is higher by a mean 21.290722 (421.128062 versus 442.418785, 5.056%). Percentages use the ratio of group means, not the mean of per-input percentages. These are same-input predicted scores at different returned horizons, not executed task-cost gains. Their queues have shapes `(40, 4)` and `(30, 4)`: Full retains ten extra stages, while the maximum command difference over the explicitly labeled first 30-stage overlap is 3.502017. No full-sequence identity is asserted for this unequal-length population.

History-restored requests all select N=30. The re-priced score's maximum absolute difference is 6.395e-14, but none of the 576 fixed/Full complete command queues is bitwise identical: maximum absolute motor-command difference is 4.547400e-7. All complete shapes match and all commands were checked. These descriptive errors do not change solver tolerances or relax Full/PACES's exact identity requirement. Because Full and PACES agree bitwise, every fixed-versus-Full numerical difference also applies to fixed-versus-PACES.

## Jetson AGX Orin 64 GB

**Status: completed and verified, 22 November 2026 (Mac client date).** All 864 Full/PACES complete returns match bitwise, all 2,592 returns pass the accepted numerical checks, and the independent report regeneration and `--check` pass. Each method is deterministic across all six repetitions. These samples are not pooled with the Orange Pi data.

| Cohort | Method | P50 (ms) | P95 (ms) | Valid complete queue within 5 ms |
| --- | --- | ---: | ---: | ---: |
| First / no prior queue | Full | 26.874 | 29.192 | 0/288 (0%) |
| First / no prior queue | PACES | 15.047 | 16.034 | 0/288 (0%) |
| First / no prior queue | Fixed N=30 SQP | 7.187 | 8.504 | 0/288 (0%) |
| Later / history restored | Full | 14.974 | 16.077 | 0/576 (0%) |
| Later / history restored | PACES | 5.007 | 6.622 | 288/576 (50%) |
| Later / history restored | Fixed N=30 SQP | 2.924 | 3.289 | 576/576 (100%) |

PACES lowers first/history-restored P95 relative to Full by 13.158/9.455 ms (Full/PACES P95 ratios 1.821/2.428), while remaining slower than fixed SQP by 7.530/3.333 ms at the marginal P95 values. All methods miss 5 ms on the first requests; PACES reaches that threshold on half of history-restored requests, and fixed SQP on all of them. These are valid complete-queue service times, not physical motor publications.

First requests again select N=40 with Full/PACES and N=30 with fixed SQP. Uniformly re-priced feasible rollout means are 459.128062 and 470.918785, respectively; fixed is higher by 11.790722, or 2.568% of the Full mean (paired range 4.657064–16.749934). Common physical rollout means are 421.128062 and 442.418785, a 5.056% difference. These predictions cover different returned horizons and are not executed task-cost improvements. All 288 first-request queue comparisons have shapes `(40, 4)` versus `(30, 4)`; the largest common-30-stage motor-command difference is 3.502017, and Full's ten-stage suffix is preserved for every comparison.

History-restored requests all select N=30. The maximum uniformly re-priced score difference is 6.395e-14, and the maximum error over each complete motor queue is 4.547400e-7. None of the 576 fixed/Full queues is bitwise equal, although all shapes match and the complete commands are numerically close. Full/PACES remain bitwise identical for this population. No raw or material motor-box violations, command correction or refinement fallback occurred in any of the 2,592 returns. The largest SQP residual is 9.327e-7 for fixed SQP and 9.092e-8 for Full/PACES, below the unchanged 1e-6 threshold.

Every Full/PACES certification component is checked against the complete request timer; fixed SQP certification is not applicable. The separately recorded certification P50/P95 (ms), already included in the table above, is 2.358/2.562 for Full first requests, 4.442/4.547 for PACES first requests, 2.459/2.699 for Full history-restored requests, and 0.653/1.863 for PACES history-restored requests. Ordinary GC remains enabled, with zero observed collections in all measured requests; this finite sample does not remove the possibility of future GC tails.

### Deployment and hardware observations

The hardware conditions were recorded before measurement in the [AGX protocol addendum](agx_orin64gb/PROTOCOL_ADDENDUM.md). It retains the original 144 inputs, 742-file numerical source closure, six-pass schedule, controller constraints, solver precision and timing boundaries. The addendum changes the target hardware, not the candidate domain or certificate.

| Setting | Registered AGX condition |
| --- | --- |
| Board | Jetson AGX Orin Developer Kit, 64 GB, Cortex-A78AE |
| System / compiler | Ubuntu 22.04.5, L4T R36.5.0, Linux 5.15.185-tegra / GCC 11.4.0 |
| Python | Isolated CPython 3.12.15; system Python unchanged |
| Native solver targets | HPIPM `GENERIC`; BLASFEO `ARMV8A_ARM_CORTEX_A57` |
| Affinity / numeric threads | Parent and three workers pinned to CPU 4; one BLAS/OpenMP/MKL thread |
| Existing power mode | `MODE_50W`, nvpmodel ID 3; unchanged |
| Existing CPU policy | `schedutil`, exposed range 0.7296–1.4976 GHz; unchanged |

The frequency limit is a cap, not a measured fixed clock. CPU affinity does not establish exclusive ownership of the core; desktop and system services remain running. Hardware observations before and after the run record process load, temperatures, exposed CPU policy and power mode. The solver target retains the same ARM Cortex-A57 build used on the Orange Pi despite the AGX's Cortex-A78AE CPU; compiler and operating-system differences are recorded as platform differences.

The recorded CPU-temperature endpoints are 44.625 and 44.781°C. The exposed cgroup's throttled periods and microseconds are zero at both endpoints; this observation does not exclude ordinary task scheduling interference. CPU 4's policy remains `schedutil` with the same 1.4976 GHz cap, and its time-in-state counter spends 97.313% of the observation window at that cap. The window includes initialization and auditing, so it is not a per-request frequency record. Direct `cpuinfo_cur_freq` reads were permission denied, and the three inactive CV thermal sensors were unreadable; these are retained as `read_errors` rather than invented measurements. The observational reader was corrected and rebound before measurement; no numerical source or timer changed. The AGX timings describe this recorded power/frequency/software configuration and do not establish a general hardware ranking against the Orange Pi.

[install_agx_offline.sh](install_agx_offline.sh) is a separate deployment adapter for the archived [offline installer](../onboard_hover_replay/install_offline.sh). Its only executable change is the destination guard, from the Orange Pi account to `/home/zzxnb/paces-onboard/*/runtime`; explanatory header comments also differ. It checks all archived kit checksums, installs the exact pinned packages into the project-owned runtime, builds and attests the native libraries, and checks that system Python is unchanged. It uses no `sudo`, system package upgrades or global Python changes. The installer, addendum, acquisition script, observer, source bundle and kit checksum list are bound in [pre_run_binding.json](agx_orin64gb/metadata/pre_run_binding.json).

With the checksum-verified offline kit and installer already on the AGX, the isolated installation is:

```bash
base=/home/zzxnb/paces-onboard/20261122
bash "$base/install_agx_offline.sh" "$base/kit-http" "$base/runtime" 4
```

The base kit contains the inherited replay source. The separately hashed three-arm source bundle supplies the four new frozen numerical files; the complete source manifest must match before running. The [registered acquisition script](agx_orin64gb/metadata/run_registered.sh) uses `/home/zzxnb/paces-onboard/20261122/three-arm-01`, requires a fresh run directory and writes before/after hardware records, `replay.log`, the exit code and post-run numerical re-verification. Compilation and restoration of each archived history remain outside the service timer; every online planning and certification operation remains inside it.

## Registered comparison

| Arm | Candidate policy | Initialization | Certification |
| --- | --- | --- | --- |
| Full | Exhaustive registered horizons 30, 35, …, 60 | Selected affine-QP plan seeds nonlinear SQP | All original upper/certificate checks remain charged |
| PACES | Same complete candidate domain, strict interval exclusions | Same selected affine-QP seed and refinement | All online bounds, scheduling and validation charged |
| Fixed SQP | N=30 only, existing `fixed_refined` implementation | Existing zero-input or shifted-history seed | No candidate-exclusion certificate; not applicable rather than a measured zero |

The shared physical dynamics, weights, constraints, SQP precision/residual tests and complete nonlinear queue validation are unchanged. Distinct registered initialization policies are preserved; the comparison does not claim identical initial guesses. Full/PACES must produce bitwise-identical horizons, objectives and complete raw/recovered motor sequences. Fixed SQP is checked independently and may differ because it changes the candidate domain and initialization.

Each fixture receives all six arm permutations once over six passes, with alternating forward/reverse fixture order. There are **864 three-arm groups / 2,592 returns**, comprising **288 first and 576 history-restored returns per arm**. The source contains 48/96 first/later records and 120 unique complete-input hashes. Repeated records are not new independent inputs.

## Timing and objective definitions

All arms use the unchanged `first_tick.run.timed_request` complete-request timer. Native compilation/loading and restoration of the frozen previous queue occur before timing. All online search, certification where performed, SQP, recovery, common full-queue validation and in-timer GC remain included. Serialization/RPC, the independent post-return Python audit and identical explicit post-reply cleanup are outside it. RPC clocks remain separately archived. Ordinary GC remains enabled without forced collection, threshold changes or heap freezing.

“First” means no previous queue after interpreter/native initialization, not process cold boot. “History restored” is independent replay of recorded history, not a continuously executing closed loop. The **5 ms fraction counts valid complete planning queues**, not actual actuator publications.

Raw `J` has different meanings in the existing implementations: Full/PACES re-price their feasible rollout at the candidate-ranking price 1.0, while fixed SQP returns its nominal SQP score at physical price 0.05. The report preserves raw fields and does **not** interpret their direct difference as a same-scale quality gap. It additionally compares:

- `common_rollout_J`: complete nonlinear rollout cost at physical time price 0.05.
- `common_rollout_J + (1.0 - 0.05) * T`: consistently re-priced feasible score, calculated only after measurement.
- Full/PACES `solver_nominal_J` versus fixed raw `J`, where available.

All are predictions at each returned horizon, not measured closed-loop execution cost. Offline re-pricing does not modify the fixed solver or its measured workload.

The complete motor queues are retained with shapes and hashes. Equal-length outputs receive whole-array error/bitwise checks. Unequal horizons explicitly retain the unmatched suffixes and label overlapping-stage errors as **common-prefix diagnostics**; truncation never establishes full-queue equality.

## Reproduce and verify

The immutable numerical experiment is specified by [PROTOCOL.md](PROTOCOL.md), [replay.py](replay.py), [worker.py](worker.py) and [fixed_checks.py](fixed_checks.py). It inherits the already attested ARM runtime and all 721 original numerical files. Reporting is separate and does not alter the frozen source closure.

From the repository root, after raw results are available:

```bash
# Original numerical audit, using the registered numerical Python dependencies.
python -B -m experiments.onboard_three_arm.replay verify \
  --out experiments/onboard_three_arm/orangepi5max/results

# Independent statistics and full-array descriptive differences; no solver runs.
python -B -m experiments.onboard_three_arm.report
python -B -m experiments.onboard_three_arm.report --check

# AGX: the same protocol and reporting logic, with separate raw and output paths.
# Run these only after its measured artifacts have been retrieved and accepted.
python -B -m experiments.onboard_three_arm.replay verify \
  --out experiments/onboard_three_arm/agx_orin64gb/results
python -B -m experiments.onboard_three_arm.report --board agx_orin64gb
python -B -m experiments.onboard_three_arm.report --board agx_orin64gb --check
```

## Acquisition artifacts and provenance

| Acquisition | On-board run directory | Retrieved raw records | Hardware and deployment evidence |
| --- | --- | --- | --- |
| Orange Pi three-arm | `/home/orangepi/paces-onboard/20261122/three-arm-01` | `orangepi5max/results/` | `orangepi5max/metadata/` |
| AGX three-arm | `/home/zzxnb/paces-onboard/20261122/three-arm-01` | `agx_orin64gb/results/` | `agx_orin64gb/metadata/` |

The frozen input file has SHA256 `85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901`. Its 144 records, including every complete previous control queue, are inherited unchanged from the archived replay; 120 complete input hashes are unique. Each acquisition's `registration.json` binds those input bytes, numerical source closure, adapter, runtime libraries, thread configuration and six-pass schedule before collecting measurements. `completion.json` binds the accepted summary, and transfer checksums bind the retrieved raw files. A registered path or pre-run binding is not evidence that a run has completed; acceptance additionally requires the saved completion and numerical-verification records.

Raw input/registration/setup/close records, all six `pairs-*.jsonl.gz` shards, timing, numerical diagnostics and completion hashes belong in `orangepi5max/results/`. Hardware observations, logs and transfer checksums are retained in `orangepi5max/metadata/`. Generated reports are under `data/orangepi5max_20261122/`: `report.json`, six-row `metrics.csv` and `latency_table.tex`, `contrasts.csv`, `request_timings.csv`, and per-record `fixed_differences.json`. The latter binds every complete array and all available objective fields; the original numerical diagnostics also preserve aligned command differences and complete unmatched suffixes.

The AGX uses the corresponding `agx_orin64gb/results/`, `agx_orin64gb/metadata/` and `data/agx_orin64gb_20261122/` directories. `--board` selects the report label and default paths, and checks the board name against available before/after hardware observations. `--source` and `--out` can select another acquisition without altering its source-bound numerical protocol. The original no-argument reporting command remains the Orange Pi report.

A new measurement must use new result and generated-code directories. Do not overwrite the accepted two-arm acquisition or a failed attempt:

```bash
runtime_root=/home/orangepi/paces-onboard/20261122/runtime
run_root=/home/orangepi/paces-onboard/20261122/THREE_ARM_NEW_RUN
source "$runtime_root/activate.sh"
export PATH="$runtime_root/toolchain/cmake/data/bin:$PATH"
cd "$runtime_root/repo"
taskset -c 4 "$runtime_root/native-reference/env/bin/python" -B \
  -m experiments.onboard_three_arm.replay measure \
  --runtimes "$runtime_root/worker_runtimes.json" --hop "$runtime_root/hop" \
  --generated "$run_root/generated" --out "$run_root/results"
```

The board stays powered on. This offline compute benchmark does not advance a physical robot, drive motors or establish a flight/closed-loop safety guarantee.

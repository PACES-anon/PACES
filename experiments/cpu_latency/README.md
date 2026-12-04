# CPU variation and runtime-resource retest

The completed retest reaches **192/192 actual first-command installations at
5 ms** for PACES, prior PACES and fixed SQP; Full reaches 148/192. PACES measured
closed-loop P95 is **2.637–2.693 ms**. This campaign changes the resource profile,
not the algorithm: all 160 numerical sources frozen at `d53bee5`, constraints,
solver tolerances, iteration caps, initialization, original inputs, disturbances
and timers are unchanged. The wrapper calls the original shared-face pipeline.

[Formal metrics and hashes](data/publication_metrics.json) ·
[Closed-loop report](data/measured/report/all.json) ·
[Complete-input audit](data/same_input/summary.json) ·
[Confirmation](data/confirmation/confirmation.json) ·
[Registered protocol](protocol.md) ·
[Resource-profile completion](data_runtime_profile/completion.json) ·
[Numerical publication seal](data/validation/numerical_postlayout.json) ·
[Runtime/publication evidence](data/validation/cpu_runtime_postlayout_evidence.json)

## Formal results and remaining gaps

All four arms use the same attested AVX backend. Prior PACES is the frozen
dispatch controller; current PACES uses the already-established shared-face
certificate. The 1,216 episodes contain 256 confirmation, 192 immediate and
768 measured-delay episodes, totaling 24,320 requests. Measured cases reuse
24 previously observed starts under nominal/gust disturbances, two budgets
and both method orders. They are not new holdout tasks or hardware flights.

| Order / budget | Fixed SQP P95 (ms) | Prior PACES P95 (ms) | Full P95 (ms) | PACES P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Primary / 50 ms | 1.607 | 2.668 | 3.893 | 2.693 |
| Primary / 100 ms | 1.620 | 2.771 | 4.429 | 2.651 |
| Reverse / 50 ms | 1.628 | 2.670 | 4.051 | 2.637 |
| Reverse / 100 ms | 1.605 | 2.643 | 4.488 | 2.685 |

Every measured method/order/budget group has 48/48 strict successes and
960/960 effective on-time deliveries, with zero ground contacts, exits or
returned/applied motor violations. Full and both PACES arms achieve native
KKT tolerance on all 3,840 requests per arm; fixed SQP has 3,704 converged and
136 valid unconverged returns. Normal GC and all tail events are retained.

Within this run, PACES reduces Full's P95 by 30.82–40.18% and executed cost by
0.0566–0.1125%, with favorable start-cluster intervals in every group. Fixed
SQP is still 1.008–1.086 ms faster. PACES' cost is 0.0816% higher in each group;
one cost interval is above zero and three include zero. Current/prior PACES
have identical costs, installation schedules and complete state/motor histories
in all 192 measured pairs. The independent confirmation gate passes only 1/4
groups against prior PACES and 0/4 against fixed SQP; **both joint gates fail**.
No configuration is reselected after these results.

Independent reproduction passes all 1,216 physical replays, the three routes
of 864 complete comparisons, and byte-identical regeneration of 72 CSV/TeX
artifacts and publication metrics. All 23 numerical prepublication checks and
21 postlayout checks pass, as does the separate runtime-evidence seal. The
figures and final eight-page manuscript have been visually reviewed; the
[layout record](data/validation/layout.json) binds the reviewed PDF hash.

All six same-input P95 point estimates improve 1.45–2.64% versus prior PACES,
but only primary_2 has a favorable interval excluding zero. Full/PACES,
prior/current PACES and source replay are each **864/864 bitwise** in horizon,
objective and complete motor/state outputs; all 4,860 exclusion checks pass.
The 144 archived observations contain 96 distinct numerical inputs and 24 starts;
six repeats do not add independent inputs. Candidate QPs remain 1,008→198 and
refinement QPs remain 492 per pass. Neither resource placement nor this retest
introduces additional candidate/work savings. Offline first requests >5 ms
are 0/288 for both PACES arms, separately from actual closed-loop installation.

Closed-loop P95 still increases against prior PACES in **primary 50 ms
(+0.94%, interval [−0.000031, +0.062772] ms)** and **reverse 100 ms
(+1.57%, interval [+0.010257, +0.052974] ms)**. Each group has 960 requests and
48 first requests; for these groups P95 interpolates 95% of the largest warm
request and 5% of the smallest first request. The full-census
[quantile-support diagnosis](engineering/shared_face_redundancy/diagnosis.md)
verifies identical inputs/outputs for all 3,840 current/prior requests and
retains 0.15–0.17 ms CPU increases on the adverse warm support samples, despite
equal iterations, zero GC and zero context switches on those samples.
This is residual execution variability, not eliminated tail risk.

## Resource profile and separate PMU evidence

The scope is **user-affinity-reserved shared host**. Competing current-user
threads are placed outside CPU 23, its SMT sibling 47 and shared L3 group
18–23/42–47. Their masks only shrink to their original-mask intersection with
housekeeping CPUs 0–17/24–41. System tasks, other users, interrupts and kernel
work remain unconstrained. Neither an idle snapshot nor this intervention
establishes hard isolation or exclusive ownership.

The [journaled helper](reservation_readme.md) records and fsyncs each intended
change before applying it, verifies UID/start time/mask, and restores only
recorded original masks without overwriting later changes. The archived
[restoration summary](data/validation/restore_summary.json) has 1,918 journal
items: 1,907 restored,
ten gone and one not-applied change, with no unknown current threads. One new
inherited thread lacks an original mask and remains on housekeeping CPUs;
the subsequent read-only check still finds PID 680659/TID 893121. Its unknown
original mask is not automatically widened. All recorded
changes are resolved, not the entire future workload.

The separate [PMU before/after comparison](engineering/affinity_comparison/diagnosis.md)
retains 1,728 requests per profile, including plain and instrumented workers.
Native PACES CPU P95 falls 1.665→1.494 ms and its across-repeat P95 span falls
67.25→16.66%, while median span rises 11.24→12.39%. Generic cache-miss events
do not identify an L3 stall cause; CPU/CPI correlation is not independent causal
proof. Whole-pass neighbor activity falls, but residual paired CPU variation
remains. Plain engineering first-input replay has >5 ms counts 9/288→0/288;
instrumented timing is never substituted for deployment timing or corrected
by subtracting observer overhead. The original shared-host campaign remains
[archived separately](../shared_face/README.md); cross-run changes are not
presented as newly achieved algorithmic gains.

Two negative directions are retained: the strict
[owned-array construction](engineering/local_construction/README.md) is slower
in all six local microbenchmark passes and was excluded from formal execution.
A [full-census certificate review](engineering/shared_face_redundancy/diagnosis.md)
finds 176 shared-face calls, all on first requests, but 0/800 targets already
excluded by their free/box witnesses. A proposed extra complete-call shortcut
therefore has zero observed benefit and was not implemented.

## Reproduction

Use a supported Linux x86-64 AVX machine and the pinned dependencies from the
[shared-face setup](../shared_face/README.md). The registered topology is specific
to soar; a different host requires an explicitly recorded resource profile,
not silently relabeling CPU 23 as equivalent. Numerical replay and report checks
can be performed separately from the live resource intervention.

Read the exact plan without constructing a solver or measuring performance:

```sh
python -m experiments.cpu_latency.run plan --out build/cpu_latency_plan.json
```

A separate owner first applies the reversible reservation and guarantees
restoration with `finally` or a shell trap, including on failure. After activating
the same pinned AVX runtime as the prior study, invoke the wrapper on CPU 23.
Application, optional engineering profiling, formal measurement and restoration
must run beneath the **same outer process session**. A new SSH session is not
silently exempted from the reservation and must not be used to launch a later
step independently:

```sh
taskset -c 23 python -m experiments.cpu_latency.run measure \
  --hop /path/to/public_HOP_horizon_optimal_tutorial \
  --generated /fresh/generated/cpu_latency \
  --out /fresh/results/cpu_latency \
  --profile-out /fresh/results/cpu_latency_runtime_profile \
  --reservation-journal /path/to/completed_application.jsonl
```

All three output trees must be fresh and separate. The wrapper does not apply
or restore affinity. It verifies the completed journal and current task masks,
checks actual CPU and topology, seals preflight evidence, and only then invokes
the original four-arm pipeline. It records postflight verification and retains
all measurements on failure. Restore to a separate file; never mutate the sealed
application journal. See the helper's `--help` for apply/verify/restore commands.

The wrapper/source/profile addendum is separate from the unchanged numerical
registration. Check it after transferring results to a review machine:

```sh
python -m experiments.cpu_latency.run verify-profile \
  --profile-out /copied/results/cpu_latency_runtime_profile \
  --data /copied/results/cpu_latency
```

The profile check verifies provenance only. The original independent physical
replay, complete same-input audit and byte-identical report checks remain
required. Additive Make targets provide the same steps:

```sh
make cpu-latency-plan
make cpu-latency CPU_LATENCY_RESERVATION_JOURNAL=/path/to/completed_application.jsonl
make cpu-latency-check CPU_LATENCY_DATA=/copied/results/cpu_latency \
  CPU_LATENCY_PROFILE=/copied/results/cpu_latency_runtime_profile
```

`cpu-latency` assumes the external owner already applied the reservation and
will restore it. It must not be launched before that setup. Every repeated pass,
failed delivery, 5 ms miss and uncertainty interval remains visible. Any gain
from the runtime profile must be described as an environment effect; the original
algorithmic contrasts remain within the unchanged four-arm experiment.


Read-only formal diagnostics can be regenerated without solving new candidates:

```sh
python -m experiments.shared_face.engineering.formal_diagnose \
  --data experiments/cpu_latency/data --output build/cpu_latency_diagnosis
python -m experiments.cpu_latency.engineering.shared_face_redundancy \
  --data experiments/cpu_latency/data/measured --out build/cpu_latency_support
```

The PMU reproduction interface and its counter/observer limitations are in the
[engineering protocol](engineering/protocol.md) and the preregistered
[profile-comparison protocol](engineering/comparison_protocol.md). Formal
measurement loads no PMU wrapper and no rejected numerical candidate.

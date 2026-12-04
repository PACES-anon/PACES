# Scout Mini: shared execution-interface correction

Status: protocol to freeze with the executable implementation before the
retained-case campaign. The protocol itself supplies no performance result or
safety guarantee. Archive revisions and failed attempts separately.

## Question and fixed components

Does a common sampled execution interface reduce physical wheel-speed and
acceleration excursions while preserving docking performance and the benefit
of decision-preserving horizon screening? This study changes execution below
the planner, not the high-level optimization problem or its predictor.

Full, PACES and Fixed retain the original `scout_fixed_mpc` six-state wheel QP,
guidance, objective weights, time price, h=0.1 s, horizon domain N=3…60,
0.75 m/s predicted wheel/servo-target limits, 1 m/s² acceleration-variable
limits, Clarabel tolerances 1e-10, numerical recovery and validation. PACES
retains the original model-bound cuts and guard semantics. Fixed uses **N=12**,
selected on the preceding 24-start development study by success, settling,
cost and smaller N. It is not reselected here: this isolates execution changes,
and does not establish the best fixed horizon under the new interface.

The plant retains the original official-model conversion, meshes, inertia,
wheel radius, contact settings, velocity servos, torque bounds, 2 ms timestep
and integrator. No state projection, post hoc smoothing of measurements,
acceleration-threshold increase or solver-precision reduction is permitted.
The existing MuJoCo numerical settings remain fixed for shadow and real steps.

## Interfaces and reference reconstruction

Each high-level policy is crossed with two common execution interfaces:

* `step`: the original two-side piecewise-constant target queue, duplicated
  to front/rear servos, including the original zero target after exhaustion.
* `feedback`: a continuous reference reconstructed from the same complete
  high-level queue, followed by the common four-wheel sampled governor.

For each returned queue c and its original observed wheel speeds v0, use the
original stored coefficient `g = h/(1-exp(-h/0.1))` and exactly the registered
recurrence `a_k=(c_k-v_k)/g`, `v_(k+1)=v_k+h*a_k`. Within a slot, the reference
is the linear interpolation `v_ref(t)=v_k+(t-k*h)*a_k`. The reference has the
plan's observation-release clock, not a newly started clock at installation.
The feedback target is the reference at the **end of the current 2 ms physics
interval**. An arriving plan must not regain expired slots or restart its
trajectory. Archive the original queue, requested initial state and release
tick; reconstruct all reference states, accelerations and ages deterministically.

The governed interface uses the same initial 200 ms hold reference, but all
handover and exhausted-queue commands pass through the governor. Exhaustion
requests zero through the same rate-limited feedback rule rather than an
instantaneous zero servo target. It issues four commands in fixed order:
front-left, rear-left, front-right, rear-right. These commands can differ
within a side because contact loads differ; this is an explicit controller
interface change, not a change to the physical model.

At every controlled physics tick, copied MuJoCo data predict candidate
four-wheel targets. The live state is untouched until the chosen command is
applied. Numerical reserve, inverse residual tolerance, finite-difference
step, trust/line-search rule, iteration cap and failure fallback are frozen in
the source registry. The reference-speed reserve is 0.05 m/s and the
acceleration reserve is 0.005 m/s²: the common controller internally limits
requested reference speed to 0.70 m/s and desired per-tick wheel change to
0.995 m/s² times 2 ms. These are internal controller margins, not changes to
the QP boxes or the actual evaluation limits. The inverse residual tolerance
is 1e-7 m/s, finite-difference step 1e-4 m/s and iteration cap 12; the frozen
implementation retains its trust interval and line-search order. In particular,
physical evaluation limits remain exactly 0.75 m/s and 1 m/s². Internal
feasibility tolerances must not replace the raw physical excess measurements.
The finite-difference Jacobian is reused only across Newton iterations within
one `command` call and refreshed when residual contraction is insufficient;
no Jacobian cache crosses control ticks. Every trial candidate still receives
a complete copied-state shadow step at the unchanged residual tolerance.

Keep inverse convergence, predicted feasibility, actual physical feasibility
and computational deadline status separate. Any fallback must be deterministic,
common to all policies and recorded. It cannot make a failure count disappear.
This is a simulation-state feedback controller with numerical next-step
checks; it is not a modified QP predictor, a PACES exclusion certificate,
strict interval certification or a continuous-time/hardware safety proof.

## Retained population and execution order

Use the exact prior `scout_fixed_mpc/inputs.json` poses, initial body and
wheel velocities and split labels. The original 48 test starts are a repeated
validation cohort that has already been observed. They remain balanced over
12 distance/turn/initial-speed strata. The previous 24 development starts can
support engineering choices, but do not justify selecting on the 48 outcomes.
No new fixed-horizon grid selection is performed in this study.

Both interfaces reset to the same settled qpos and registered initial qvel,
ctrl and observation. No extra integration or warm-up is inserted after those
velocities are installed. Keep 8 s episodes, 40 high-level releases at 200 ms,
and 4,000 physics intervals. Capture thresholds remain position <=0.12 m,
absolute wrapped heading <=0.15 rad, body horizontal speed <=0.15 m/s and
absolute yaw rate <=0.15 rad/s, with complete physics and no planning error.

The development check contains 24 original development starts × fixed N=12 ×
2 interfaces: **48 episodes and 1,920 high-level releases**, with imposed zero
planning-delivery delay. It checks the chosen execution interface; it is not
a new fixed-horizon selection grid.

The measured comparison contains 48 starts × 3 planners × 2 interfaces ×
2 budgets (50/100 ms) × 2 execution orders: **1,152 episodes and 46,080
scheduled high-level releases**. Rotate the six planner/interface arms so
neither interface always runs first, alternate budget order, and make the
reverse campaign the exact reverse of the primary episode list. Freeze this
schedule before measurement. Reversed order adds no independent initial states.

The immediate-delivery diagnostic includes all 48 starts and all six arms:
**288 episodes and 11,520 releases**. Its `immediate` label means imposed
zero high-level delivery delay, not zero computation or successful real-time
scheduling. Report it separately; never mix its requests into measured P95.
Together the three phases contain 1,488 episodes and 59,520 scheduled
high-level releases. All measured request sequences are generated anew with
the coupled scheduler below; historical timings are not substituted.

## Resources and honest latency accounting

This proposed run uses operator-authorized **shared soar**, one selected CPU
(CPU 23 in the preceding study), and one numerical-library thread. Record
versions, native hashes, affinity and load. Competing external jobs may remain;
there is no exclusive-host claim. Run our measurement phases serially, without
overlapping audit, transfer, rendering or other numerical jobs from this study.

Record three distinct quantities; never relabel one as another:

1. **High-level measured service:** the original request wall and process-CPU
   cover guidance/state construction, horizon search, recovery and complete
   queue validation. The outer wall timer additionally covers reference
   reconstruction and wrapper work. `service_wall_ns` is the complete outer
   wall time used by the scheduler; `reference_wall_ns` is its difference from
   the original request timer and includes wrapper/return-conversion work,
   not solely interpolation arithmetic. Preserve both original planner P95
   and complete service P95, including errors. `service_cpu_ns` is the outer
   process-CPU measurement including reference construction and wrapper work;
   combine it with measured control-call CPU to report controller CPU cost.
   Do not substitute the narrower original request CPU for this service total.
2. **Low-level measured service:** wall and process-CPU on every 2 ms invocation,
   including state copies, all shadow steps, numerical inversion, line search,
   validation and fallback. Report P50/P95/max, invocation/miss/skip counts,
   archived shadow-step counts and episode totals. The legacy dispatcher is
   measured under the same boundary. A 0.4 ms engineering estimate is roughly
   20% of one core at 500 Hz; it is not a formal latency result.
3. **Delivery and controller workload:** report installed high-level plans per
   all 40 scheduled releases, actual low-level commands and held-command ticks,
   and measured controller CPU components per episode. Physics integration, rendering and
   archive serialization are separate simulation overhead; the governor's
   shadow simulation is controller work and cannot be excluded as physics.

The **formal measured phase uses the virtual single-core scheduler** implemented
by `service_slot`, coupled to the physical trajectory. It is not merely a
post hoc sensitivity or a relabelled historical service-delay experiment.
At each 2 ms interval, a newly evaluated control call has priority. Its measured
wall duration consumes that interval's processor budget; the pending planner
receives only `max(0, 2 ms - occupied)` service. A newly released plan starts
with `service_wall_ns` remaining. If a planning job is still pending at the next
200 ms release, that release is marked busy instead of starting another job.

If a control call exceeds 2 ms, discard that call's newly computed command and
hold the previous physical command. Its unserved duration becomes control
debt. Subsequent control releases are skipped while debt is positive, their
commands remain held, and the debt consumes the corresponding interval budget.
In a final partially occupied debt interval, the planner can use the residual
capacity, but the control release remains skipped. Log overruns, skips and
their zero-new-work entries separately; do not include skipped zeros as if they
were completed control calls when computing service quantiles.

When remaining planner work fits in the residual slot, its modeled completion
is `tick_start + min(occupied, 2 ms) + remaining`. The difference from its
release is `modeled_duration_ns`; **this duration** determines the 50/100 ms
on-time/late classification. Valid on-time plans install at the first 2 ms
boundary at or after completion, and never before the next tick because the
current tick's control has already been evaluated. Reference age remains tied
to the original release. A planning job unfinished at the 8 s endpoint is
recorded as unfinished, not delivered or silently omitted.

The sampled-control convention assumes that a low-level computation completed
within 2 ms can command that same sampled integration interval. It does not
model motion during sub-tick sensing/computation/actuation, establish a zero
continuous-time latency, or provide an intersample constraint guarantee.
Development and immediate phases impose zero high-level delivery delay and do
not charge control overruns into this virtual scheduler; retain their actual
service times and report potential >2 ms calls separately from measured-phase
held-command overrun events.

Publish measured planner/service P95 and **modeled delivery P95** under different
names. The scheduler consumes measured wall durations, so external scheduling
stalls can be counted as occupied service and conservatively counted again
across separately measured jobs. It does not reproduce the actual concurrent
OS schedule; its resource/deadline results are sampled scheduling simulations,
not hardware end-to-end measurements or hard-real-time bounds. Keep process-CPU
measurements alongside wall values. Do not subtract governor time from planner
wall or replace the per-tick accounting with a constant 20% multiplier.

## Physical and task metrics

Keep primary physical speed and acceleration metrics on the original left/right
side averages, evaluated at every 2 ms interval with unchanged thresholds.
Additionally record all four individual wheel speeds, finite-difference
accelerations and four servo targets. Report raw excess maxima, offending
tick counts, durations and episode counts separately for side averages and
individual wheels. Do not describe side-average results as per-wheel bounds.
Retain all numerical residuals and any small positive excess instead of
rounding it to zero; a separately disclosed numerical-tolerance diagnostic may
be supplementary. Record servo torque saturation and reference/prediction
errors for diagnosis.

Docking success, endpoint errors and finite-window settling retain the original
definitions. Failures receive 8 s restricted settling. Report a separate
all-physical-bounds-satisfied rate rather than modifying the old success test
after observing results. Incomplete episodes remain in every denominator;
their truncated costs cannot be treated as complete execution costs.

The common physical cost retains the original state weights and integrates
all 8 s at 2 ms left endpoints. With four independent commands, its input term
is `0.035*0.5*sum_i(c_i²)` inside the original outer factor 0.5. This equals
`0.035*(cL²+cR²)` for the legacy duplicated commands and penalizes front/rear
correction without cancellation. It is a weighted task score, not energy.
Also retain original side-average-command cost as a labelled diagnostic if
needed; do not substitute that lower diagnostic for the primary four-command
score on the governed interface.

Compare each planner's interfaces on paired case IDs, then compare planners
within each interface. Keep budget/order groups separate. The independent
sample is the physical start; bootstrap within the 12 strata if intervals are
used, retaining all paired arms. Describe any intervals as post-hoc unless
their full analysis is frozen before this campaign. Closed-loop P95 compares
delivery-dependent inputs, not paired identical-QP timing.

## Identity audits and independent replay

For every recorded high-level requested_x0 from every arm, outside timing:

* Call the unchanged Full/PACES backend and compare horizon, objective and
  complete original two-side target queue exactly; retain the full candidate
  and numerical bound/exclusion checks. Fixed must equal the canonical N=12
  candidate, not the variable-horizon winner.
* Reconstruct accelerations, endpoints and release-indexed continuous reference
  by the frozen recurrence; compare all values and age rules. Matching unresolved
  exceptions remain a separate status and imply no feasible queue equality.

The execution-layer identity check is separate. Clone the **same complete**
MuJoCo state, model, time, controls, external forces and solver warm starts,
and the same reference/queue age/governor state. Independent governor instances
must return identical four targets, predicted speeds, statuses and work counts;
wall/CPU timings are not equality fields. Apply those targets to another
untouched copy and compare the actual next state with the shadow prediction.
Do not compare filters from different physical trajectories as if their inputs
were identical. Archive a deterministic coverage schedule for this audit,
including initialization, installation, slot/expiration boundaries, inverse
failures, 2 ms misses and every detected physical violation; report its exact
census without claiming coverage of unrecorded states.

Independent physical replay reconstructs all high-level releases, deliveries,
reference phases, four-wheel commands and held-command intervals from logs.
It must reproduce initial state, observations, task metrics, complete physical
and command trace hashes, and actual violation counts. Check that all shadow
calls leave the live data unchanged. Raw high/low-level failures and partial
episodes are retained even when an admission check fails.

Register all old imported source/model/cut dependencies plus the new execution
code, parameters, schedule and this protocol. Retain original-study hashes and
the original N=12 selection evidence. New outputs use fresh directories;
never overwrite the earlier shared-host evidence or present engineering
probes as completed formal validation.

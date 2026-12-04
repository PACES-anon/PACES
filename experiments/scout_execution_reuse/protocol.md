# Scout Mini execution with reused local derivatives

This is a new, separately registered experiment. Preserve the complete
`scout_actuation` campaign, including its control overruns and physical
violations. Never replace its sources, raw results or failure counts.

## Fixed scientific comparison

Full, PACES and Fixed use the unchanged original six-state Scout QP, guidance,
objective, numerical recovery, candidate horizons 3 through 60, constraints
and Clarabel tolerances. Fixed retains N=12 from the original development
selection. No new fixed-horizon grid is selected. This isolates execution
engineering; it does not identify the best fixed horizon for this interface.

All three policies share the same new four-wheel governor. The physical
model, contacts, actuator gains, torque limits, 2 ms integration timestep,
0.75 m/s physical wheel/command limits and 1 m/s² sampled acceleration limits
are unchanged. The inherited internal reference margins remain 0.05 m/s and
0.005 m/s², the inverse residual tolerance remains 1e-7 m/s, the finite
difference remains 1e-4 m/s, and the maximum Newton iteration count remains 12.
No actual state is clipped, projected or overwritten by the governor.

The only executed interface is the original `feedback` convention: recover
the continuous wheel reference from the complete original high-level queue
and its release-aged knots. Reuse the registered `scout_actuation.run.episode`
and its reference, delivery, hold/debt, task-cost and success definitions.
The new Probe changes only the shared numerical inverse implementation.

## Validated derivative reuse and explicit termination

The approximate 4-by-4 command-to-next-wheel-speed Jacobian and previous
observed four-wheel speed vector are controller state. At the next invocation,
transport the initial command using the **currently applied** actuator command
and measured wheel-speed increment. A previously computed but discarded
command must not be substituted for the actual applied command.

Every prediction, including all line-search trials, copies the complete current
MuJoCo state into independent data and performs one ordinary physics step.
No cached next-state prediction can admit a command. A cached Jacobian proposes
only a Newton direction. An accepted step with squared-residual contraction
at most 0.25 updates the Jacobian by a rank-one secant correction when the
command displacement squared exceeds 1e-20. A weaker contraction discards the
Jacobian, and the next Newton iteration rebuilds all four columns from the
current physical state. The inherited trust interval and five line-search
scales remain unchanged.

If a line search using a reused derivative finds no residual decrease, discard
the derivative and retry with a freshly evaluated Jacobian. If a line search
using that freshly evaluated Jacobian also finds no decrease, stop explicitly
with `stop_reason=stagnation`. Do not repeatedly rebuild and retry the identical
deterministic local search. This is **not residual convergence** and does not
relax the 1e-7 test. Keep `converged`, predicted `feasible`, physical sampled
feasibility and deadline status separate. On a nonconverged or predicted
infeasible return, discard the derivative cache. Preserve the last validated
candidate and the original feasibility calculation; report all failures.

`reset` clears both cache components at every episode. `cache_state`,
`restore_cache_state` and `clone_for` make the extra controller state explicit
and copy arrays without aliasing. A skipped control call does not update the
cache. An invoked overrun updates its numerical cache even though its new
physical command is discarded; replay must reproduce that call/skip history.

For each invocation, at most 12 Newton iterations each evaluate four Jacobian
columns and five line-search candidates, in addition to the initial prediction:
the structural bound remains 109 shadow steps. Reuse improves observed work,
not this general worst-case bound. Report mean, median, P95 and maximum actual
shadow steps, iteration counts and fresh-Jacobian rebuilds, alongside CPU and
wall service time. This finite-work bound is not a hard real-time guarantee.

## Development evidence and population

The module was chosen using the six pre-existing selected-headroom inputs
from the earlier 18-row margin census: initial speeds 0, 0.2 and 0.4 m/s,
left/right differential turns, initial hold, reversal and zero-reference stop.
Each input has 2,500 physics ticks. Margin selection is not repeated; only
the already chosen 0.05 m/s reserve is used. No retained test trajectory is
used for this numerical-engineering selection.

The archived initial comparison interleaves implementations at identical
physical inputs and compares their independent closed-loop replays with
reversed order. The retained evidence includes every tested warm-start
variant, unsuccessful inverse calls, work counts and timing. The chosen
secant implementation reduces median shadow steps from 8 to 4, not to 3.
Its occasional saturating inverse can remain unconverged even when its
command satisfies the physical sampled boxes.

The stagnation admission then compares the new module with the preserved
secant prototype over all six inputs twice in opposite method order. Require
zero actual physical excess and exact four-command/wheel-speed trace hashes,
with identical final qpos and qvel. At the retained initial-speed-0.2 right-turn
input, tick 1,039, the nonconverged saturating command is retained exactly,
while shadow evaluations fall from 77 to 23. Preserve this nonconvergence;
do not remove it from a denominator or relabel it solved.

The next task study uses the unchanged original 24 development starts with
Fixed N=12 for admission (24 episodes), then all original 48 retained starts
with three planners for immediate-delivery diagnostics (144 episodes), then
48 starts × three planners × 50/100 ms budgets × two orders (576 episodes).
These are repeatedly observed validation starts, not a new holdout. Each
episode remains 8 s, 40 high-level releases and 4,000 physical ticks; preserve
the original position, heading, body-speed and yaw-rate success thresholds.
Failure, unfinished and busy cases remain in their original denominators.
The reverse order is the exact reverse of the primary frozen schedule.

## Timing, physical execution and identity scope

Use the same explicitly shared-host resource condition and sampled single-core
scheduler as the preceding experiment. Measure complete planner/reference
service and low-level service separately; include copies, all shadow calls,
secant updates, refreshes and inverse validation in low-level CPU/wall time.
The sampled scheduler charges measured wall durations, discards >2 ms new
control results and holds the previous four commands while control debt is
positive. Measured planner/service latency and modeled delivery latency must
retain different names. Timing under the shared OS and the convention that
an in-budget control call acts during the same sampled interval do not prove
concurrent hardware deadline performance or continuous-time safety.

The original exhaustive same-input numerical audit must check high-level
horizon, objective and the complete two-side queue for every attempted frozen
QP input. This uses the unchanged historical Scout numerical guards; it is
not a new strict interval certificate. Fixed is checked against the canonical
N=12 candidate, not the variable-horizon winner.

For the four-motor execution audit, the complete physical state and the full
**pre-call governor cache** must both match. The independent instance receives
copies of both cache arrays before every non-skipped feedback call; compare
input copies and post-call caches exactly. Independently compare all four
commands, desired/predicted speeds, work counts and status flags, excluding
wall/CPU timers. The inherited full-state mutation and independent next-step
checks remain in force. The frozen physical replay must retain identical
initial states, actual/held-command hashes, physical traces, task metrics and
violation counts. Report audited/eligible/skipped-call census explicitly.

This study evaluates a common simulation-state feedback implementation.
Any physical-constraint benefit belongs to the common execution layer;
PACES' separate contribution is preserving the selected numerical plan while
avoiding candidate solves. Comparisons with the preceding campaign should
retain their distinct run conditions and must not be presented as paired
identical-input latency measurements.

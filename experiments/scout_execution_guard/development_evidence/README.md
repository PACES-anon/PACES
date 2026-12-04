# Guard development evidence

The selected shared execution layer uses one-step strict admission, at most six
restoration iterations, and the actuator-derived reference reserve. Selection
uses only the original 24 development starts and six pre-existing step/turn/stop
inputs. The retained 48 test starts are repeated validation, not new held-out
evidence. No controller changes are attributed to PACES horizon screening.

## Selection and unchanged quantities

The physical sampled limits remain 0.75 m/s and 1 m/s² for each of four wheel
rim speeds, with a 2 ms physical step. QP constraints, QP accuracy, inverse
residual tolerance (1e-7), the 0.005 m/s² desired-acceleration reserve, success
thresholds and the existing scheduler are unchanged. Fixed MPC retains N=12;
this is not a new fixed-horizon tuning campaign.

The converted model has direct joint velocity actuators with unit gear, gain
20, affine velocity bias -20 and force limits ±20 Nm. For wheel rim speed v and
command c, torque is clip(20(c-v)/r, -20, 20). At v=0.70 m/s and c=0.75 m/s only
12.3464 Nm is available. The selected reference reserve is r Fmax / gain =
0.08099529002966979 m/s, giving a reference cap of 0.6690047099703302 m/s.
At a wheel state within that interval the command box can request both full
force directions. This conditional actuator-authority statement is not a
reachable-set, tracking, invariance or sampled-safety theorem. The reference
cap is common to all planners and its execution cost is reported.

A normal returned proposal is accepted only if its fresh prediction from the
unchanged complete current MuJoCo state passes the physical evaluator's raw
arithmetic, including four-wheel and side-average speed and acceleration.
There is no floating-point feasibility allowance. An exact command already
predicted during the same invocation reuses that prediction. Cross-tick
Jacobian reuse never reuses a cross-tick physical prediction. A physically
feasible proposal can remain numerically unconverged to the original desired
next wheel speed; these statuses are deliberately separate.

An invalid nominal proposal triggers a bounded candidate/seed/restoration
search. Exhaustion preserves the actual old command, marks it unaccepted and
reports its predicted feasibility; it does not claim the hold is safe.
Restoration and all validation work are included in service timing. Fallback
clears the Jacobian to avoid carrying a nominal inverse cache through a
modified applied command.

## Completed comparisons and negative evidence

`analytic_24_development_census.json` contains all 96 engineering task rows:
24 starts × two reserve policies × two service profiles. The high-level plan
arrives immediately in this engineering comparison. All computed low-level
results also arrive immediately except the deliberately imposed miss pattern.
The physical rollout and success evaluator are inherited unchanged.

| Profile / reserve | Success | Motor acceleration violating ticks | Mean settle (s) | Mean execution cost | Mean episode CPU P95 (ms) | Mean shadow steps | Maximum shadow steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Immediate / 0.05 | 24/24 | 0 | 4.18225 | 2.59130 | 0.333975 | 3.51652 | 54 |
| Immediate / analytic | 24/24 | 0 | 4.39833 | 2.62721 | 0.328017 | 3.51110 | 58 |
| Imposed miss / 0.05 | 24/24 | 431 | 4.14767 | 2.59482 | 0.373527 | 3.57739 | 65 |
| Imposed miss / analytic | 24/24 | 439 | 4.38400 | 2.63204 | 0.382563 | 3.57599 | 65 |

All four groups have zero wheel/side speed violations and zero guard rejection
or exhaustion. Immediate groups have zero side acceleration violations; imposed
miss groups have 284 and 283, respectively. Both immediate policies have four
safe but unconverged calls; the imposed-miss policies have seven and six.
The analytic reserve increases average immediate settle time by 0.21608 s and
execution cost by 1.39%. Its selection is motivated by conditional full torque
authority, not a measured closed-loop cost improvement. Recorded CPU numbers
are local engineering observations; the column averages per-episode P95 values,
not raw-call CPU means or a pooled P95. Those historic rows do not retain raw
CPU samples or means. The reproduction entry point now also records means.

The imposed 2.1 ms profile discards the result at ticks 49 mod 100 and skips
the next tick, matching the current scheduler's command-hold pattern. The
previous command can therefore persist for three intervals including its
original use. In `analytic_six_step_census.json`, both one-step policies have
zero violations with immediate delivery. With imposed misses the original
reserve has 122 violating ticks and the analytic reserve 126, all on held
commands. Thus neither one-step admission nor analytic headroom solves
arbitrary command-hold safety. In task rows, all applied updated results are
feasible while the imposed-miss physical violations remain. These artificial
misses are mechanism tests, not actual deadline-performance measurements.

The rejected three-step lookahead is retained in `six_step_census.json`.
With the original 0.05 reference reserve it yields 2,681 violating ticks even
under immediate delivery and 4,882 exhausted calls, with an average 46.35
shadow steps per call. Under imposed misses it yields 3,246 violating ticks
and 5,913 exhausted calls, averaging 51.80 shadow steps. A stricter finite
hold constraint without recursive feasibility and a feasible recovery policy
can force unsafe exhausted holds and greatly increase work. These failures
are retained rather than tuning the lookahead on the test starts. Its
`updated_violation_ticks` counter includes an on-time returned *unaccepted
old-command hold*; it does not imply admission of an invalid new command.

The selected L1 has a structural bound of 166 shadow steps per invocation,
including the nominal inverse and bounded restoration. This finite work bound
is not a 2 ms worst-case execution-time guarantee.

## Branch tests and audit scope

The ordinary development rollouts do not trigger restoration. The eight tests
in `tests/test_scout_execution_guard.py` therefore include explicitly labelled
failure injections on an ordinary reset state: a bad inverse proposal, a safe
candidate-pool recovery, a 5 Nm external wheel load to exercise Newton
restoration, and an unavailable admission predicate to exercise exhaustion.
The injections are test fixtures, not changes to the measured plant. Tests
also check positive-roundoff rejection, full state/cache cloning, reset,
three-step forecast consistency and the analytic actuator-force calculation.

`previous_failure_diagnosis.json` replays the preceding *frozen controller*
on retained failure records solely to identify the known-invalid dispatch
mechanism. No new guard parameters were chosen from new-controller results on
those test starts. Cross-host floating differences mean these local diagnosis
traces are not the formal same-platform bitwise replay proof.

The formal runner separately verifies unchanged high-level horizon, objective
and complete two-dimensional queue under Full/PACES same-input comparison.
Four-dimensional feedback command equality additionally requires identical
complete physics and controller-cache history. `AuditedGuardProbe` checks both
before and after every non-skipped control call; formal replay retains all
applied-command hashes, including missed-deadline holds. Closed-loop methods
with different planning delivery times need not share physical histories.

## Reproduction and provenance

From the repository root, run:

```sh
python -m experiments.scout_execution_guard.development steps --candidates hold --model /path/to/plant --out /tmp/scout-hold.json
python -m experiments.scout_execution_guard.development steps --candidates headroom --model /path/to/plant --out /tmp/scout-headroom.json
python -m experiments.scout_execution_guard.development tasks --model /path/to/plant --out /tmp/scout-tasks.json
python -m unittest tests.test_scout_execution_guard -v
```

Use the pinned model/dependencies from the normal simulation preparation.
These runs reproduce the engineering design, not an invariant wall-time value.
`selection.json` binds the chosen defaults and evidence hashes. The
`headroom_*_source.py` files preserve the exact original measurement scripts;
`headroom_actuator_source.py` preserves their exact actuator source, before the
sole default-argument change selecting the analytic policy. They are provenance
snapshots; the supported portable entry point is `development.py`.
The earlier hold-census source hash predates the analytic constructor policy;
its failed data and driver remain preserved. The current reproduction entry
point explicitly selects the original 0.05 reserve for that comparison.

The initial headroom-step JSON inherited an incorrect common `reference=.05`
caption. Its metadata correction records the original file hash and unchanged
numerical-row hash, and distinguishes both arms. No numerical observation was
edited. `selection.json` binds the corrected metadata and original executed
source. The original miscaptioned artifact remains in the local build folder;
it is not admitted as the selected evidence.

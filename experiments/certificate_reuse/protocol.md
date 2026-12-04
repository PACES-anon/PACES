# Strict-certificate reuse: frozen-input idle-host retest

Status: prepared for a future idle-soar run. No complete-request timing from
the reuse implementation has been collected under this protocol yet. Synthetic
unit-test fixtures are temporary and are never reported as measured evidence.

## Frozen question and population

Test whether reusing immutable model views and pointers, and removing repeated
point-product evaluation, reduces strict-certification latency while preserving
the complete numerical decision.
Use all 144 observations, in their exact archived order and with every state,
previous control and elapsed-stage value from
`experiments/numerical_certification/data/inputs.json`. The input file SHA-256
is `f775df37b9b9fe834358eacca2aeac77c242a951ebe3a460a38fe57a9d223fc4`.
These retained observations are not fresh holdouts.

The baseline registry is pinned by SHA-256
`7d7ce3c1591ad1034893bfe2791a2c6112e0fbf7813a204388dc9cba7fa8f34b`.
All 191 registered numerical files and the selected controller configuration
must remain unchanged. Register those sources together with the six explicit
reuse source/protocol files before starting workers. Post-hoc analysis and
reports are separate from this numerical source set.

Freeze `candidate_manifest.json` after implementation checks, before any native
measurement. Its schema is 1 and it records the exact combined `sources` map,
`inputs_sha256` and `baseline_registration_sha256`. The runner requires this
manifest to match current source bytes and the original inputs before starting
workers, copies it into the fresh result archive, and registers its hash. A
later code change requires an explicitly new manifest before a new campaign;
an old manifest must never silently authorize different numerical code.

## Four arms and preserved numerical contract

1. `baseline_full`: the frozen strict-interval Full implementation.
2. `baseline_paces`: the frozen strict-interval PACES implementation.
3. `full`: the reuse interval implementation with full enumeration.
4. `paces`: the reuse interval implementation with certified exclusions.

All four use the same attested AVX acados/HPIPM runtime, mathematical model,
physical motor constraints, candidate grid, cost weights, QP initialization,
solver tolerances, iteration caps and nonlinear refinement rules. All rank
verified feasible-cost upper endpoints with the same earliest-horizon rule.
The new implementation binds C-order model arrays, pointers and their strong
owners once per immutable model and removes redundant products when one or both
interval operands are points. It does not cache numerical bounds, dual values
or rollouts, and does not reuse the upper evaluator's native workspace. Every
state-dependent binding and invalidation is timed.
There is no relaxed arithmetic, tolerance change, input clipping inside the
verifier, state-dependent work moved offline, or trust in historical empirical
lower-bound guards. Bound failures retain candidates; upper-validation or
canonical-solve failures remain unresolved. Original exclusion/check budgets
and fallback rules remain in force.

## Resource gate and timing

Do not start this experiment until the operator confirms soar is completely
idle and reserved for this run. The `measure` command requires the explicit
`--idle-confirmed` flag and a single-CPU process affinity. Use the same CPU 23
as the preceding run. Record the operator declaration, optional reservation
note, affinity, host load before and after, native runtime identity, GC state
and thresholds. The flag is an operator declaration, **not verified OS-level
isolation**. Retain that distinction even when host load is low. The scheduled
reminder does not authorize automatic execution.

Create four persistent isolated workers, then execute requests serially.
Run six passes over all 144 observations. Alternate forward and reverse input
orders; rotate the four arm positions by fixture and pass, then reverse their
order on odd passes, as in the frozen experiment. Normal GC stays enabled;
retain all tails, failures and collection times. Code generation and
dimension-only setup occur offline. The common `first_tick.timed_request`
includes model construction, cache preparation, certification, candidate
solves, refinement and complete nonlinear queue validation. Record complete
wall/CPU request time and certificate time; RPC and serialization are outside
that timer and reported separately. Independent nonlinear replay is outside
timing and is a mandatory correctness check.

## Predeclared checks and reporting

For every identical input, compare new Full versus new PACES, baseline Full
versus new Full, baseline PACES versus new PACES, and baseline Full versus
baseline PACES. Require bitwise equality of horizons, original objectives,
complete motor queues, controls, states, residuals and refinement seeds.
Additionally compare each exhaustive candidate's verified cost interval
endpoints, and require the selected verified upper score to match. Verify each
new exclusion against the exhaustive verified candidate score. Compare baseline
and reuse PACES certificate evaluations, candidate order, exclusion decisions
and work counters exactly, omitting timers from this identity check.

Preserve all raw requests. Report each pass's median, P95 and maximum wall/CPU
latency, certificate costs, candidate solves and interval checks. Report
50/100-ms valid offline completion counts using converged, independently
replayed returns. These counts are not new closed-loop success rates or
5-ms first-command installation results. Treat any smoke run (`--limit` or
fewer passes) as protocol-incomplete; do not pool smoke times with the formal
six-pass run. Compare to both strict baselines in the same idle run; the prior
shared-host archive remains a separately labelled resource condition.

Rebuild reports from the raw archive without running a solver. Preserve all
failed identity, runtime, input, resource-declaration or source checks; a
performance result is usable only with every correctness gate passing.

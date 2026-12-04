# Budgeted strict certification and native witness reuse

This extension changes which optional certificates are computed and how their
arbitrary finite multipliers are obtained. It leaves the immutable affine
problem, physical motor bounds, candidate grid, solver tolerances, nonlinear
refinement and complete-command recovery unchanged. Its equivalence target is
the canonical verified-upper reference, not identical pruning traces or
identical interval endpoints for different witnesses.

## Numerical reference and assumptions

For a frozen input `z` and finite horizon set `H`, let the canonical candidate
solver return `u_N = S_N(z)`. Its independently verified cost enclosure is
`[l_N, U_N]`. Full enumeration chooses the lexicographic minimum `(U_N, N)`.
The following conditions are required:

1. The original affine dynamics, positive quadratic weights, nonnegative time
   price and physical input box are the same for every candidate. Data remain
   immutable throughout this request. The prepared interval engine reports a
   usable finite enclosure only when its arithmetic assumptions are satisfied.
2. Each canonical candidate is feasible after the shared, unchanged recovery
   rule, and the mandatory upper check verifies that feasibility. Neither an
   unresolved solve nor a failed upper check is silently accepted.
3. `S_N(z)` and its verified score do not depend on other horizons' calls. The
   implementation retains the per-horizon pinned HPIPM solver with
   `warm_start=0` and unchanged initialization. This is an explicit interface
   requirement; an order-dependent backend requires canonical reset or replay.
   Same-input full-sequence checks audit this condition empirically as well.
4. The selected candidate seeds the identical nonlinear refinement, with the
   same reset, tolerances, iteration budget, fallback and recovery. Returned
   arrays are owned independently of reused witness scratch.

For any finite dynamics multiplier `y`, the verified dual routine encloses the
Lagrangian infimum over the **original** affine model and motor box. Its lower
endpoint `L_N(y)` satisfies `L_N(y) <= J_N^*`. Multipliers need not be optimal,
and a guessed active face need not be correct. A native routine's approximate
objective or status alone is not a certificate.

## Decision preservation under arbitrary work admission

**Proposition.** Under the assumptions above, any scheduler that only removes
an unresolved horizon when a usable strict lower bound satisfies
`L_N > U_inc`, and otherwise eventually calls its canonical solver, returns
the same selected horizon, diagnostic objective and complete refined control
sequence as full enumeration. The scheduler may depend on approximate values,
past timing, available compute budget or arbitrary predictions.

**Proof.** For a removed horizon, weak duality and the feasible canonical return
give `L_N <= J_N^* <= J_N(u_N) <= U_N`. Therefore
`U_N >= L_N > U_inc`, so this horizon cannot improve the incumbent's canonical
ranking. Future incumbent scores only decrease, hence removal remains valid.
All unresolved candidates are eventually solved. Ties are never removed by
the strict test; lexicographic ranking retains the earliest horizon. Thus the
winning canonical candidate and its arrays are identical. The deterministic
shared refinement and recovery applied to that candidate are consequently
identical. No statement of nonlinear global optimality is needed. QED.

The scheduler's floating dual proxy is used in two ways: to order unsolved
horizons and to decline strict verification when the proposed dual is not above
the incumbent. An arbitrarily inaccurate proxy can waste or forgo computation,
but cannot remove a horizon. NaN, missing cache entries and unusable interval
checks are unknown evidence and retain enumeration. A failed mandatory upper
evaluation is an unresolved request, not a successful fallback.

## Implemented budget and measured accounting

The initial verification credit is
`V0 = floor(max(c0, rho * c0 * (|H|-1)))`, with `rho=0.10` (an explicitly zero
fraction disables this initial credit). Here `c0` is the first canonical
candidate's measured inclusive solve and mandatory-upper cost. When needed,
one free-proposal batch is admitted as an explicit exploration action and its
actual measured cost `C_free` is charged separately: `B0 = V0 + C_free`.
Preparation therefore cannot consume the first verification's entire credit.
The free batch is never presented as free computation: it remains in both
certification and complete-request latency, and in the additional-work term
below. Every strictly certified exclusion earns another `c0` allowance. This
estimate is used only for work admission; it is not an assertion that every
skipped candidate would cost exactly `c0`.

An atomic optional action is one free-proposal batch, one complete certificate
(multiplier construction followed by strict lower evaluation), or one
face-proposal batch. The complete certificate is not interrupted between
construction and validation. Optional work is admitted only when the already
spent amount is below the current allowance; the face batch additionally
requires an estimated cost to fit. Component timings remain separated for
profiling, but construction plus strict validation count as one atomic cost
for the checkpoint bound.
The face estimate is `ceil(C_free * remaining_face_targets /
initial_free_targets)`. It uses only the measured first proposal batch and
its original target count; later multiplier construction and strict validation
are not added to this forecast. This work-ratio estimate is an admission
heuristic, not a bound on the cost of the native face kernel. The raw trace
retains every estimate, its target list, remaining allowance and admission
decision; actual costs still determine the budget ledger.
Face work is deferred until at least two canonical candidates have been
solved. At most one free and one face batch are constructed; the existing
`2|H|+1` lower-call limit, including the initial floor, is retained. Low-value
proposals stay unresolved and are solved normally. A budget stop is sticky
within the request and never restarts or discards completed candidate solves.

Let `C_opt` be the sum of measured atomic optional costs, `E` the number of
strict exclusions, and `a_max` the largest admitted atomic cost. Checkpoint
admission gives the retrospective accounting bound

`C_opt <= B0 + E*c0 + a_max`.

To see this, the last admitted action starts with prior spending below the
then-current allowance and costs no more than `a_max`. Earned allowance is
nondecreasing. No optional action starts after an observed exhaustion. If an
action overruns the allowance, the overshoot is thus at most one atomic action.
This is an accounting property of nonpreemptive checkpoints. Without a bound
on an atomic kernel, it is not a hard real-time execution bound, and it is
never a theorem about an operating system's P95 wall latency.

The raw trace records `bootstrap_ns`, `validation_credit_ns`,
`initial_free_targets`, `face_estimates`, `initial_budget_ns`,
`earned_budget_ns`, `budget_ns`,
`optional_spent_ns`, `max_atomic_optional_ns`, and
`budget_check_overshoot_ns`. The auditor can verify the identity of the three
optional component sums and the accounting inequality above. The initial
floor, mandatory upper checks, scheduling, screening and trace construction
are additionally counted in `certificate_ns`. Request timers include all of
them, alongside linearization, candidate solves, SQP refinement and recovery.
No certification work is moved into an untimed preparation stage.

For order-independent additive candidate costs `c_N`, the work comparison is

`W_budget - W_full = C_extra - sum_{N removed} c_N`.

`C_extra` includes optional certification and additional scheduling, including
the initial floor if absent in Full; `c_N` includes the skipped solve and its
mandatory upper evaluation. This equation explains the benefit criterion.
The measured `c0` is only an estimate of those costs. Hardware interference,
cache state and nonadditive timing prevent replacing this equation with a
claim of guaranteed wall-clock speedup. Poor profitability leads to ordinary
enumeration with bounded-count optional work, not weakened constraints or a
lower-precision solver.

## Native multiplier ownership and validation

The native forward solve already computes dynamics multipliers. The adapter
copies valid multipliers immediately after that same call, before scratch can
be overwritten. It associates the owned, read-only copy with the exact
immutable model object and horizon. Cache absence or invalid data falls back
to the original rollout/adjoint proposal. No additional optimization is used
to populate this cache, and no certified numerical lower bound is reused
across requests.

Because any finite multiplier is admissible to the original-box dual, the
native multiplier need not match the old Python adjoint bitwise. The unchanged
strict verifier determines whether it proves separation. Therefore the
decision-preservation proposition applies even if interval endpoints,
candidate order or the set of certified exclusions change.

## Experimental separation

The two changes are isolated by five arms: cached Full, cached PACES, native
multiplier reuse alone, budget scheduling alone, and their combination. The
retained 144 inputs are development/regression data. Newly generated difficult
inputs are held out from selection. Both cohorts retain every return and every
pass, verify selected horizon, original objective and full motor sequence, and
report cold/continuous-replanning strata separately. Scheduling parameters
must be frozen before held-out measurement. Budget estimates may adapt online
within a request; no held-out outcome may change the algorithm afterward.

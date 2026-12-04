# Costate mechanism diagnosis after the rejected first grid

This is a separately registered development diagnosis, not a formal candidate
selection or a revision of the first grid's failed admission. Its seven arms are:
actual historical shared-face PACES; the original first-grid always-QP-costate
controller with its original public `set_flat` path; prepared always-QP costates;
prepared QP costates except a cold request selecting the grid minimum; prepared
QP costates only above the grid minimum; nonlinear seed-trajectory adjoints with
zero nominal continuation; and the same nonlinear adjoints with causal feedback
nominal continuation. All schedules are (3,3). Models, constraints, objectives,
SQP/GN tolerances/caps, cold-QP settings and complete motor validation are fixed.

Use all 96 labeled development inputs in the source-aligned first probe's
fixtures archive: the original eight starts, nominal/gust, cycles 0,1,2,7,8,19.
The complete state, previous control sequence and elapsed shift are restored.
Retained starts, neighboring cycles and substituted histories are forbidden.
Duplicate complete inputs remain labeled and repeated, not independent samples.

Two performance passes use forward then reverse fixture order. Within fixture i,
rotate the seven declared arms by i modulo 7; reverse this exact order in the
second pass. Archive all 1,344 requests, their complete outputs, CPU/wall clocks,
GC, context switches, certificate work and failed refinement attempts. Native
HPIPM/SQP statistics are read after each request and retain unknown/reset-failed
work explicitly. Do not subtract getter or RPC overhead to claim deployment
latency. Report each pass and cold/warm population separately. Neither pass can
select a configuration.

Every arm also receives an independent Full worker and all 96 inputs (672 Full
requests). Compare every full horizon, objective, raw/repaired control sequence,
state sequence, residual and supplied initial costate. Audit every certificate
exclusion against the exhaustive candidate. The prepared-always-QP arm must
match the legacy-always-QP arm bitwise on all complete numerical comparisons;
other old/new differences remain outcomes. Baseline source replay and per-arm
cross-pass identity remain separate checks. Failed plans retain all available
arrays and work; they are not turned into successful identity matches.

Two additional Full preflight workers run all 96 inputs with each nonlinear
initializer (192 requests). Only those workers wrap kernel.evaluate and copy the
actual initial nonlinear X/U/pi. After the request, compute complete A matrices
with the original native.linearize and independently check terminal and interior
state-stationarity residuals against the original 1e-6 tolerance. Compare the
actual recorded initialization pi bitwise to the observed output. This checks
state stationarity, not input stationarity, convergence, optimality or a PACES
certificate. Preflight observer timing is never a performance observation.
No observer is installed in timed or independent Full comparison workers.

Preflight convergence, mathematical failures, MINSTEP, GN fallback and all other
solver failures remain separate diagnostics. They do not delete the nonlinear
arms or prevent measurement of the prepared/gated arms. A completed diagnostic
run may exit zero with negative quality/identity/preflight checks; `selection`
and `admission` are always false. Infrastructure failures retain partial raw,
registration, metadata, worker shutdowns, completion and summary; source/runtime
integrity failures return nonzero. There is no performance admission gate here.

All workers have separate processes, solver instances and generated-code trees.
Construct all performance workers before timing begins. AVX dependency hashes,
actual native options, thread limits, normal GC/thresholds and the same single-CPU
affinity are checked at startup/shutdown. Registration binds the old 160-source
freeze, imported engineering sources, this runner/protocol, source fixture seals,
raw fixture bytes and the three runtime manifests. Archive every returned
observation immediately outside its request timer. No forced GC, discarded
warm-up, asynchronous computation or post-hoc sample selection is introduced.

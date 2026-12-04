# Explicit candidate closed-loop development

This is a new development campaign. All previously measured controllers,
mechanism files, first-grid development files, raw outcomes and failed gates
remain frozen. No candidate or winner is inferred by default. Before running,
provide a named registry with schema 1, role `development_candidates`, and a
nonempty `candidates` mapping. Each entry has exactly a complete `config` and a
whitelisted `factory`: `costate_variants:make_controller` or
`causal_controller:make_controller` under this engineering package. Configuration
validation retains the existing model, constraints, tolerance, caps and grid.
The source map explicitly includes each selected factory, the causal scheduling
module when used, prepared setter, original numerical dependencies, and this
runner/protocol. No evolving directory is globbed as numerical source.

Bind the complete seven-arm mechanism campaign and copy its full evidence into
the new bundle. It is development evidence, not an automatic selection. Negative
nonlinear results remain archived. The registry is fixed before any new input
audit or physical episode. All candidates share the identical AVX runtime and
one recorded CPU under the existing external user-affinity reservation; the
runner neither changes masks nor claims whole-host exclusivity.

First run each declared candidate's independent Full and PACES workers on all
96 original complete development inputs. Restore exactly state, full previous
control queue and elapsed shift; the causal pilot adds no historical state.
Before execution and again during summary reconstruction, verify all eight
original start IDs, both conditions, all six registered cycles, development-only
cohort, unique census, complete fixture bytes and restored-input hashes against
the bound mechanism registration. Preserve the source convergence diagnostics;
neither Full nor PACES may lose native 1e-6 KKT convergence on an input that
originally converged, even if its status-2 return remains usable.
Only these input-audit workers wrap the QP pool to archive the selected QP
multipliers. Those audit clocks do not enter physical performance statistics.
For every request, determine the declared costate trigger using the actual
selected horizon and whether the restored previous queue is None. A seeded
QP request must contain a finite complete owned pi equal byte for byte to the
captured selected-QP pi; a skipped request must contain neither pi nor a seed
policy and must follow the raw delegate. A nonlinear request has its distinct
seed policy. Full and PACES must choose the same trigger and return complete
bitwise-identical outputs, residuals and initializations; verify every exclusion
and replay every delivered nonlinear queue. No global `pi=True` requirement is
applied to intentionally skipped requests.

Then run every declared candidate plus actual historical shared-face PACES and
the unchanged fixed N=30 SQP anchor on the original eight starts and both
conditions. Each arm receives all 16 cases at immediate primary delivery and
at 50/100 ms in primary/reverse orders: 80 episodes and 1,600 scheduled requests
per arm. Five declared candidates therefore produce 560 episodes across seven
arms. The original frozen balanced schedule is reused. Construct all physical
workers before episodes; each full four-second simulation executes inside its
worker with no request-to-installation IPC. No physical worker has an observer.
Timers retain all preparation, certificate, initialization, failed SQP/GN,
validation and repair work. Normal GC, affinity, runtime and actual native
options are recorded before/after each worker.
Every actual SQP/GN option at each horizon must also equal the archived actual
historical shared-face option at that horizon across all candidate Full/PACES,
historical and fixed workers. Comparing each worker only with itself is
insufficient; the fixed worker is compared at N=30.

Independent replay recomputes all observation states, complete motor/state
traces, actual install events, delivery outcomes, violations, capture/success
and full-duration executed cost. The fixed anchor uses the existing separate
fixed-horizon/objective branch; it is never required to carry PACES's planning
arrival price. All original tolerances remain unchanged.

For each candidate retain exactly the preceding development gates. Every group
must contain all 16 episodes/320 requests with full-duration costs, valid timing,
original acceptance contracts, zero exits/invalid returns/raw/applied violations,
and no loss in success, effective delivery or native KKT convergence versus
same-run historical PACES. Every one of the four measured groups must have P95
no greater than historical PACES, install all first commands at actual tick 1,
and have total executed cost no greater than historical PACES, allowing only
1e-10 relative floating-point equality. Immediate results are fully reported;
they cannot replace a failed measured group. Per-request declared seed policy is
also checked throughout the physical archive.

Archive all candidate outcomes even if input checks or performance gates fail.
Worker/setup/execution/replay failures preserve partial archives, logs, completion
and a rejecting summary. Missing timing/work stays unknown. The summary reports
`development_passed` IDs without ranking them; `selected_candidate_id` is always
null and `selection_performed` and `formal_admission_performed` are false. Passing
this development report alone does not authorize a formal winner. If none pass,
report the negative result without relaxing any gate or touching retained starts.

Example registry shape (the candidates mapping is intentionally empty):

```json
{"schema":1,"role":"development_candidates","candidates":{}}
```

After explicitly preparing a concrete registry and preserving the same external
reservation/session, activate the pinned SDK and run on the recorded single CPU:

```sh
python -m experiments.algorithm_latency.engineering.costate_development \
  --candidates CANDIDATES.json --mechanism COMPLETE_MECHANISM_DIRECTORY \
  --runtimes RUNTIME/worker_runtimes.json --hop HOP_CHECKOUT \
  --out FRESH_DEVELOPMENT_OUTPUT --generated FRESH_GENERATED_TREE
```

Use `--summarize OUTPUT` for pure archival reconstruction, with no solver or live
CPU inquiry. The archived mechanism tree and sources must remain available and
unchanged. The default registry cannot silently activate a candidate.

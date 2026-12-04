# Retained same-input confirmation audit

This audit confirms the already sealed candidate. It cannot select, retune, or replace it. Its source closure adds only `audit.py` and this protocol to the formal campaign closure. No archived numerical source, precision, constraint, native option, initialization policy, or physical success threshold changes.

## Registered population and order

The input source is the newly measured `immediate/` cohort, with all 192 episodes and its complete independent physical replay. The frozen sampler takes the 48 retained PACES cases at cycles 0, 4, and 10: 144 observation slots. Each request restores the exact archived state, full previous control sequence, and actual elapsed stages. Missing slots due to physical exits remain missing, retain their original index, and prevent complete confirmation; nearby states never replace them.

**Protocol erratum.** The already frozen parent formal protocol mistakenly names cycles 0/7/19. Its requirement to reuse the existing retained audit sampler is implemented by the unchanged `experiments.execution_tail.audit.CYCLES = (0, 4, 10)`, which this audit imports directly. The parent 188-source closure and its original text remain archived unchanged. This correction identifies the existing executable schedule before running the new retained audit; it does not choose cycles from the current results.

The original balanced six-pass schedule is reused unchanged: primary_1, reverse_1, primary_2, reverse_2, primary_3, reverse_3. Forward and reverse input order alternate. The arm permutation is `(case_index + cycle_slot + pass_index) mod 6`, with eight occurrences of each permutation per cycle per pass, and every observation sees all six permutations. Routes are current Full, current PACES, and the actual historical shared-face PACES factory, all on the identical attested AVX runtime and native options. All 864 rows / 2,592 timed requests, including failures, remain in the archive and denominator.

## Timed and validation scopes

All three timed workers have the selected-QP observer disabled. The existing `timed_request` clock includes the original complete request work: model, search and certificate, proposal QPs, SQP initialization/refinement, recovery and queue validation. Episode reset, restoration of the known source fixture, process IPC, serialization and dimension-only setup remain outside that clock exactly as before. RPC wall time is saved separately, never substituted for the request clock. Thread CPU, context switches, GC and phase components are retained. Normal GC is required; no off-clock forced collection occurs. One pinned CPU, runtime/library/dependency hashes, complete actual SQP/GN options and worker setup/close states are checked before reporting.

After every timed worker closes, two new unmeasured workers replay the same 144 slots once as Full and once as PACES. These workers copy actual selected QP costates from the existing solve return. This captures the complete `(N,12)` costate even for intentionally unseeded minimum-horizon cold requests. Every seeded request must use that owned costate unchanged; skipped requests must contain neither a seed array nor a seed-policy marker. These 288 calls and their observer overhead never enter timing statistics.

## Numerical evidence and failures

Current Full/PACES and source/current replay require identical selected horizon, objectives, entire repaired and raw motor/control sequences, nonlinear and nominal states, iteration/branch outcomes, residuals, complete initial controls, and the declared optional initial SQP costates. Every current return must meet the original acceptance contract and original native KKT tolerance. Complete non-timing output hashes must repeat across all six passes. Each unmeasured validation output must match all six corresponding timed hashes. Actual selected QP costates must be finite, complete and bitwise equal between Full and PACES.

The original exhaustive comparison checks every screened horizon against the same-outer Full feasible objective and requires the original strict exclusion inequality. The saved guard must equal `1e-7 * max(1, abs(upper))` exactly. All certificate/evaluation traces are preserved and source replay must match the whole non-timing trace. This is an empirical feasible-cost audit of every exclusion, not a directed-rounding proof or a claim to capture unexposed native C internal witnesses.

Historical/current horizon, objectives, complete vectors, initialization, iterations and convergence may differ because this candidate changes candidate ordering and declared SQP initialization. Their original raw mismatch records and numerical differences are retained. They are never relabelled as Full/PACES matches. Native convergence losses remain visible; all current KKT convergence is independently required.

Registration binds source cohort archives, physical replay, selection seal, complete fixture registry, exact schedule, numerical/report source hashes, runtime and affinity. Completion binds every streamed raw file, worker logs, metadata and all failures. An exception retains partial raw archives and a rejecting summary whenever those archives remain structurally readable; malformed or modified evidence fails verification explicitly. There is no retry, filtering, warmup removal or result-based configuration change.

## Reporting and reproduction

Each of the six passes is reported separately with the frozen start-cluster bootstrap (1,000 draws), original quantiles, first-request `>5 ms` counts, wall/CPU/GC/components, actual old/current errors, all exclusions and complete correctness counts. Performance regression is a confirmation outcome and cannot invalidate the record or trigger reselection. Physical installation statistics remain separate from offline request timing.

```sh
python -m experiments.algorithm_confirmation.audit audit \
  --selection PATH/selection.json --data PATH/formal/immediate \
  --out PATH/fresh_same_input --generated PATH/fresh_generated \
  --runtimes PATH/worker_runtimes.json --hop PATH/hop
python -m experiments.algorithm_confirmation.audit verify \
  --selection PATH/selection.json --data PATH/formal/immediate \
  --out PATH/same_input_copy
```

`verify(data, out, selection_path)` uses archived data only and invokes no solver or new measurement. It reconstructs `summary.json` and validation diagnostics in `out`; publication checks therefore use a scratch copy and compare canonical JSON / archive hashes to the original evidence.

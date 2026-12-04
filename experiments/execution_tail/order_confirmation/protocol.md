# Independent cycle-balanced order confirmation

This supplementary audit is registered after the frozen main experiment started and before inspection of its paired timing outcomes. A static review identified that its original four-pass arm order balances all 144 observations but does not balance the cycle-0 subset within each pass. The original protocol, 117 numerical sources, configuration selection, physical campaigns, four-pass raw audit and primary results remain unchanged. This confirmation is additional evidence and cannot replace a regressed primary pass, change the selected implementation or choose settings for another run. No main same-input timing file is read by this program.

## Fixed inputs and ordering

Read only the existing independently replay-verified immediate-delivery campaign. Take exactly the same primary retained PACES observations at cycles 0, 4 and 10 from the 24 starts and two conditions: 144 archived observations. The frozen source collector verifies input/source/dependency provenance and raw archive hashes. Preserve the complete state, previous control sequence and elapsed-stage shift. Cases are sorted by `(case_id, cycle)`. Missing physical-exit slots remain in the complete 144-slot registry and are reported unresolved; remaining slots are never renumbered or replaced.

Six passes alternate ascending and descending observation order: `primary_1, reverse_1, primary_2, reverse_2, primary_3, reverse_3`. Let `i` be the complete fixture index 0..143 and `p` the pass index 0..5. The arm order is Python's lexicographic enumeration `itertools.permutations(("full", "paces", "previous_paces"))` at index `(i//3 + i%3 + p) % 6`. Reverse passes reverse only the sample sequence; they do not reverse this arm permutation again.

Every pass and every cycle contains each of six arm permutations eight times. Every archived observation traverses every permutation once across six passes. When multiple observations have the same complete-input hash, each permutation appears the same number of times for that hash; repeated observations and timing passes are not additional independent inputs. Schedule verification reports both observation-level and complete-input-hash balance.

The six passes yield 864 Full/PACES pairs and 864 preceding/new PACES pairs, or 2,592 timed requests when all registered cycles exist. No closed-loop budget is newly simulated here; 50/100 ms are diagnostic request thresholds, and cycle-0 >5 ms relates to the first physical installation tick. The original physical campaigns remain the evidence for budgeted execution performance.

## Numerical and timing invariants

Use the already selected configuration directly from the immediate campaign. The Full, new PACES and frozen preceding PACES factory, independent solver objects, dimension-only setup, reset and complete previous-control restoration are unchanged. Constraints, precision, candidate horizons, objectives, refiner and command validation remain frozen. Every request uses the unchanged `execution_tail.run.timed_request`; observation copying, warm shifting, model/bound construction, candidate solving, refinement, recovery and common validation remain timed. Only dimension-only setup, fixture restoration and archival serialization stay outside the request timer. Normal GC is observed without disabling or forcing collection.

Run sequentially on the same allocated physical core after the main campaign has finished. Record host, CPU affinity, dependency manifest hash, controller metadata and before/after timing probes. Source registration contains the unchanged 117 main-study files plus this protocol and `order_confirmation/run.py`. Before the first timed request, write `registration.json` containing these hashes, the inherited selected configuration, complete fixture registry and exact scheduled-order hash. Reject source or dependency changes during the audit.

## Complete evidence and interpretation

Stream every full three-arm return to gzip. Retain failures, tails, CPU/context-switch/GC diagnostics and full input/control arrays. Reuse the frozen exact comparison and compact-summary helpers. Require bitwise matching horizons, objectives, complete raw/delivered controls, states, statuses and refinement branches for every Full/new, old/new and source-replay comparison. Record every empirical exclusion check and failure, without imposing a predetermined number of exclusions. Compare within-arm numerical output hashes across all six passes.

Publish every pass separately: all-request P50/P95/P99/maximum, strict >50/>100 ms counts, first-cycle P50/P95/P99/maximum and >5 ms counts, GC/CPU/component coverage, correctness and ordering balance. The frozen timing/repeat helpers receive an explicit read-only single-pass view named `primary_1`; returned phase labels are restored to the six registered names. This is a data mapping only: no frozen module globals, solver code or source files are monkeypatched. Its deterministic 1,000 start-cluster draws therefore use identical resampling indices across the six passes. Intervals describe input heterogeneity, not workstation scheduling uncertainty.

Verification reads the original fixture and supplementary raw archive, reconstructs every scheduled pass/order, regenerates every complete numerical comparison and recomputes the whole summary. It invokes no solver. An edited order, input/history, comparison, summary, source, dependency registration or raw archive is rejected. All six results are reported even if an improvement does not repeat; no outcome can trigger configuration reselection.

## Reproduction

Use the main study's pinned environment and unchanged `FIXED_NMPC_DEPENDENCIES` manifest. `<immediate>` is the original immediate campaign; `<output>` must not already exist. `<generated>` is dimension-only code generation under the same dependencies. The parent study is not rerun or overwritten.

```sh
python -m experiments.execution_tail.order_confirmation.run audit --data <immediate> --out <output> --generated <generated>
python -m experiments.execution_tail.order_confirmation.run verify --data <immediate> --out <output>
python -m unittest tests.test_execution_order_confirmation
```

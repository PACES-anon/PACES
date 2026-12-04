# Adviser follow-up: score oracles, arithmetic boundaries and work

This analysis directory adds evidence from archived records and one explicitly synthetic scalar arithmetic diagnostic. Its scripts run no new robot simulation, closed loop, timing campaign or onboard experiment. The production solver, tolerance, constraints and certificate contract are unchanged.

| Analysis | Entry point | Outputs and boundary |
| --- | --- | --- |
| Canonical-score oracles | `oracle.py` | 144 hover records plus 22,892 Scout requests, 596 source hashes. Per-request and hindsight single-horizon comparators are distinct; overlapping planning-score sums are not closed-loop cost. [Protocol](oracle_README.md). |
| Full / PACES / fixed metrics | `comparison.py` | 36 hover rows and 12 Scout rows; complete-request latency, actual first-tick installation, deadline deliveries, success and full-duration executed cost. [JSON and source hashes](data/comparison.json). |
| Lag and auxiliary work | `lag_work.py` | 864 positive-price pointwise inequalities, 204 tight cases; witness, lower and upper counts; separate 55-candidate rotor cohort. [Protocol](lag_work_README.md). |
| Guard versus verified arithmetic | `rounding_case.py` | 1,152 archived guarded/native comparisons plus all 63 predeclared synthetic cancellation cases. An analytic candidate adapter exercises the production searches and interval kernel; it is not an acados or physical-robot trial. [Protocol](rounding_README.md). |

## Reproduce

From the repository root, with the archived data present:

```sh
make followup-evidence PYTHON=/path/to/python FOLLOWUP_ROUNDING_PYTHON=/path/to/python-with-scipy-clarabel
make followup-check PYTHON=/path/to/python FOLLOWUP_ROUNDING_PYTHON=/path/to/python-with-scipy-clarabel
make paper supplement
```

The oracle and comparison scripts use Python's standard library. The lag/work plot also needs NumPy and Matplotlib. The arithmetic diagnostic imports NumPy, SciPy and Clarabel and compiles a local C interval kernel; Clarabel is an import dependency, not a solver run in this diagnostic. The documented local diagnostic environment is `build/multistep/venv/bin/python`. Native kernel build/provenance checks remain enabled. Source hashes, not elapsed analysis time, bind the exports; `--check` recomputes and compares them.

`make paper supplement` builds `build/manuscript/main.pdf` and `build/supplement/revision_supplement.pdf`. Visually verify both before copying them to the reader-facing `docs/` files. No benchmark runs or remote jobs are part of these targets.

## Reading the comparison tables

- Hover pooled P50/P95/P99 are publication-bound archived point estimates. The prior revision separately reports first/later uncertainty on the two Xeons. The AMD pooled P99 was already archived; no missing raw distribution or new stratified interval is inferred from it.
- The first 5-ms hit counts **actual queue installation**, not merely worker service time below 5 ms. All hover rows have 48 flights and 960/960 on-time requests under their 50/100-ms planning deadline.
- Candidate QPs, SQP QPs and logged lower-bound evaluations are different operations. Fixed SQP has zero outer candidate-QP calls. Logged lower counts exclude upper-cost validation and unsuccessful checks; they cannot stand in for total certification work. Full timing includes all work inside the registered service clock.
- Scout service time already includes planning and reference construction. Modeled installation delay additionally accounts for preemptive wheel-controller scheduling and tick delivery. P95 covers actually started requests; busy releases remain in the delivery denominator of 1,920 per condition. The JSON records attempts, late and busy counts.
- Scout failure is capped at eight seconds for settling, while executed cost covers all eight seconds. Failed episodes remain in both measures. The archive lacks Scout P50/P99 and an actual 5-ms first-queue metric; no values are filled in for those fields.
- Hover cost intervals and PACES-versus-fixed Scout settling/cost intervals are preserved in `comparison.json`. Intervals conditional on retained starts do not quantify independent campaign-to-campaign scheduling variation.

## Separately acquired board evidence

Status updated on 2026-11-22: Orange Pi 5 Max and Jetson AGX Orin 64 GB have completed the [original six-pass Full/PACES/fixed-SQP replay](../onboard_three_arm/README.md); only Jetson Orin NX remains pending. Each measured board supplies 864 three-method groups with complete Full/PACES identity, first/restored-history latency and 5 ms complete-return counts. These are offline compute measurements, not actuator delivery or continuously evolved closed-loop trials. The old [blank CSV](../paper_revision_20261122/data/onboard_pending.csv) remains a historical preregistration artifact.

The [latest AGX lower-kernel ablation](../agx_restore_p95_20261122/README.md) adds a distinct eight-pass, four-method acquisition: 1,152 groups and 4,608 complete returns, with 384 first and 768 restored requests per method. It compares new PACES against the concurrently measured accepted ARM PACES, Full and fixed SQP. Its new-PACES P95 is 15.702602/6.474866 ms, and all 1,152 Full/accepted/new complete decisions match bitwise. The supplement keeps this optimization table separate from the original six-pass board results; the reused records are not new generalization evidence and the acquisitions are not pooled. The 5 ms completion counts remain 0/384 and 384/768, so this is not a fixed-SQP latency win or a hardware control success claim.

The accompanying document cleanup updates Fig. 1(g) to the author's Go2 hardware configuration portrait and distinguishes that image from motion experiments, while tightening the main-text scope, lag cross-reference and conclusion. These presentation changes create no additional robot measurements.

## Remaining evidence

A new held-out fixed-horizon transfer test and an all-horizon closed-loop task-cost oracle require new independently evolved trajectories under a predeclared protocol. Reordering archived episodes does not create that evidence. The synthetic counterexample establishes that a fixed guard is not universal, not that a registered robot case failed. NX measurements and missing source-level timing evidence remain outstanding: the local AMD archive cannot supply new stratified intervals, and the Scout summaries cannot supply P50/P99. These gaps are separate from the completed Orange Pi and AGX measurements. See [the adviser checklist](../../docs/adviser_followup_20261122.md).

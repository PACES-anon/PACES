# Worker reference-lifetime confirmation

The completed native study preserves PACES decisions and fixes retention of
previous-reply objects in the Python worker. P95 request latency improves in three of four measured groups, regresses by
1.26% in the fourth, and a 37 ms request tail remains. Both PACES arms still
miss every first-command installation deadline of 5 ms.

The [protocol](protocol.md), [engineering admission](eligibility.json),
[registered raw campaign](rental/data/registration.json),
[verified report](rental/report/publication.json), and
[report data](rental/report/plot_data.json) retain separate source and evidence
bindings. Publication readiness here records the completed integrity checks.

## Change and engineering admission

After writing the original complete reply, the repaired worker explicitly clears
`result`, `record`, `reply`, and `message`. The PACES comparator keeps the original
`locals()` guards and deletions. Both PACES arms instantiate the same frozen
strict_runtime controller. Full and Fixed SQP receive the same worker cleanup as
the candidate. The 721-source registration includes the unchanged 704-source
numerical baseline. All eleven physical and identity worker instances pass the
actual initialization-time implementation attestation.

The [native CPython 3.12.12 weak-reference proof](development/weakref-proof.json)
demonstrates retention across a worker loop iteration under the original cleanup
and immediate release under explicit clearing. Objects also release when the
original worker returns. Normal GC remains enabled with thresholds `[700, 10, 10]`.

Two reversed engineering passes contained 74 episodes per arm per pass,
296 episodes total and 2,960 requests per arm. All 144 restored-input comparisons
passed. The table gives the predeclared pooled admission measures.

| Engineering measure | Original | Explicit cleanup |
| --- | ---: | ---: |
| On-clock generation-2 time (one event per arm) | 34.861 ms | 32.461 ms |
| Maximum complete request latency | 40.789 ms | 38.986 ms |
| P95 complete request latency | 6.404 ms | 6.382 ms |

The generation-2 and maximum reductions were 6.88% and 4.42%. These pooled
engineering results admitted the independent confirmation. One engineering
pass already had a maximum regression.

## Formal results

The campaign retained 192 immediate-delivery episodes and all 768 measured
episodes across 24 starts under nominal and gust conditions, four methods, 50/100 ms
budgets, and primary/reverse measurement orders. Each method has 48 episodes and
960 scheduled requests per order/budget group. Runs used a rented Linux
container pinned to CPU 23, single-threaded BLAS, normal GC, and a 5 ms motor
clock. Physical host exclusivity was unverified. The simulated evaluation
starts had been observed previously.

The following P95 values include all attempted requests.

| Order / budget | Full | PACES | PACES + cleanup | Fixed SQP | Cleanup change vs PACES |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary / 50 ms | 20.444 ms | 6.478 ms | 6.113 ms | 3.533 ms | −5.63% |
| Primary / 100 ms | 20.605 ms | 6.410 ms | 6.395 ms | 3.498 ms | −0.24% |
| Reverse / 50 ms | 20.237 ms | 6.555 ms | 6.451 ms | 3.515 ms | −1.58% |
| Reverse / 100 ms | 20.830 ms | 6.366 ms | 6.446 ms | 3.489 ms | +1.26% |

PACES, PACES + cleanup, and Fixed SQP each succeeded in 192/192 measured
episodes; Full succeeded in 168/192. Every arm completed all episodes and
delivered 100% of scheduled requests within its 50/100 ms planning budget,
with zero ground contacts, exits, and applied-input violations. Actual first
queue installation by 5 ms was **0/192 for Full and both PACES arms, versus 192/192 for Fixed SQP**.
Both the archived legacy physical replay and the predeclared supplemental
whole-queue/trajectory verification passed.

Full-duration paired execution cost changes relative to Fixed SQP are below.
Each entry uses all 48 paired episodes, with zero completion exclusions.
Brackets give the report's 95% start-cluster bootstrap interval.

| Order / budget | PACES | PACES + cleanup |
| --- | ---: | ---: |
| Primary / 50 ms | +0.732% [0.578, 0.900] | +0.731% [0.579, 0.902] |
| Primary / 100 ms | +0.732% [0.590, 0.895] | +0.729% [0.569, 0.895] |
| Reverse / 50 ms | +0.738% [0.579, 0.907] | +0.758% [0.586, 0.930] |
| Reverse / 100 ms | +0.730% [0.578, 0.891] | +0.794% [0.602, 1.017] |

Full's paired cost increase was 24.59–33.09%. Timing-dependent delayed trajectories can
differ even when restored-input numerical outputs are identical.

The [same-input audit](rental/audit/summary.json) restored 144 inputs for six
balanced passes, producing **864 exact comparison groups** and 2,592 returns.
Both PACES arms matched Full and source replay in selected horizon, objective,
complete raw/recovered controls, nominal states, residuals, statuses, and seeds.
Every check passed. Candidate solves were **6,048 / 876 / 876** for
Full / PACES / PACES + cleanup. Both PACES arms retain the 85.5% reduction.
Same-input all-request P95 was
11.095 / 6.956 / 6.968 ms. Cold PACES P95 changed 7.501→7.545 ms and warm P95
3.331→3.301 ms.

GC tails remain. Cleanup's maximum request was 37.006 ms in primary/100,
including 33.021 ms of generation-2 collection. Reverse/50 also contained a
36.935 ms request with 32.916 ms of generation-2 collection. Across the formal
measured cohort, cleanup had two generation-2 events totaling 65.937 ms,
versus one totaling 35.624 ms for PACES. The
[tail diagnostic](../../presentation/supplementary/gc_lifetime_tails/tail_statistics.csv)
preserves these observations. The study uses ordinary GC with the original
thresholds and complete-request timer.

The separate unsuccessful direct-face cold-start ablation remains archived in
[cold_face_confirmation](../cold_face_confirmation/README.md) with its own
[report](../cold_face_confirmation/rental/report/publication.json).

## Reproduction

Use Linux x86-64 with the [pinned HOP checkout and native solver bootstrap](../certificate_reuse/rental_retest/README.md).
The complete engineering evidence and original frozen inputs are archived in
`development/`. Absolute paths in raw records are provenance fields. Preserve
the archived logs and `development/startup/__pycache__/sitecustomize.cpython-312.pyc`.
The admission binds their exact evidence-file census and hashes. Rebuild the
admission into a fresh location and compare it with the registered record.

```sh
py="$RENTAL_ROOT/native-reference/env/bin/python"
check_dir="$(mktemp -d)"
"$py" -B -m experiments.gc_lifetime_confirmation.gate \
  --data experiments/gc_lifetime_confirmation/development \
  --out "$check_dir/eligibility.json"
cmp "$check_dir/eligibility.json" experiments/gc_lifetime_confirmation/eligibility.json
"$py" -B -m unittest discover -s tests -p 'test_gc_lifetime_confirmation.py'
```

For a fresh campaign, run serially with other timing jobs stopped. The campaign
includes physical replay and all six same-input passes. Use a new campaign name
and fresh output directories to preserve the bound archive.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" -B -m experiments.gc_lifetime_confirmation.campaign \
  --root "$RENTAL_ROOT" --name gc-lifetime-reproduction --cpu 23
out="$RENTAL_ROOT/campaigns/gc-lifetime-reproduction"
"$py" -B -m experiments.gc_lifetime_confirmation.report \
  --data "$out/data" --identity-audit "$out/audit" \
  --supplemental-validation "$out/supplemental" --hop "$RENTAL_ROOT/hop" \
  --out "$out/report"
"$py" -B -m experiments.gc_lifetime_confirmation.figure \
  --report "$out/report" --out "$out/figures"
```

To rebuild the archived report without new timing runs, use
`out=experiments/gc_lifetime_confirmation/rental` for the three evidence inputs
above and write the report to `"$check_dir/report"`, then generate figures from
that fresh report. The report independently reconstructs engineering admission,
source/runtime bindings, complete input/output identity, and physical checks.
An optional campaign `--smoke` retains its smoke label and reduced populations
and cannot supply the formal report.

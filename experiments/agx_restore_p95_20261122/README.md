# AGX PACES lower-certificate SIMD follow-up

This experiment replaces only the accepted PACES lower-certificate evaluator
with an exact two-lane ARM binary64 implementation. Full and fixed `N=30`
SQP keep their original configuration. The concurrent accepted ARM PACES arm
retains the earlier proposal and upper-certificate adapters; it is the control
for this incremental optimization. No numerical kernel, solver tolerance,
constraint, candidate horizon or timing boundary changes in either baseline.

The eight-pass AGX Orin 64 GB replay completed and passed both board-side and
independent Mac verification. The new PACES reduces first-request P95 by
0.1951 ms and history-restored P95 by 0.0829 ms relative to accepted ARM PACES.
The latter remains 3.1080 ms above fixed SQP. The 5 ms completion counts do not
improve. This is a small certified-kernel improvement, not a fixed-SQP latency
win or an actuator deadline result.

| Cohort | Method | P50 (ms) | P95 (ms) | Valid complete return ≤5 ms |
|---|---|---:|---:|---:|
| First request | Full | 27.118621 | 29.389144 | 0/384 |
| First request | Accepted ARM PACES | 14.901258 | 15.897723 | 0/384 |
| First request | New PACES | 14.687705 | 15.702601 | 0/384 |
| First request | Fixed SQP, N=30 | 7.317992 | 8.686308 | 0/384 |
| Restored history | Full | 15.113273 | 16.276421 | 0/768 |
| Restored history | Accepted ARM PACES | 5.042549 | 6.557799 | 384/768 |
| Restored history | New PACES | 5.031505 | 6.474866 | 384/768 |
| Restored history | Fixed SQP, N=30 | 2.977046 | 3.366835 | 768/768 |

New-minus-accepted P95 differences have paired 24-start cluster-bootstrap 95%
intervals of [−0.266299, −0.104806] ms for first requests and
[−0.108558, −0.059491] ms for restored requests. The 2,000 draws retain both
conditions, cycles, eight repetitions and four methods within each start.
These intervals describe this reused finite cohort and acquisition. Earlier
AGX acquisitions, profiling, smoke tests and GPU probes are not pooled.

## Protocol and numerical checks

See [PROTOCOL.md](PROTOCOL.md) for the pre-registered source, runtime, schedule
and timer contract. The 144 archived records comprise 24 starts, two conditions
and cycles 0/7/19, with 120 distinct complete-input hashes. Eight balanced
Williams passes produce 1,152 groups and 4,608 valid returns. First requests
start without queue history after initialization; restored requests reconstruct
archived history separately. Neither denotes process-cold boot or uninterrupted
live control. No motor command is sent to a robot.

All 1,152 groups match bitwise for Full versus accepted PACES, Full versus new
PACES, and accepted versus new PACES, including selected horizon, every objective
field and complete decision arrays. All outputs are stable across eight passes.
The separate preflight matches 634 endpoint calls (144 floor, 344 lower, 146
upper); all 344 lower calls admit the new kernel. The preflight also passes 96
new lower synthetic cases and 84 inherited upper cases, including fallbacks
and floating-environment restoration. The original 775 numerical source files
are unchanged in the new 783-file closure.

Fixed SQP is a timing/quality reference, not an identical-output replacement.
On first requests Full/PACES choose 40 stages while fixed uses 30; all extra
10-stage suffixes are retained. On restored requests all choose 30, but fixed
motor arrays are not bitwise identical (maximum recovered-command difference
4.547400e−7). Complete comparisons, objectives, shapes and suffix counts are
saved in [fixed_differences.json](data/restore_p95/fixed_differences.json).

The board runs isolated CPython 3.12.15, Ubuntu 22.04.5 / L4T R36.5.0,
kernel 5.15.185-tegra, CPU 4 affinity, one BLAS/OpenMP/MKL thread, ordinary
enabled GC `[700,10,10]`, MODE_50W and the unchanged `schedutil` policy.
See the hardware limitations and additive P95 breakdown in
[analysis/results.md](analysis/results.md).

## Reproduce the recorded analysis

From the repository root, with the project analysis dependencies installed:

```bash
python -B -m experiments.agx_restore_p95_20261122.replay verify \
  --out experiments/agx_restore_p95_20261122/raw/formal/results
python -B -m experiments.agx_restore_p95_20261122.report \
  --source experiments/agx_restore_p95_20261122/raw/formal/results \
  --out experiments/agx_restore_p95_20261122/data/restore_p95 --check
```

Omit `--check` from the report command to regenerate the five derived files.
The reporter independently reads full outputs and recomputes metrics,
decision identity, paired confidence intervals, actual P95-rank attribution,
fixed-queue differences and source/input/order bindings. It does not run a solver.

For a new board acquisition, follow the recorded sequence in
[raw/deployment/run_stage.sh](raw/deployment/run_stage.sh): source the isolated
runtime and thread environment, run `native_probe`, run a nine-input smoke with
that exact source-bound `--kernel-preflight`, independently verify it, then run
the eight-pass `replay measure --variant restore_p95`. Use new output directories;
the script intentionally refuses to overwrite this acquisition. Verify all
stages, collect before/after hardware snapshots, then retrieve and verify every
raw hash before reporting. The exact original script retains board-specific
runtime paths rather than pretending to be a generic installer.

## Evidence map

- [data/restore_p95/report.json](data/restore_p95/report.json): independently
  recomputed metrics, contrasts, component clocks, hardware and evidence hashes.
- [data/restore_p95/metrics.csv](data/restore_p95/metrics.csv),
  [contrasts.csv](data/restore_p95/contrasts.csv), and
  [request_components.csv](data/restore_p95/request_components.csv): derived tables.
- [raw/formal/results](raw/formal/results): complete immutable decision returns,
  registration, preflight, independent numerical audits and per-request clocks.
- [analysis/results.md](analysis/results.md): findings and remaining P95 gap.
- [analysis/baseline_gap.md](analysis/baseline_gap.md): decomposition of the
  earlier accepted acquisition, kept separate from current measurements.
- [analysis/code_review.md](analysis/code_review.md): exact arithmetic, guard,
  signed-zero and fallback review of the new ARM lower implementation.
- [analysis/prefix_feasibility.md](analysis/prefix_feasibility.md): a separate
  failed witness-shortcut diagnostic; it did not enter the timed implementation.

The transfer archive SHA-256 is
`2e4ffe91ff496ba1765d4d0f9518bb3d3220634125ad93a6c54c9e7b38224a64`.
All 69 transferred files were checked. Board-side stage and verification exit
codes are zero; the independent Mac replay verification and deterministic
report check also pass. The board remains powered on.

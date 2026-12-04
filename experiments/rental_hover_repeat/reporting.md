# Offline report for a completed hover campaign

Set `campaign` to the complete campaign directory copied from the rental and
`out` to a fresh destination. Run from the repository root with the project
Python environment. The main report verifies the frozen registration, native
publication and raw archives. The CPU model in its output comes from the
recorded resource snapshot.

```sh
python -Bm experiments.rental_hover_repeat.report \
  --campaign "$campaign" --out "$out/main"
python -Bm experiments.runtime_allocation.diagnostics.cold_cost \
  --rental "$campaign" --out "$out/cold"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -Bm experiments.runtime_allocation.diagnostics.hold \
  --campaign "$campaign" --hop "$hop_checkout" --out "$out/hold"
```

The hold replay requires the pinned HOP checkout used for the hover plant.
The first two commands use recorded solver outputs and clocks.

* `main/groups.csv` contains 16 rows. Within each budget and order, all four
  controllers retain their own scheduled-release denominator, valid deliveries,
  actual first installations by 5 ms, successes and complete-flight cost.
  First, later and pooled quantiles use elapsed wall time for attempted requests.
  The fixed-SQP cost comparison reproduces the native paired complete-flight
  estimand and its interval.
* `main/paired_p95.csv` gives the observed difference in P95 between PACES
  with worker cleanup and its predecessor. Its 1,000 paired bootstrap draws
  resample retained starts within the original cohort and quadrant strata,
  retaining disturbances and later requests together. Intervals are conditional
  on the recorded campaign.
* `main/summary.json` gives raw Full–PACES match counts for horizon, objective,
  raw controls, raw motor queue, recovered queue and the complete decision.
  Each of 144 restored inputs is evaluated in six passes. In the archive,
  `audit/registration.json` binds the input list by SHA-256 and
  `audit/summary.json` binds the six raw pair shards.
  The summary also identifies the slowest request in each group and every
  request with a measured generation-2 collection. `main/hover_repeat.pdf`
  and its PNG preview are generated from the same group summaries.
* `cold/report.json` attributes cold and later requests to measured
  certification, candidate solves and refinement. The free-proposal batch
  lies inside witness generation. The report gives the per-request fraction
  of certificate time consumed by the batch. For each gen-2 collection it
  reports a lower bound on the overlap with each enclosing stage. Proving
  overlap identifies a timed stage, while the triggering allocation would
  require its stack. The original counters cover the complete container run
  for throttling and individual requests for collector pauses.
* `hold/report.json` and `hold/groups.csv` give the sampled settling time and
  first installed optimized queue separately from the available fallback motor
  command. Each comparison checks the full executed motor and state sequence.
  A measured positive return already installs at tick one or later.
  Enforcing a one-tick minimum gives a matched offline comparison for that
  policy. Delaying an originally immediate queue changes future feedback and
  requires separate live-feedback integration as documented in the original
  hold protocol.

Use the complete native campaign directory for archival. It groups the
registered immediate/measured trajectories, restored-input audit,
supplemental physical verification, native report and host/runtime
provenance. The historical reference occupies about 490 MiB. Compiled
workers and generated solver build directories are separate from this
offline evidence.

The two-processor manuscript table selects the primary measurement order.
The generator checks each P50, P95 and count against the complete-request
component in each processor's native publication.

```sh
python -Bm experiments.rental_hover_repeat.paper_table \
  --campaign "$campaign" --report "$out/main" --out "$out/hover_table.tex"
```

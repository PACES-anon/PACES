# Arithmetic-boundary audit: protocol and scope

This is a local numerical diagnostic, not a robot experiment, latency measurement, or native acados/HPIPM retest. No remote machine or onboard board is used. The production guard constants and interval evaluator remain unchanged.

The protocol is fixed before execution:

1. Replay the archived 1,152 affine trace settings using the existing `theory_audit.preview_study` implementation. Record the zero-price differences between binary64 ranking and decimal addition of the already rounded archived components. These decimal sums are **not exact model objectives**. Check whether guarded search differs from binary64 full enumeration; never rename a mere ranking difference as an incorrect exclusion.
2. Check a separately labeled, synthetic scalar cancellation family. Use `A=1`, `B=0`, `d=(delta,-delta)`, `x0=goal=offset`, `q=qf=r=1`, input box `[-1,1]`, horizons `{1,2}`, and initial candidate 2. The fixed Cartesian grid is offsets `{0,100,1e8,1e12,1e14,1e15,1e16}`, deltas `{2,4,6}`, and prices `{0,.25,1}`: 63 cases, all retained. No parameter adaptation after observing the results.
3. Since `B=0` and `r>0`, each candidate has the unique optimal control sequence `u=0`. An explicitly labeled analytic candidate adapter supplies this sequence through the ordinary production rollout and cost routines; it does not imitate the native QP solver or fabricate its residuals. Compare the actual legacy `nonlinear_screen.controller.search` Full/PACES returns. Recompute exact represented-model objective values and dual values using independent `Fraction` oracles.
4. Pass **the same immutable model, controls and multiplier witness** to the real outward-interval C evaluator. Compare the disputed legacy lower bound and the interval enclosure with the exact dual value. Also run the production verified-search entry point with the same analytic candidate adapter. Its reference ranks verified feasible-cost upper scores, so its winning horizon is compared with its own exhaustive reference, separately from native-objective ranking.
5. Save all case outcomes, exclusion traces, input values as binary64 hexadecimal strings, full control sequences, and source hashes. If no incorrect exclusion is found, report that negative result. Do not infer physical trajectory changes from a changed planning horizon; these analytic controls are zero and have only horizon-dependent length.

The illustrative mechanism to test is cancellation in the original dual expression, not a changed guard: at `offset=1e16`, `delta=2`, the horizon-1 adjoint is 2. Its exact dual value is `2 + price`; the binary64 expression contains terms near `2e16`. This is a constructed arithmetic stress case far outside the robot operating-state envelope. The expected failure is a hypothesis until checked, and is not attributed to the historical 73 near-tie settings.

Run from the repository root with NumPy, SciPy, Clarabel (an import dependency only; no Clarabel optimization is run) and a C compiler. The existing local environment is `build/multistep/venv/bin/python`:

```bash
build/multistep/venv/bin/python -B -m experiments.paper_followup_20261122.rounding_case
build/multistep/venv/bin/python -B -m experiments.paper_followup_20261122.rounding_case --check
```

The script writes `data/rounding_summary.json`, `data/rounding_cases.csv`, `data/rounding_archived.csv`, and `data/rounding_table.tex`. It reuses a local interval build under `build/paper-followup-rounding`. The output includes the native build provenance. `--check` validates deterministic output bytes in the same software environment; elapsed timings from the search routines are excluded from this diagnostic archive. No production algorithm or manuscript is modified.

## Observed outcome and exact explanation

The fixed run reproduced all 1,152 archived settings. The 73/288 zero-price rank changes remain differences between decimal addition and binary64 addition of previously rounded terms; guarded search has **zero differences from its native binary64 exhaustive reference**. All 1,152 archive records are retained in `rounding_archived.csv`.

The separate 63-case synthetic family produced three cases where the default guarded dual is not a lower bound and legacy PACES omits the canonical exact winner: `offset=1e16`, `delta=2`, with all three declared prices. Two are strictly suboptimal (`w=.25` and `w=1`); the zero-price case has equal costs and violates only the earliest-horizon tie rule. All other 60 cases are retained. All 63 exact rational dual and primal values lie in their same-input interval enclosures, and verified PACES matches its own upper-score Full reference in all 63 cases.

For the predeclared illustration `R=1e16`, `delta=2`, `w=1/4`, the exact dynamics give `x1=R+2`, `x2=R`. Positive control cost and `B=0` imply unique optimal queues `[0]` and `[0,0]`. Thus

```
J*(1) = 2 + w   = 2.25
J*(2) = 2 + 2w  = 2.50
D1(y=2) = w + 2R + 4 - (2R + 2) = 2.25.
```

In the unchanged binary64 dual expression, the terminal term near `-2R-2` loses the small term under rounding. The computed dual is `4.25`; the default `1e-10` relative guard gives `4.249999999575`. After candidate 2 provides `U=2.5`, the unchanged search margin `1e-7 * max(1,|U|)=2.5e-7` still admits the false exclusion of candidate 1. The production interval evaluator on that **identical model and witness** instead returns `[-24.000000000000004, 28.000000000000004]`, which cannot authorize the exclusion. It is deliberately conservative under this extreme cancellation; this diagnostic does not assert that its upper-score ranking universally equals exact-cost ranking.

This establishes only that a fixed guard is not a universal numerical certificate. It does not indicate a measured robot failure rate, alter the native solver, or change the assumptions of the paper's exact-score/verified-score guarantees. The two queues differ in length, not in their common command values; no physical trajectory or motor-command change is inferred.

# Strict certification budget and native-witness study

This protocol is additive. The preceding 197 numerical sources and 450
supplemental sources remain byte-identical. All arms use the same frozen
configuration, canonical candidate solver, actuator box, verified-upper ranking,
tie rule, SQP tolerances, initialization policy, and complete nonlinear recovery.
The candidate grid remains 30, 35, 40, 45, 50, 55, 60.

## Questions and arms

The primary question is whether optional certification can avoid cold-start
tail regressions while retaining continuous-replanning savings. Five arms
separate exhaustive reference, current cached PACES, budget scheduling alone,
native dual-witness reuse alone, and their combination. Native multipliers are
only proposals. The existing outward-rounded verifier must certify a strict
lower-bound/upper-bound separation before a horizon is excluded. A predicted
benefit or an exhausted budget never authorizes exclusion. Insufficient proof
retains the candidate for canonical enumeration, reusing completed candidates.

Certificate intervals, exclusion order, and exclusion sets may change. The
required preservation target is the canonical selected horizon, original
objective, verified selected score, and complete motor/control/state outputs.
Post-selection SQP is unchanged. Intermediate candidate calls remain independent
of visit order; online scheduling is not allowed to change solver precision.

The final engineering policy pays for at most one free-proposal bootstrap
batch, records its actual cost, and separately reserves enough initial credit
to attempt a strict check. With first-candidate solve-plus-upper time `c0`,
`rho=0.10`, and seven horizons, validation credit is
`floor(max(c0, rho*c0*(H-1)))`; `rho=0` disables this exploration. The initial
allowance equals the actual bootstrap cost plus this validation credit. Each
strict exclusion earns `c0` additional credit. Multiplier construction and its
strict lower evaluation form one nonpreemptive atomic action, so preparation
cannot consume the allowance and stop just before validating that multiplier.
The recorded accounting inequality is optional cost no greater than initial
allowance plus earned credit plus the largest admitted atomic action. The
bootstrap is fully charged to end-to-end latency; its inclusion in the
allowance is explicit and does not turn this rule into a wall-time speedup
guarantee. The retained-only first development attempt and its source snapshot
are preserved; its smaller allowance admitted no strict checks and is not the
final policy. Prospective inputs remain untouched during that adjustment.

At most one shared-face proposal is considered after two canonical candidates
have been solved. Its admission estimate scales the measured bootstrap cost
by the number of remaining face targets divided by the initial free-target
count. This estimates the work of a new native batch, rather than charging
already completed multiplier construction again. The estimate only decides
whether to attempt the batch within the existing allowance; it changes no
budget credit and cannot authorize exclusion. The proposed face multipliers
still require strict validation on the original input box. The trace records
the estimate and both target counts. The preceding conservative estimate and
its retained-only development outputs are preserved in a separate source and
data archive; none of these development adjustments use prospective outputs.

## Data registered before prospective measurement

The first 144 inputs are copied verbatim from the strict-certification archive:
48 have no previous control sequence and 96 include previous controls. They
serve as development/diagnostic and regression inputs, not a fresh test sample.

`inputs.py` registers 48 prospective cold inputs using seed 2026111601. There
are 24 explicit left/right pairs. Each combines large x/y displacement,
outward horizontal velocity, elevated z, and nonzero attitude; every state
coordinate lies within the coordinate-wise envelope of the retained cold
inputs. Body rates remain zero, as in those retained inputs. This is an
outcome-blind difficulty design, not a claim that every new input is empirically
harder. No output, success result, selected horizon, or timing is used in input
generation. Every prospective input, including a failed return, is retained.

Prepare the inputs before testing them. Development uses only the retained
cohort. Freeze the final numerical source manifest after development and before
the first prospective measurement. Changing the candidate after prospective
results requires a new, explicitly disclosed study; do not silently replace
test inputs or call retested inputs an untouched test set.

## Measurement

Run all five arms sequentially on the same pinned CPU using the rented
instance's recorded AVX native runtime and normal Python GC. Rotate arm order
across fixtures and reverse each paired pass, for six passes. The formal census
is 192 inputs x 6 passes x 5 arms = 5,760 returns in 1,152 comparison groups.
Keep every pass, tail, failure, and raw output. Development/smoke runs have their
own directories and fail the formal-census flag even if their checks pass.
Raw returns are stored in six per-pass gzip shards, `pairs-000.jsonl.gz` through
`pairs-005.jsonl.gz`, to keep individual reproducibility artifacts manageable.
The summary binds every shard by filename and SHA256 and hashes that sorted
compact JSON mapping as the aggregate raw identity. Missing, extra, or mixed
single-file/per-pass archives are rejected. Earlier engineering single-file
archives remain readable and retain their original single-file hash convention.

The timed boundary includes initialization, linearization, all certificate
generation and rigorous validation, scheduler decisions, fallback bookkeeping,
candidate solves, SQP, recovery, request-local binding and cleanup, and the
shared complete motor-queue validation. Worker RPC/serialization and an
additional independent nonlinear replay are outside the timer. Component
quantiles are never added. A certificate budget checked between atomic calls
may overrun by its final admitted call; it is not a wall-clock deadline theorem.
The new scheduler's certification timer additionally attributes residual
search bookkeeping to scheduling; the old implementation's component timer is
narrower. Complete-request boundaries are identical and are the primary
performance comparison.

Resource records cover affinity, quota, throttling, topology, frequency,
pressure, instance process activity, and native/library identities. A quiet
container and the user's reservation do not establish physical-host isolation.
No old soar timing is pooled with this campaign.

## Admission and reporting

For each same-input group, compare every candidate to Full, including T, J,
the local QP objective, all raw and recovered motor commands, full states,
residuals, solver status, refinement iteration count, and refinement seeds.
Check every recorded exclusion against its strict interval separation and
Full's independently solved score. This recorded-value audit does not re-prove
an interval theorem from JSON; the validated numerical kernel supplies that
guarantee. Verify candidate partitions, declared work budgets, timer nesting,
complete nonlinear queue replay, unchanged solver options, and output stability.

Report per-pass P95, median, and mean for retained cold, retained warm, and
prospective cold cohorts, as well as retained/all aggregates. Report all
candidate counts, full-scan requests, fallback requests, invalid returns, and
valid completions within 50 and 100 ms. These are offline request metrics;
they do not establish new closed-loop success, actuator hold behavior, or
5-ms command installation. The primary contrasts are Combined versus current
PACES and Full on cold P95, and Combined versus current PACES/Full on retained
warm latency. Ablations diagnose scheduling and witness effects separately.

## Commands

```sh
python -B -m experiments.certificate_budget.run prepare --out PLAN
# Develop only on retained data, with separately frozen engineering manifests.
# After the numerical candidate is final:
python -B -m experiments.certificate_budget.run freeze --out PLAN
taskset -c 23 python -B -m experiments.certificate_budget.run measure \
  --plan PLAN --out DATA --runtimes RUNTIMES.json --generated GENERATED \
  --passes 6 --idle-confirmed
python -B -m experiments.certificate_budget.run report --out DATA
python -B -m experiments.certificate_budget.run audit --out DATA
```

For an engineering run only, add `--cohort retained --passes 1`, optionally
`--limit 4`. Each source candidate gets its own immutable manifest and output
directory. The frozen input registration may be copied unchanged into the
engineering and final plan directories.

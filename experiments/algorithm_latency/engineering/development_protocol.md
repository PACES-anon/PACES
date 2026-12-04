# Closed-loop development before algorithm selection

This protocol is declared before any new candidate timing. Only the original
eight development starts and both original disturbances are used. The preceding
confirmation archive serves only as development input in this new study. The
24 retained starts cannot select or revise a configuration.

First complete the twelve-configuration, six-pass identical-input probe and its
numerical audits. Among latency-admitted nonbaseline configurations, choose one
representative per (costate seed, nominal-tail) family: minimum worst-pass P95,
with lexical candidate ID breaking exact ties. Only screening schedules are
collapsed; all twelve probe results remain archived. A representative's Full
numerical decisions have already been audited against the same family. This
rule is fixed before the probe results are known.

Run each representative plus the original shared-face PACES and fixed N=30 SQP
on all 16 start-condition cases. Include immediate primary (budget 0) and
measured-delay 50 and 100 ms in primary and reverse order: 80 episodes per arm.
Rotate the arm order across starts/budgets. Each complete 4 s episode stays in
its dedicated AVX worker. All methods use the same user-affinity-reserved
profile, one CPU, normal GC, original constraints and solver tolerances/caps.
Construction is offline; every state-dependent computation and validation is
inside the original request timer. No raw result, failed case or tail is removed.

Reintegrate every archived command with the original independent Python plant,
checking observation states, queues, installs, complete states/motors, success,
violations and full-duration executed cost. This replay performs no solve and
cannot replace a measured latency. All source/input/runtime hashes must agree.
The development bundle retains byte-identical copies of the probe summary,
registration and completion seal; its shortlist and complete original eight-start
schedule are recomputed when summarizing. Worker startup and shutdown record
actual affinity, normal-GC state/thresholds, thread limits and AVX library hashes.
Every worker must retain the same registered single CPU and runtime. Failed
initialization, episode execution, shutdown or replay preserves all completed
raw episodes plus the failure record, completion seal and rejecting summary.

For admission, each candidate must retain complete 16-episode/320-request
groups, no exits/invalid returns/raw or applied motor violations, and success,
effective delivery and native fresh-KKT convergence counts no lower than the
same-run preceding PACES. Every measured group must install all first commands
at tick 1 in the actual `installed` events (not just the scheduled time), have
P95 no greater than preceding PACES, and total executed cost no
greater than preceding PACES. Cost comparisons allow only 1e-10 relative
floating-point equality; this is not a solver tolerance change. Immediate cost
is reported in full but does not gate the measured-delay objective.
Every submitted candidate plan must satisfy the original complete acceptance
contract and retain valid wall/CPU/GC timing fields. Missing raw-violation counts
remain unknown and reject admission; they are not counted as zero. A P95 is
reported only when the complete submitted group has valid timing, without
dropping an invalid or slow sample. Partial or failed groups remain in the report
and cannot admit a candidate.

If multiple candidates pass, select the smallest summed executed cost over all
four measured groups. Values within 1e-8 relative equality are ties, broken by
worst measured-group P95, then worst identical-input probe P95, then candidate
ID. Preserve every quality/cost/latency gate. If none pass, select nothing and
report the negative result. Freeze the selected configuration and sources before
any formal retained-case experiment. Formal outcomes cannot trigger reselection.

# Separating delayed dispatch from horizon screening

This note concerns an execution-policy limitation discovered after accelerating
search. It does not change the fixed-horizon LP, nominal control sequence,
actuator limits, target, disturbances, terminal membership, or success metric.

The measured campaign's existing executor applies an old plan while a fresh
request is computing. At delivery, it propagates the new nominal initial state
for the elapsed delay and adds the tube feedback correction. For delay `delta`,
old command `u_old`, and new nominal first command `v_0`, the pre-delivery states
are

\[
x^-=A_\delta x+B_\delta u_{old},\qquad
z^-=A_\delta x+B_\delta v_0.
\]

Its fresh requested control is therefore

\[
u^+=v_0+KB_\delta(u_{old}-v_0).
\]

At the first request the old queue is empty, so `u_old=0`. The optimizer imposes
`v_0 in U`, without feedback reserve at stage zero because `S(0)={0}`. There is
no guarantee that the added delay correction remains in `U`. At the frozen
initial state and a 15 ms delay, the nominal x-component is exactly 1, while
the correction adds `0.001007125354...`. This is an executor mismatch with the
stage-zero tightening assumptions, not a nominal LP constraint violation.

A separate candidate policy applies the freshly delivered nominal command
`v_0` directly, as Algorithm 1 specifies for its immediate-update case, while
retaining the existing tube feedback for an older, unexpired plan during
computation. This changes the actual requested command; it is not a change to
how clipping or raw violations are counted. It trivially preserves the fresh
command's nominal actuator-box feasibility. It does **not** establish delayed
recursive feasibility or tracking robustness: delayed execution remains
outside the original theorem, and old-queue errors can include delay effects.

`dispatch_ablation.py` fixes every request delay at 15 ms and uses only the
twelve original development streams. Both policies complete all twelve
maneuvers with terminal membership. Existing delay compensation produces 37
pre-limit violating segments and zero strict successes. Fresh nominal dispatch
produces no such violations and ten strict successes. Cases 06 and 10 still
violate the terminal cone, under the same predeclared strict metric. Median
terminal miss changes only from 6.4370 to 6.4389 cm, so this is a request-limit
compliance improvement, not a tracking-accuracy gain. Neither policy has applied
actuator violations after the unchanged physical saturation.

Any subsequent measured comparison must apply the same declared executor to
ATCS and PACES, preserve the original campaign as an ablation, and separately
report computation improvements and the effect of this dispatch-policy change.
The production `dispatch_run.py` validation reuses the existing 24 observed
streams and labels this scope explicitly; it is not an independent holdout.
An unseen-stream challenge remains future work. The injected-delay ablation is
neither a runtime measurement nor holdout evidence.

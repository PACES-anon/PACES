# Postmeasurement nonlinear replay addendum

The original numerical protocol and its 661 source hashes remain unchanged.
The complete formal run executed 192 immediate and 768 delayed episodes before
its original Python replay stopped. Its failed `data/validation.json`, launch
exit code, traceback and every raw episode are retained without replacement.
No controller, solver precision, actuator limit, success threshold or timing
sample was changed in response to that failure.

## Diagnosis

The first reported mismatch occurs in the Full arm, primary order, 50 ms,
`new_09_nominal`, release 7. The physical replay input and the archived request
input are bitwise identical. Nevertheless, the separately implemented C and
Python nonlinear predictions diverge: the first-step difference is about
5.55e-17, the accumulated rollout first exceeds the existing tolerance at
stage 33, and the stage-40 difference reaches about 4.38e-5. The predicted path
is highly sensitive. This episode also fails physically and remains a failure
in all success and cost denominators.

The comparison uses two finite-precision evaluations of the same discretized
model. Agreement after an independently accumulated long rollout and agreement
at each local transition are different checks. The supplemental verification
does not relabel the former as passed or increase its tolerance.

## Additional evidence and its limits

The supplemental route explicitly requires all of the following:

1. Every original source, runtime, input, episode and completion binding remains
   valid. Every scheduled case and every error, late return and early exit is
   retained.
2. The pinned native predictor exactly reconstructs every usable complete
   state/motor queue, cost and validation diagnostic. No optimizer is invoked.
3. The independent Python dynamics checks each archived state transition at
   the original `rtol=2e-11, atol=5e-10`. This removes accumulated sensitivity
   from the local equation check; it is not a claim of global rollout equality.
4. The original nonlinear physical simulator reproduces the executed states,
   motors, installation events, delays, costs, failures and success decisions
   using its unchanged comparisons. Only its queue-check callback is extended;
   numerical integration and outcome rules are unchanged.
5. The original whole-rollout verdict is evaluated and retained for every
   request, including all disagreements. The postmeasurement supplement and
   its source hashes are separate from the preregistered numerical protocol.

These checks establish replay integrity. They do not prove nonlinear global
optimality, robust recursive feasibility or physical safety. Strict interval
certification concerns the unchanged affine horizon-selection subproblem and
its canonical output-preservation conditions. The separate six-pass
same-input audit continues to use the original verifier on the immediate
source population; the supplemental route cannot waive that audit.

Reporting must request the supplemental directory explicitly. Without it, the
original failed validation still prevents publication. A supplemental failure
also prevents publication. All figures and tables bind both the retained
failure and the additional verification evidence.

## Completed supplemental census

The supplemental run reconstructs all **960 episodes** with zero physical
state discrepancy. It checks **18,847 attempted requests**, retaining **104
failed planner returns**, and reconstructs all **18,743 usable complete native
queues bitwise**. The independent Python checker covers **571,030 state
transitions**; its maximum absolute local difference is 3.553e-15 and maximum
tolerance ratio is 4.329e-6. Every replayed request input is bitwise identical
to its archived input.

The legacy accumulated prediction comparison retains **15 mismatches**:
9 Full and 6 prior PACES, with 4 late and 11 on-time returns. Thus these are
not all rejected queues. The immediate cohort has no such mismatch. Their
individual records, predicted trajectories and actual execution outcomes are
preserved in the supplemental request ledgers.

Measured execution retains all **15,360 scheduled releases**: 15,008 observed
releases, including one busy release, plus 352 releases unissued after physical
termination. The additional 3,840 immediate releases give the original 19,200
scheduled denominator. The same-input audit remains separate and passes its
original accumulated prediction comparisons without this supplemental route.

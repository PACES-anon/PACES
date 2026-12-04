# Cone-constrained free-endpoint prefix certificates

This refinement keeps the original orbital predictor, objective, actuator box,
cone sequence and ATCS terminal rule fixed. It strengthens the old coordinate
reachability envelope using one auxiliary linear program. The auxiliary solve
and dual evaluation belong inside the measured planning request and are counted
separately from candidate solves; total LP work includes both.

## Prefix relaxation

For a fixed request, let the candidate objective be

\[
J_N=N+\sum_{j=0}^{N}q^T|z_j-r_j|+\sum_{j=0}^{N-1}r_u^T|v_j|.
\]

For a selected prefix length `h`, minimize the same running terms through `h`
subject to the shared dynamics, fixed `z_0=x`, tightened input boxes `V_j`, and
moving tightened cones `C_j z_j<=b_j` only for `j=1,...,h-1`. Drop the terminal
condition completely. Denote its optimal running cost by `b_h` (without time).
Every feasible candidate of length `N>=h` contains this prefix, regardless of
whether it uses terminal equality C1 or the enlarged terminal zonotope C2.
All omitted costs are nonnegative, hence

\[
J_N\ge N+b_h,\qquad N\ge h.
\]

The prefix problems are nested: the next prefix retains the previous costs
and constraints and adds a state cone at the old free endpoint. Therefore
`b_(h+1)>=b_h` in exact arithmetic. A single bound `h+b_h>U` excludes the entire
suffix `N>=h`, including horizons beyond the allocated preview. This is not a
postulated upper bound on the optimal horizon.

An optional generic scheduling choice is to evaluate `h=ceil(1.5*N_incumbent)`
after finding the first feasible incumbent, limited by available preview.
Whether to solve that auxiliary relaxation is a computational heuristic; its
validity does not depend on the scheduling choice, a particular optimum, or
the benchmark starting state. No solved answer is cached across observations.

## Dual evaluation

The implementation does not use an approximate primal objective as a lower
bound. Let `y_j` multiply `z_j-Az_(j-1)-Bv_(j-1)` for `j=1,...,h`, and let
nonnegative `mu_j` multiply `C_j z_j-b_j` at intermediate stages. Define

\[
\alpha_j=y_j-A^Ty_{j+1}+C_j^T\mu_j\quad(1\le j<h),
\qquad\alpha_h=y_h.
\]

If `|alpha_j|<=q`, the one-norm conjugate gives

\[
\inf_z\{q^T|z-r_j|+\alpha_j^Tz\}=\alpha_j^Tr_j.
\]

For each finite input interval `[l,u]`, the infimum of
`r_u |v|-(B^T y_j)v` is the minimum over `l`, `u`, and the projection of zero
onto that interval. Thus every such witness yields the running-cost bound

\[
D_h=q^T|x-r_0|-y_1^TAx+
\sum_{j=1}^{h}\alpha_j^Tr_j-
\sum_{j=1}^{h-1}\mu_j^Tb_j+
\sum_{j=0}^{h-1}\inf_{v\in V_j}
\{r_u^T|v|-(B^Ty_{j+1})^Tv\}\le b_h.
\]

`bounds.py` converts HiGHS row marginal signs to these multipliers, clips cone
multipliers to the nonnegative orthant, and uniformly scales the witness into
the interior of `|alpha|<=q`. It then evaluates all interval infima explicitly.
A lower value remains valid even if the witness is suboptimal. A prefix LP
reported infeasible without a checked Farkas witness is marked unusable;
infeasibility is not replaced by a fabricated infinite lower bound.

The implementation includes a downward numerical guard based on absolute term
magnitudes. Its certificates are justified in real arithmetic with numerical
validation, not formal interval arithmetic. Tolerance guards and independent
full-horizon audits remain necessary. The optimization does not strengthen
ATCS's theorem for delayed physical execution or add a terminal cone constraint.

## Development checks

At the frozen initial input, the first feasible incumbent has `N=8` and cost
`41.3675666826`. One prefix at `h=12` gives checked dual value
`h+D_h=41.5728080405`, below the solved primal value `41.5728080467` but above
the incumbent. It therefore removes all candidates from 12 onward. These are
numerical development observations, not measured runtime claims.

`tests/test_orbital_prefix_bounds.py` checks the bound against separately solved
fixed-horizon LPs for every integer horizon 12 through 20, with additional C2
terminal sets, corrupted/repaired multipliers, and an infeasible relaxation.
It also checks that a prefix certificate is never applied before its own
prefix length and that the direct interface to the same HiGHS engine preserves
the prefix witness and bound.

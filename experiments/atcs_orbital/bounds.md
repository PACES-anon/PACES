# Orbital PACES bounds and scope of the certificates

This note explains the bounds implemented in `planner.py` for the frozen
Automatica 2025 orbital-servicing reconstruction. The underlying objective,
moving visibility cone, input tightening, and ATCS terminal-set rule are shared
by `atcs`, `screen`, and `exhaustive`. Only `screen` applies the additional PACES
tests below. Source reconstruction choices are recorded in `source.md`.

The inequalities below are valid in real arithmetic. The numerical
implementation uses ordinary double precision and explicit tolerance guards;
it is **not** an interval-arithmetic implementation or a formal floating-point
certificate. Same-input numerical audits complement, rather than replace, the
real-arithmetic derivation.

## 1. Fixed-request problem and exact common tightening

Fix the current observation `x`, absolute sample `k`, reference forecast
`r_j = r(k+j)`, and the installed ATCS history. Write the nominal dynamics as

\[
 z_0=x,\qquad z_{j+1}=Az_j+Bv_j.
\]

The horizon-`N` objective is

\[
 J_N=N+\sum_{j=0}^{N}q^T|z_j-r_j|
          +\sum_{j=0}^{N-1}r_u^T|v_j|,
 \qquad q>0,\quad r_u>0.
\]

Here `r_u` denotes the positive input weights called `r` in the Python model;
it is distinct from the reference `r_j`. The frozen benchmark uses all state
weights equal to 100 and all input weights equal to one. In particular, the
initial tracking term `c_0=q^T|x-r_0|` is included in the reported cost and the
ATCS decrease comparison, even though it is constant within one request.

Let `D=diag(W)` and `A_K=A+BK`. The disturbance tube is the zonotope

\[
 S_j=\bigl[D,A_KD,\ldots,A_K^{j-1}D\bigr][-1,1]^{nj},
 \qquad S_0=\{0\}.
\]

For a cone row `c^T z <= b`, exact Pontryagin tightening is

\[
 c^Tz_j\le b-\sum_{i=0}^{j-1}\|c^TA_K^iD\|_1.
\]

This calculation uses the actual moving row at absolute time `k+j`.
The componentwise input bounds are tightened by the same support calculation
applied to the rows of `K`. Consequently

\[
 V_j=\{v:\ell_j\le v\le u_j\},\qquad
 a_j=(\ell_j+u_j)/2,\quad b_j=(u_j-\ell_j)/2.
\]

The frozen inputs are symmetric, so `a_j=0`; the derivation also permits an
asymmetric nonempty box. Empty input boxes directly certify that the affected
candidate horizon is infeasible. Eq. (9) applies the tightened state cone only
at intermediate stages `j=1,...,N-1`. Its initial state and terminal set are
separate conditions; no additional initial or terminal cone is inserted.

For one search branch, the terminal condition is

\[
 z_N\in r_N+G[-1,1]^p.
\]

In C1, `G` is empty. In C2, Algorithm 1 fixes

\[
 G=\bigl[G_{\mathrm{previous}},A_K^{N_{\mathrm{previous}}-1}D\bigr],
 \qquad 1\le N\le N_{\mathrm{previous}}-1.
\]

This `G` remains fixed while comparing candidate horizons within that branch.
The power is the previous selected horizon minus one, rather than the new
candidate horizon or an entire newly recomputed disturbance tube.

## 2. Reachable prefix tracking-cost lower bound

Relax the cone and terminal conditions, but retain dynamics and the tightened
input boxes. At prefix stage `j`, every feasible state lies in

\[
 z_j\in m_j+[-s_j,s_j],
\]

where

\[
 m_j=A^jx+\sum_{t=0}^{j-1}A^{j-1-t}Ba_t,\qquad
 s_j=\sum_{t=0}^{j-1}|A^{j-1-t}B|b_t.
\]

The box is an outer approximation: it can discard correlation between state
components, which weakens the bound without invalidating it. The minimum
weighted one-norm tracking error over this box is

\[
 e_j=q^T\bigl[|m_j-r_j|-s_j\bigr]_+.
\]

Thus every feasible horizon-`N` plan obeys

\[
 J_N\ge L_N:=N+F_N,\qquad F_N=\sum_{j=0}^{N}e_j.
\]

The code stores `mid`, `span`, and the cumulative `floor`. Each `e_j` is
nonnegative and is computed from a prefix independent of the eventual horizon.
Therefore `F_N` is nondecreasing. If `L_h` exceeds an incumbent cost, every
horizon `N>=h` is inferior and the entire suffix can be skipped. This remains
valid even though the visibility cone and reference move: additional cone
constraints only reduce the feasible set, and `r_j` is the same fixed forecast
at a given prefix stage for all candidate horizons in this request.

The prefix proof does not require forecasts beyond the allocated capacity
`C` once an incumbent satisfies `C+1+F_C > incumbent`: every `N>C` contains
the same first `C+1` state terms and has nonnegative remaining costs.

## 3. Terminal reachability support test

For any nonzero direction `d`, the exact support radius of the relaxed reachable
zonotope in that direction is

\[
 \sigma_N(d)=\sum_{t=0}^{N-1}
             |d^TA^{N-1-t}B|b_t.
\]

The C2 terminal zonotope contributes

\[
 \tau_G(d)=\|d^TG\|_1.
\]

Intersection between the relaxed reachable set and the terminal set requires

\[
 |d^T(r_N-m_N)|\le\sigma_N(d)+\tau_G(d).
\]

If this fails for any tested direction, the candidate LP is infeasible and can
be skipped. A passing test does not prove feasibility. The finite direction
set contains coordinate axes and left singular vectors of short reachability
matrices. It need not enumerate all facets. Rounded or normalized directions
are still legitimate directions in real arithmetic; the numerical evaluation
of their supports remains subject to floating-point error.

The moving cone is absent from this relaxation, so it cannot turn a necessary
condition into an unsafe one. The term `tau_G` is essential in C2: testing only
arrival at the center `r_N` would incorrectly reject valid terminal-set plans.

## 4. Control-effort lower bound

Independently of the input-box centers, terminal feasibility implies

\[
 z_N-A^Nx=\sum_{t=0}^{N-1}A^{N-1-t}Bv_t,
 \qquad z_N=r_N+G\xi,\quad\|\xi\|_\infty\le1.
\]

Define

\[
 \delta_N(d)=\bigl[|d^T(r_N-A^Nx)|-\tau_G(d)\bigr]_+,
 \qquad
 \alpha_N(d)=\max_{0\le t<N,\,i}
             \frac{|d^TA^{N-1-t}B_{:,i}|}{(r_u)_i}.
\]

The triangle inequality gives

\[
 \delta_N(d)\le\alpha_N(d)
               \sum_{t=0}^{N-1}r_u^T|v_t|.
\]

Consequently, using the maximum over tested directions with positive `alpha`,

\[
 E_N=\max_d\frac{\delta_N(d)}{\alpha_N(d)}
 \quad\Longrightarrow\quad J_N\ge N+F_N+E_N.
\]

`F_N` bounds tracking cost and `E_N` bounds input cost, so adding them does not
count the same objective term twice. The maximum over directions is used;
summing their individual bounds would in general be invalid. The code returns
a zero contribution when `alpha<=1e-14`, conservatively abandoning that weak
or numerically delicate direction rather than dividing by it.

Unlike the prefix floor, `E_N` is not claimed to be monotone with horizon.
Therefore `N+F_N+E_N > incumbent` skips only that individual horizon. Suffix
termination uses `N+F_N` alone.

## 5. Common ATCS acceptance threshold and finite enumeration range

Both timed modes use the following elementary time-cost bound; it is not
credited as an incremental PACES improvement:

\[
 J_N\ge N+c_0.
\]

On the initial request, an actual feasible incumbent with cost `U` excludes all
integer horizons above `floor(U-c_0)`. This derives a finite search range from
the original unbounded-horizon problem, rather than postulating that the
optimum lies below the implementation capacity of 96. The exhaustive audit
mode enumerates the entire range derived from the first incumbent, including
any candidates made inferior by a later incumbent. The ordinary ATCS mode can
stop earlier using the current incumbent and the same time-cost floor.

On later requests, Algorithm 1 accepts C1 exactly when its optimum satisfies

\[
 J_{\mathrm{C1}}^*\le T,
 \qquad T=J_{\mathrm{previous}}^*-\lambda.
\]

It is sufficient to search for the best C1 solution with cost at most `T`.
Only integer horizons with `N+c_0<=T` can qualify. If any qualifying solution
exists, its best value is also the unconstrained C1 optimum. If none exists,
Algorithm 1 must choose C2 regardless of the value or feasibility of more
expensive C1 solutions. This is an exact branch decision, not a declaration
that the whole equality-terminal problem is infeasible. Both methods use this
same threshold reduction. C2 then optimizes over its published finite range
`1,...,N_previous-1`, using the fixed enlarged terminal set above.

If the allocated preview ends before the relevant global comparison or C1
branch decision can be certified, the implementation raises `SearchLimit`.
It does not return a truncated optimum or silently interpret resource
exhaustion as infeasibility. Enlarging the preview is then necessary to finish
that planning request.

## 6. Numerical implementation and limits of the claim

- HiGHS uses primal and dual feasibility tolerances of `1e-9` in both modes.
  The objective is recomputed from returned states and inputs, including the
  initial state term. A floating-point LP solution is not automatically an
  exactly feasible real-arithmetic incumbent.
- The prefix floor subtracts `2e-8` from each coordinate residual before the
  positive part. Endpoint support and effort tests use an outward tolerance
  `2e-8*(1+abs(endpoint)+support)`. Objective comparisons and integer limits
  use `2e-7*max(1,abs(bound))`. These choices reduce pruning near numerical
  boundaries; they are not proven global roundoff enclosures. There is no
  directed rounding or interval LP feasibility verification in this code.
- The frozen gain and positive decrement use the vertex-enumeration and Schur
  tail enclosure method described in `source.md`. That mathematical enclosure
  is valid in real arithmetic; its NumPy evaluation likewise is not a formal
  machine-arithmetic proof. The published gain was unavailable, so the used
  decrement is explicitly reported for the reconstructed gain.
- Identical horizon and objective follow from valid bounds and the common
  tie rule in exact arithmetic. The objective can admit multiple optimal
  control sequences, so mathematical optimality alone does not establish
  identical controls. Whole-sequence equality is checked empirically with the
  same deterministic LP backend, input arrays, history, and tolerance settings.
- ATCS's original recursive-feasibility and convergence results concern its
  stated disturbance/model assumptions and immediate receding-horizon updates.
  Measured command-installation delay, missed deadlines, and fallback execution
  are additional experimental mechanisms. The original theorem is not asserted
  for that delayed implementation without further analysis.
- “Horizon optimal” refers to the selected branch's nominal optimization
  problem: C1, or the explicitly capped C2 problem. It does not mean globally
  optimal disturbed closed-loop control, or a guarantee of improved task
  success against unrelated planners.

The same-input audit verifies selected branches, horizons, objectives, every
control sample, and constraint residuals against the common complete-range
enumerator. Those measurements support numerical equivalence on the archived
requests. They are not a universal proof that tolerance-based pruning is safe
for every possible input.

## Suggested main-paper text

For the reconstructed orbital benchmark, PACES relaxes the moving cone and
combines reachable-prefix tracking-cost bounds, directional terminal-support
tests, and control-effort lower bounds. C2 bounds include the exact adaptive
terminal zonotope. Both searches share ATCS's acceptance threshold and a
cost-derived finite horizon range. Bounds are valid in real arithmetic;
floating-point guards and same-input full-sequence audits provide numerical
validation, without claiming interval certification or extending ATCS's theorem
to delayed execution.

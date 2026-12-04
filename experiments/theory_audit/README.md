# What the PACES certificate guarantees

For a fixed horizon, $J^*(T)$ is the minimum **total** cost including the terminal term and time price. The free-prefix value $b_t$ minimizes running cost through stage $t-1$ over every reachable endpoint. The assumptions are shared prefix dynamics and running costs, feasibility under truncation, nonnegative remaining costs, and a time charge $wT$ with $w\ge0$. Define $U_t$ as the best exactly evaluated arrival through $t$ and $L_t=b_t+w(t+1)$. The following statements concern exact arithmetic unless explicitly qualified.

## What can the unread suffix change?

For a finite incumbent and $t<N$, every unseen arrival costs at least $L_t$. At equality the earlier incumbent wins the tie. Fix the observed data and allow unconstrained continuations with arbitrary nonnegative stage and terminal penalties. The set of possible **global** optimum values is exactly

$$[\min(U_t,L_t),\;U_t].$$

Choose remaining running costs that vanish at zero input, set the next terminal cost to a constant $c\ge0$, and choose all subsequent terminal costs larger than $U_t$. The global optimum is then $\min(U_t,L_t+c)$. Thus the worst loss from interruption is $(U_t-L_t)_+$, where $(z)_+=\max(0,z)$. If $L_t<U_t$, one admissible completion makes $t+1$ strictly better and another preserves the earlier incumbent. A procedure that has access only to this prefix cannot certify the same earliest horizon uniformly for both. A known tail model, known terminal geometry, or hard constraints can restrict the class of completions and change the tight bound.

For $w>0$, each additional read raises $L$ by at least $w$ and cannot raise $U$. At a live stage with finite incumbent, the basic test therefore requires at most $\min(N-t,\lceil (U_t-L_t)_+/w\rceil)$ more reads. This online bound uses quantities available at interruption. The stopping-lag bound in the paper instead measures work after the unknown earliest optimum $T^*$ and depends on its terminal excess. Zero future running costs and high terminal penalties attain the online bound. At zero time price the finite cap still bounds the number of reads.

## A cost that is available before the dynamics

In the unconstrained affine tracking model take the current message $(\mu_t,S_t,b_t)$ and the known next state-cost factor and target $(H_t,y_t)$. The free next endpoint leaves the shifted next input at zero. With $E=H_t S_t$ and $e=y_t-H_t\mu_t$,

$$b_{t+1}=b_t+\tfrac12\min_z\{\|z\|^2+\|Ez-e\|^2\}
=b_t+\tfrac12 e^\top(I+EE^\top)^{-1}e.$$

This identity uses the running cost at $x_t$ and does not require $A_t$, $B_t$ or the dynamics offset. The strengthened bound $L_t^+=b_{t+1}+w(t+1)$ is attainable with a zero terminal penalty at $t+1$. Since $L_t\le L_t^+\le L_{t+1}$, the basic test stops at most one stage after the preview. The second inequality is needed only when $t+1<N$. Both tests finish by the cap.

The factor-based reference implementation accepts an optional `next_state_cost(t)` callback. It supplies the exact factor and target for the zero-based stage $t$, or `None` when unavailable, including at the cap. The callback must obtain them independently of the next dynamics request. The implementation evaluates the least-squares residual by QR. The extra factorization has its own cost. [Reference implementation](../../reproduction/prefix_lqr.py)

On the archived time-varying curves the preview saved one stage in 394 of 1,152 settings with the binary64 stopping margin. At the selected flight release both scans read 29 stages and selected 27. At the selected Scout release the reads fell from 29 to 28 and the selected horizon stayed at 19. These are retrospective counts. The separate dense-oracle test below also calls the reference preview and records actual generator accesses. [Per-setting replay](preview_results.csv) · [Aggregate results](preview_results.json)

## What the arithmetic certifies

The analytical rule compares with equality and chooses the earliest minimizer. A strict numerical margin can delay that decision. In 73 of 288 zero-price settings, adding the archived rounded components in decimal arithmetic gave a different earliest horizon from binary64. The largest decimal excess for the horizon chosen by binary64 was about $5.76\times10^{-16}$. Both calculations start from the same previously rounded components. Neither reconstructs exact model coefficients or costs.

With inexact solves, let $U$ be the cost of a verified feasible plan at horizon $h$. Let $l_s$ be a verified lower bound on each evaluated $J^*(s)$ and $L$ a verified lower bound on the unread suffix. Then the overall optimum lies in $[\min(\min_s l_s,L),U]$. To certify $h$ as the earliest optimum it suffices to have $l_s>U$ for $s<h$, $l_s\ge U$ for $h<s\le t$, and $L\ge U$ for a nonempty suffix. Exact objective value additionally requires closing the gap at $h$. At the cap the unseen set drops out. The production QR margin $10^{-11}\max(1,|U|,|L|)$ alone does not verify any of these inequalities in real arithmetic.

The optional rational checker forms a primal upper bound by forward rollout. For the free prefix, choose arbitrary multipliers $\lambda_i$ for the state residuals, set $p_t=0$, and recurse $p_i=H_i^\top\lambda_i+A_i^\top p_{i+1}$. An independently checkable lower bound is

$$
p_0^\top x_0+\sum_{i=0}^{t-1}
\left(p_{i+1}^\top a_i-\lambda_i^\top y_i-\tfrac12\|\lambda_i\|^2
-\tfrac12\|D_i^{-\top}B_i^\top p_{i+1}\|^2\right).
$$

This follows from $\tfrac12\|v\|^2\ge\lambda^\top v-\tfrac12\|\lambda\|^2$, substitution of the affine dynamics, and minimizing the resulting input quadratic. For an evaluated arrival, introduce a terminal multiplier $\nu$, initialize $p_t=C_t^\top\nu$, add $-\nu^\top d_t-\|\nu\|^2/2$ and the time charge $wt$. The code uses rational inputs and positive diagonal $D_i$. Its four examples include a rank-deficient system with an unreachable soft target and tied optimal arrivals. The bounds both equal $3/2$, and the earlier horizon is certified. Weakening the evidence for a previously evaluated competitor leaves earliest optimality unresolved even though the suffix is excluded. [Rational witness checker](dual_witness.py)

### Two robot decisions with verified bounds

We reconstructed one local model from each simulation's recorded closed-loop state. For the inclined flight this is the last accepted iLQR pass at 5.0 s. For the Scout Mini it is the release at 25.2 s during the return course. Both domains contain the integer horizons 6 through 60. Each certificate reads just the first 29 stages. [Flight reconstruction](robot_flight.py) · [Scout reconstruction](robot_scout.py)

| Simulation | Verified shortest horizon | Minimum margin over earlier horizons | Minimum margin over later inspected horizons | Margin over the unread suffix |
| --- | ---: | ---: | ---: | ---: |
| Quadrotor | 27 | 0.004936 | 0.08788 | 0.05211 |
| Scout Mini | 19 | 0.0001071 | 0.00002673 | 0.001122 |

Each displayed margin is rounded down and measures a competitor's certified lower bound minus the chosen feasible upper bound, in that model's objective units. The verifier interprets each binary64 model coefficient as its exact represented value. It encloses the primal rollout and the dual recursion with Python integers on a grid with denominator $2^{112}$, rounding every bound outward. All comparisons use those integer endpoints. A floating-point Riccati solve proposes witnesses during reconstruction. The default replay reads the stored controls and dual multipliers directly. These certificates establish the decisions for the two archived local models. [Frozen models](robot_models.npz) · [Witnesses](robot_witnesses.json.gz) · [Verifier](robot_witness.py) · [Exact bounds and margins](robot_results.json)

## A nonlinear limit and a rank-deficient case

For a fixed nominal trajectory, exact local search and exhaustive local search agree. Identical initialization and deterministic control recovery, line search, tie handling and update criteria then give identical iterates by induction. This leaves the global nonlinear optimum unconstrained by the local certificate. A scalar example has $T\in\{1,2\}$, $w=1/8$, $x_0=0$, $x_1=u_0^2$, $x_2=x_1+4u_1^2$, running cost $u^2$ and terminal penalty $(x_T-1)^2$. At zero nominal input both input Jacobians vanish, giving local optimum $T=1$. The true one-step optimum costs $7/8$. At $T=2$, $(u_0,u_1)=(0,1/2)$ costs $1/2$, so the global nonlinear optimum selects $T=2$.

The QR message uses a minimum norm over latent coordinates and represents unreachable endpoints by infinite cost. For a rectangular factor with orthonormal rows, the minimum-norm representative of $Ov=r$ is $O^\top r$. This is sufficient even if the state reachability root is singular. The factor-level QR interface accepts rectangular or singular state-cost factors. The high-level iLQR wrapper takes Cholesky factors of the supplied state, terminal and input weights and requires positive definiteness there. The original HOP inverse-weight recursion states its positive-definiteness requirements in Assumption 2. [Reference QR interface](../../reproduction/prefix_lqr.py) · [HOP paper](https://www.roboticsproceedings.org/rss22/p186.pdf)

## Reproduce

From the repository root, run `make theory PYTHON=python` for the CPU checks with NumPy and SciPy. The results go to `build/audit/theory/`. The archived robot certificates alone require only NumPy and the Python standard library. To run the checks separately, use the following commands.

~~~sh
python -B experiments/theory_audit/audit.py --out rerun/theory_audit/summary.json
python -B experiments/theory_audit/preview_study.py --out rerun/theory_audit
python -B experiments/theory_audit/dual_witness.py
python -B -m experiments.theory_audit.robot_checks --out rerun/theory_audit
~~~

To reconstruct the two model prefixes from the simulation logs, use the reviewer dependencies and the pinned HOP checkout prepared by the reviewer runner. Set `HOP` if the checkout is elsewhere. The command below regenerates the coefficients, verifies them, and writes both the models and the results to the specified directory. Compare the model hashes to check for bitwise agreement with the archived coefficients.

~~~sh
python -B -m experiments.theory_audit.robot_checks --from-logs --out rerun/theory_rebuilt
~~~

The finite-state audit enumerates every control sequence in 128 small systems with rational costs, including tied optima and infeasible arrivals. It checks interruption intervals, the lag formula and 264 live-stage bounds on the remaining read count. In 12 independent affine systems a dense control-space least-squares oracle checks 84 endpoints, all 72 valid budgets and the preview's stage reads. Inputs include an unreachable component, empty or rectangular measurement factors and a nondiagonal input penalty. [Audit script](audit.py) · [Recorded checks](summary.json)

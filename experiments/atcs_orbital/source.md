# Source and reconstruction record

This experiment reconstructs the **fixed simulated debris-servicing docking-port example** in Quartullo et al., *Robust variable-horizon MPC with adaptive terminal constraints*, Automatica 179 (2025), 112465, Section 4.2. It is an equation-and-parameter reconstruction, not a recovered author implementation or a replay of the author's random trajectories. The immediate-update experiment tests the published discrete model. The 50/100 ms experiment is an explicitly added computational-deadline extension.

## Primary sources checked

- [Automatica article, DOI 10.1016/j.automatica.2025.112465](https://doi.org/10.1016/j.automatica.2025.112465), especially Eqs. (8)–(14), Algorithm 1, and Section 4.2.
- [Author-hosted final PDF](https://www3.diism.unisi.it/~giannibi/research/papers/ATCS_Automatica.pdf). SHA-256: `366cae46665cba997d6bec004fcb91570bec836e34e9af269fdd7044727d84f2`.
- [University repository record](https://usiena-air.unisi.it/handle/11365/1295854), which lists the published PDF, and [arXiv record](https://arxiv.org/abs/2410.08807).
- Leomanni et al., [*Variable-Horizon Guidance for Autonomous Rendezvous and Docking to a Tumbling Target*, JGCD 45(5), 846–858 (2022)](https://doi.org/10.2514/1.G006340), Eqs. (4), (5), and (14)–(16), specifically cited by the Automatica example. [Author-hosted PDF](https://www3.diism.unisi.it/~giannibi/research/papers/jgcd21.pdf), SHA-256: `363d91ae7900752f69e2c2ea71435beff1ebce412624eb335af784af05c77c34`.

On 2026-11-11, the article/author pages, repository record and exact-title searches did not expose an implementation archive, supplementary parameter file or disturbance log. This is a statement about the sources checked, not proof that no author code exists. The paper reports MATLAB/Gurobi on an Intel i7-1165G7; this reproduction uses a shared alternative LP backend for the two horizon searches, and must not claim to reproduce the published laptop runtimes.

## Published quantities retained

| Quantity | Value/source |
|---|---|
| Normalized HCW dynamics | Eq. (22), exact matrix exponential/ZOH discretization |
| Sample interval | `theta_s = 0.0123 rad`, stated physical period `11.7 s` |
| Initial normalized state | `1e-3 * [-2.1857, 0.5464, 0, 0, 0, 0]` |
| Component acceleration limits | `|u_i| <= 1`, physical scale `0.020 m/s²` |
| Disturbance half-widths | `[1e-6,1e-6,1e-6,5e-4,5e-4,5e-4]` |
| Docking-port / capture radii | `1.5 / 1.7 m` |
| Spin | `500 s` period, axis perpendicular to orbital plane |
| Cone half-angle | `pi/6`; square inner approximation, Eq. (24) |
| Feedback poles | `[0.6,0.6,0.6,0.5,0.5,0.5]` |
| Objective | One-norm, `gamma_z=100`, `gamma_v=1`; state stages `j=0,...,N` |
| Adaptive terminal rule | Algorithm 1; terminal equality trial, then Eq. (13) fallback |

The original model has a discrete additive disturbance. It does not specify a continuous forcing law for those disturbances. Here the archived disturbance is added once at the end of each original sample interval. The exact physical-time HCW transition is used to split intervals when measured planning delay postpones command installation. This added delay is outside the original recursion theorem's immediate-update assumptions.

## Necessary declared reconstruction choices

1. **Normalization.** We preserve the printed normalized initial state, normalized sample interval, and physical `11.7 s` period. Thus `eta = 0.0123/11.7`, position scale `u_max/eta² = 18096.371207614517 m`, and velocity scale `u_max/eta = 19.024390243902438 m/s`. The printed initial state converts to approximately `[-39.55324, 9.88786, 0] m`, rather than exactly the rounded prose `[-40,10,0] m`. The prose orbital altitude, rounded initial positions, normalized state and rounded sample time do not fully determine a mutually exact physical orbit; no extra Earth radius/gravity constant is silently introduced to alter the published normalized benchmark.

2. **Reference phase/sign.** The paper gives the spin period and axis but not a numerical initial phase or rotation sign. Figure 4 shows motion around the lower half-plane from the initial negative-radial/positive-transverse state, consistent with positive rotation about the RTN normal. We freeze that sign and align the initial docking axis with the exact published position: `phase=atan2(0.0005464,-0.0021857)`. This is a declared reconstruction choice, not a recovered numerical author phase. A provisional phase `pi` was rejected **before timing** because the moving cone becomes infeasible at intermediate stage 2, violating the paper's Assumption 1 even with a relaxed terminal condition. Alignment was selected geometrically and checked only for initial feasibility, not selected to improve PACES timing or completion statistics. Twelve cases share this exact state and reference; they differ only in frozen disturbances. They are not the original paper's 100 unspecified initial conditions.

3. **Rigid motion typo.** Automatica Eq. (23) prints `dot(z_v)=omega cross z_p`, after `dot(z_p)=z_v`. That does not describe the stated rigid circular rotation and is dimensionally inconsistent. The explicitly cited JGCD 2022 Eq. (4) instead gives `dot(p)=v`, **`v=omega cross p`**. This reconstruction uses the latter relation: an analytic constant-radius circle and its exact velocity. For constant normal angular velocity, the acceleration would be `omega cross (omega cross p)`. This correction is disclosed rather than pretending the printed Eq. (23) was executed literally.

4. **Cone orientation.** Eq. (24) does not list numerical `T(k)`. Following JGCD 2022 Eqs. (15)–(16), its rows are the docking-axis unit vector, in-plane tangent and RTN normal. The four nontrivial inequalities are `(±t-c*n)^T p <= -c*r_port` and `(±b-c*n)^T p <= -c*r_port`, where `c=tan(alpha)/sqrt(2)`. They imply the omitted redundant radial inequality. No additional physical state box is imposed.

5. **Feedback gain and decrement.** Only poles are printed, not `K`. We use a reproducible block-controllability construction. With `C` equal to the last three rows of `inv([B,A B])`, define `K=-C A²+1.1 C A-0.3 C`. Since `C B=0` and `C A B=I`, the closed-loop matrix satisfies `A_K²-1.1 A_K+0.3 I=0`; all requested poles are obtained. It gives the certified Eq. (14) lower enclosure `0.528364897125009`, not the paper's reported `0.58`. The used decrement is conservatively rounded downward to `0.528364897`. The enclosure enumerates all 64 box vertices for the finite convex one-norm sum and upper-bounds the Schur tail geometrically. The original gain is unavailable, so the difference is reported, not fitted away.

6. **Disturbances.** The author histories and distribution/seeds are unavailable. Twelve independent uniform box sequences are frozen with NumPy `PCG64`, seeds `2026111100,...,2026111111`, each 120 samples. Every paired comparison uses the same file. These seeds and all file hashes are in `inputs/design.json`.

7. **Finite resource limits and completion.** The unpublished horizon limit is explicitly set to 96 and the episode guard to 120 samples. These are resource guards, not a theorem that the unbounded optimum lies below 96. A result must be treated as incomplete if the search cannot certify that the remaining horizons cannot improve its incumbent. Algorithm 1 terminates upon a selected horizon of one. Success additionally checks the resulting terminal-tube membership and sampled physical constraints; physical miss distance is reported separately. There is no invented author capture-distance threshold. The guard is ample only if each measured episode actually terminates before it.

8. **Added deadlines.** The original physical sample period is 11.7 seconds. Computational budgets of 50/100 ms are added stress tests, not orbital sampling periods and not the original author's requirement. Every timing includes the shared solve path and the additional screening work; hardware and execution conditions must accompany the results.

The paper's Fig. 5 paragraph also appears to swap the two method names when quoting median distances: its prose medians conflict with the immediately following min/max sentence and the reported example. This reproduction does not use that ambiguous median pair as a numerical acceptance target.

## Frozen artifacts and validation

`python -m experiments.atcs_orbital.design` regenerates only the fixed model, cases and disturbances. `inputs/model.npz` stores the exact matrices used on every machine, avoiding platform-dependent reconstruction of `K` during timed runs. `inputs/disturbances.npz` stores all normalized disturbances. `inputs/design.json` records the full parameter choices, source links and hashes. The normalized arrays, rather than guessed physical orbit constants, define the experiment.

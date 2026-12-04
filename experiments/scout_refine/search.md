# Interpolated dual witnesses for Scout approach

For a fixed horizon, relax the dynamics equalities with an arbitrary real sequence of multipliers. The minimization of the resulting Lagrangian separates over the physical wheel-speed, motor-target and acceleration boxes and over the free, quadratically penalized position and yaw. Its value lower-bounds that horizon's optimal cost at the measured state. The paper gives the bound in its section on dual transfer.

**Offline preparation.** Solve the 58 candidate QPs at each of 80 synthetic combinations of longitudinal distance, relative yaw and common initial wheel speed. Keep only each candidate's equality multipliers in float32. Five distances span 0.65–1.85 m, four yaw magnitudes span 0–0.60 rad and four wheel speeds span 0–0.75 m/s. The packaged array occupies 3,037,639 bytes. It requires 4,640 offline QP solves per fixed model. Regenerate it from the repository root with the pinned solver stack.

```sh
python -m experiments.scout_refine.duals --out /tmp/scout_dual_bank.npz
```

**Online search.** For each horizon interpolate its eight neighboring multiplier sequences and reflect the yaw and wheel components for negative approach yaw. At coordinates beyond the grid, use the limiting cell face. Evaluate the box Lagrangian for the current full measured state and each actual interpolant. The downward allowances account for coefficient products, each scalar minimum and the horizon sum. Every finite multiplier is valid for an equality constraint, including after interpolation or rounding to float32. Thus interpolation accuracy affects how many candidates remain. Solve the candidate with the lowest surviving floor first. The common feasible recovery produces the incumbent and its original wheel-target queue. The existing guarded comparison retains possible ties, and the existing solved-candidate dual transfer can further tighten the remaining floors.

The bank is eligible for the recorded fixed QP model with longitudinal error at most −0.5 m and absolute yaw error at most 0.8 rad. These thresholds select the inexpensive online procedure. Only verified lower bounds and the feasible incumbent authorize omission of a horizon. Other observed states and model keys use the existing screened search. No earlier request supplies a trajectory or warm start.

**Fixed-input evidence.** The comparison uses the previous capture-only 50 ms episodes on 32 starts. Each contributes the actual QP state at releases 0 through 5 and at releases 15 and 35 as later controls. Both solvers run in both within-input orders after warmup. The reported latency percentiles are taken across the per-input median of those two timings. Selected horizons, objectives and every wheel command match bit for bit on all 256 inputs. The separate closed-loop experiment measures the changes in requested state induced by new command delivery times. [Recorded paired results](fixed_data/summary.csv)

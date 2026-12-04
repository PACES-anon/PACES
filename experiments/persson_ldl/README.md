# Certified stopping with the Persson recursive LDL solver

Both the full scan and PACES solve exactly the same constrained trajectory problems with Linnea Persson's public fork of OSQP. Each request starts at the first admissible horizon. The solver factors the initial KKT matrix, updates the factorization after each one-step horizon increase and solves the new problem with the authors' ADMM implementation. We run a full sweep, a sweep with the PACES prefix certificate, and a sweep that also takes the minimum actuator- or wheel-dual bound over the remaining suffix. All three sweeps continue through adjacent horizons in increasing order. Consequently, all reported savings are unvisited horizons beyond the certified stop, which preserves the recursive factor update. The stronger bound can cost time even when it removes candidates. The benchmark measures the complete call, including factorization, bound evaluation, solution recovery and physical queue construction. The appendix figure counts candidate solves once per input and plots median and P95 over the per-input median times from four counterbalanced repetitions. [Prespecified protocol](protocol.md) · [Common physical models and certificates](problem.py)

## Authors' implementation

Persson, Hansson and Wahlberg describe a recursive optimizer for variable-horizon MPC and report outdoor flight experiments. We use the first author's public recursive-LDL source and the increasing-horizon interface demonstrated in the companion example. That example cites earlier work and chooses terminal penalties and constraints to make a local search valid. Here the two robot objectives are fixed to our archived experiments. Ascending exhaustive and certified searches share the authors' factorization. The native bridge calls the factor updates directly. All arms target absolute and relative accuracy of 1e-6 in the original units, use a cap of 100,000 ADMM iterations per candidate, and warm-start each successive horizon from the previous trajectory, appending zero control and its propagated state. Fixed ADMM penalty parameters are 0.1 on the rotor QPs and 10 on Scout. Both use the same proximal coefficient of 0.001 and test termination every 25 iterations. The rotor uses physical coordinates. The Scout adapter uses the same diagonal change of units in every method and tightens native tolerances to satisfy the original accuracy target. Automatic OSQP scaling, polishing and adaptive penalty updates are disabled. Every method on a given platform uses the same settings. The original example tolerance is 1e-3. [Paper in *European Journal of Control*](https://doi.org/10.1016/j.ejcon.2023.100900) · [Pinned solver source](https://github.com/laperss/osqp-recursive-ldl/tree/5b2f9bc612be2f923bdd34f32a002d0586820fbd) · [Authors' usage example](https://github.com/laperss/vh-mpc-example/tree/50a3b2202fd8d90ad0aef694766d794d128d5d5b)

The build fetches the Apache-licensed solver and its pinned QDLDL submodule, retains the original license and notices, and records the compiler, binary and source hashes. A small patch initializes a cleanup pointer, writes the CSC column terminator inside its allocated array and propagates a recursive update error. The factorization arithmetic on successful updates is shared by all three policies. [Source patch](native/upstream.py) · [Native bridge](native/bridge.cpp) · [Original license](https://github.com/laperss/osqp-recursive-ldl/blob/5b2f9bc612be2f923bdd34f32a002d0586820fbd/LICENSE)

## Measured results

QP counts sum one sweep per input. P50 and P95 use the complete planning time in milliseconds. All 62,436 native candidate calls across the four timed repetitions returned the accurate solve status.

| Platform | Stopping policy | QPs | QPs saved | P50 (ms) | P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| Quadrotor | Full scan | 2,640 | — | 154.84 | 1,130.16 |
| Quadrotor | PACES prefix | 2,243 | 397 (15.04%) | 154.21 | 1,150.24 |
| Quadrotor | PACES with actuator bounds | 2,167 | 473 (17.92%) | 173.10 | 1,089.42 |
| Scout Mini | Full scan | 3,828 | — | 400.82 | 1,613.81 |
| Scout Mini | PACES prefix | 2,667 | 1,161 (30.33%) | 356.43 | 1,602.75 |
| Scout Mini | PACES with wheel-dual bounds | 2,064 | 1,764 (46.08%) | 352.49 | 1,366.93 |

On Scout, wheel-dual bounds saved 246.88 ms of P95 latency (15.30%), and 54/66 inputs had faster median times. Resampling the 33 physical starts in their original strata gave a descriptive 95% interval of −8.66 to 447.84 ms for P95 savings. The candidate counts fell from 2,784 to 1,878 on the docking inputs and from 1,044 to 186 on the moving inputs.

On the rotor, the prefix raised P95 by 20.08 ms. Actuator bounds reduced P95 by 40.74 ms (3.60%) and increased P50 by 18.26 ms. The corresponding P95 sensitivity interval was −39.14 to 138.66 ms. All 473 saved candidates came from mild starts. At the demanding starts, all three methods solved every horizon. The two inputs on either side of the P95 interpolation point in each policy still solved all 55 candidates. Thus the small P95 shift on the rotor includes timing variability at equal candidate work. [Grouped and paired results](data/paired.csv) · [Timing and candidate counts](data/summary.csv) · [Descriptive intervals](data/p95_sensitivity.csv) · [Supplementary figure](../../presentation/supplementary/persson_ldl.pdf)

Across all 912 early-stop versus complete-scan comparisons, the selected horizons, recovered objectives, raw controls and entire physical command queues matched exactly. The maximum discrepancy from re-integrating physical queues was 1.71e-13 in objective units. All 36,148 suffix comparisons with native recovered costs passed. The tighter independent Clarabel sweep picked the same 114 horizons. Between solvers, the largest discrepancies in the winning recovered objective were 1.96e-5 for the rotor and 3.58e-5 for Scout. Maximum differences in dispatched commands were 1.22e-4 N per motor and 6.59e-6 m/s per wheel. These cross-solver differences reflect numerical optimization and recovery at different tolerances. [Matched-backend audit](data/audit.json) · [Independent solver comparisons](data/independent_summary.csv)

## Reproduction

The root Makefile provides `make persson PYTHON=python` for fresh timings and `make persson-check PYTHON=python` for the archived comparison and a regenerated independent reference.

From the repository root, install the pinned Python dependencies, and provide a C and C++ compiler plus Git. The build writes its checkout and shared library under `build/persson_ldl`. The measurement command expects a new output directory. For an existing independent checkout of the pinned fork and submodule, the build command also accepts `--source PATH`.

```sh
python -m pip install -r requirements_reviewer.txt -r requirements_experiments.txt
python -m experiments.persson_ldl.native.build
python -m experiments.persson_ldl.bench measure --out rerun/persson_ldl
python -m experiments.persson_ldl.figure --data rerun/persson_ldl --out rerun/persson_ldl/results.pdf
```

The archived comparison can be verified without remeasuring wall time. The independent Clarabel sweep uses its own sparse state/input transcription and interior-point optimizer with 1e-10 absolute and relative tolerances. Both solvers' controls then go through the same physical recovery, dynamics and cost calculation. The cross-solver check compares all visited costs, the earliest minimizing horizon and every component of its physical command queue. The reference stores the second-best nominal horizon gap for each input so ambiguous numerical results can be inspected. Its costs are numerical feasible objectives.

```sh
python -m experiments.persson_ldl.bench verify --data experiments/persson_ldl/data --out build/persson_measurement_check
python -m experiments.persson_ldl.independent generate --out build/persson_clarabel
python -m experiments.persson_ldl.independent check-reference --published experiments/persson_ldl/reference --regenerated build/persson_clarabel --out build/persson_reference_check
python -m experiments.persson_ldl.independent compare --data experiments/persson_ldl/data --reference build/persson_clarabel --out build/persson_comparison
```

The study reuses 48 rotor state/price pairs and 66 Scout state/acceleration pairs. These are fixed planning inputs. For Scout, the reported command error is a wheel target speed in m/s. For the quadrotor, it is individual motor thrust in newtons. The published independent sweep recovered all 6,468 horizon costs, including the effect of the time price. Both certificates were checked on all 12,708 remaining suffixes across these cases. [Independent reference checks](reference/reference.json) · [Per-input lower-bound audit](reference/reference_bounds.csv) · [P95 sensitivity across starting states](p95_analysis.md)

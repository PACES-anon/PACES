# Original orbital rendezvous example: ATCS with and without PACES

This experiment reconstructs Section 4.2 and Algorithm 1 of [Quartullo et al., Automatica 179 (2025), 112465](https://doi.org/10.1016/j.automatica.2025.112465). Both searches solve the same normalized Hill–Clohessy–Wiltshire dynamics, moving visibility cone, tube tightening, one-norm objective and adaptive terminal set using single-thread HiGHS. PACES changes only horizon screening. There is no terminal-rule restart, controller retuning, or distinct plant for the two methods.

The original numerical parameters are available, but the feedback matrix, initial docking-port phase, random streams and author software are not supplied in the article. This is an equation-level reconstruction, not an execution of the authors' implementation or a reproduction of their unpublished Monte Carlo inputs. [Source audit and reconstruction choices](source.md) · [Frozen parameters and hashes](inputs/design.json)

## Recorded result

The measured source was frozen at commit `5ec1fe5` before the campaign. On `soar` (Threadripper PRO 7965WX), both methods ran sequentially on logical CPU 23 with single-thread HiGHS/BLAS. No current allocation file was supplied: the archive records pinned, unverified/shared timing, not enforced exclusivity. The sibling CPU 47 was over 99.95% idle during measured runs. Two timing orders reuse the same twelve streams; they are not additional independent starting states.

| Delivery convention | P95, ATCS → ATCS + PACES | Effective delivery, both | Maneuver completion, both | Strict success, both |
| --- | ---: | ---: | ---: | ---: |
| Immediate, original sampling | 300.05 → 272.37 ms | 121/121 | 12/12 | 10/12 |
| Cold start, 50 ms, primary order | 406.85 → 359.56 ms | 0/36 | 0/12 | 0/12 |
| Cold start, 100 ms, primary order | 407.86 → 361.02 ms | 0/36 | 0/12 | 0/12 |

Reverse-order cold-start P95 is 411.17 → 365.00 ms at 50 ms and 407.94 → 364.76 ms at 100 ms, again without a delivered plan. P95 includes **every submitted request**, including resource-limit returns; immediate delivery ignores the measured compute time only for plant propagation.

In the original synchronous model, candidate LPs decrease from 2,005 to 1,281 (36.1%). Both searches produce identical trajectories, with median terminal miss 6.44 cm. Both stricter failures occur only at the terminal sample: cases 06 and 10 exceed a cone plane by 1.81 and 0.92 cm. The published Eq. (9) imposes the cone at intermediate stages, not at the terminal set, so these are additional terminal-geometry failures under our declared metric.

In every cold-start episode, feasible plans at the first two releases miss their deadlines. No commands are installed; at 23.4 s the search reaches its preview guard. An independent halfspace certificate proves all horizons infeasible at each of the twelve resulting distinct inputs: horizon one cannot reach the terminal equality, and every longer horizon violates the same first-step tightened cone. The raw solver status remains `search_limit`; the analytical diagnosis is separate. Zero recorded constraint violations before this early stop do not demonstrate a safe or successful maneuver.

The complete audit checks **530 recorded requests / 134 distinct inputs**, with no mismatches: all 434 feasible recorded returns preserve branch, horizon, cost and every three-axis control element; 96 records share the search-limit status. Over distinct inputs, candidate counts are 3,239 (ATCS), 2,418 (PACES), and 3,643 (untimed exhaustive oracle). Same-host physical replay is exact; macOS replay errors are below `9e-16` normalized. These data establish solution preservation and a modest speedup on this reconstruction. They do not establish 50/100 ms feasibility or general superiority to ATCS.

[Summary](data/summary.csv) · [Figure](data/orbital_rendezvous.pdf) · [Same-input audit](data/audit/audit_summary.json) · [Failure certificates](data/diagnosis.json) · [Bound derivation](bounds.md)

## What the two experiments measure

1. **Original sampling convention.** The nominal period is 11.7 seconds. All returned commands are installed immediately, and the frozen bounded disturbance is added once per original sample. This checks the reconstructed ATCS without computation-induced changes to its plant.
2. **Added computational deadlines.** Actual measured computation time determines when commands are installed, on a 5 ms dispatch grid, with 50 or 100 ms budgets. The 11.7-second physical period is retained. During computation the previous unexpired plan and its tube feedback continue; when no queue exists the command is zero. Late plans are discarded. These are implementation experiments beyond the synchronous theorem in the source paper.

Twelve independently seeded disturbance streams use the **same published initial state**. They are not twelve independently sampled initial states. The target trajectory, disturbance stream, prediction model, search backend and tolerances are shared by each paired run. The two deadline methods are interleaved and repeated in reverse order. Cold start means an empty command queue, not an uninitialized solver. Fixed-template setup (about 0.9 s per method) and one first-input warmup precede the campaign without installing a plan. Startup costs are reported separately; per-request timing includes observation, forecast, certificate, LP search, full nominal command queue and common validation.

A completed maneuver applies the plan with horizon one. We separately report terminal position/velocity error, terminal tube membership and sampled constraint violations. The primary success metric requires completion, terminal membership and no sampled state or requested-input violations. This binary metric is our declared evaluation rule; the original paper reports final distance, without a binary capture threshold.

Every submitted input is audited with the identical observation, reference and accepted ATCS history. The audit compares feasibility, branch, minimizing horizon, objective and **every element of the entire three-axis nominal acceleration sequence**, including plans later discarded by a deadline. Equal solutions on equal inputs do not imply equal executed trajectories when actual delivery times differ.

## Reproduction

Use the repository Python dependencies. Run timing serially, with single-thread BLAS; the shell commands below are exposed as Makefile targets. Fresh timing results depend on the processor and load. Replaying recorded delivery times verifies physics and metrics but is not a new latency measurement.

```sh
make orbital-check PYTHON=python3.13
make orbital PYTHON=python3.13 ORBITAL_OUT=rerun/orbital
```

On Linux, add `ORBITAL_CPU=23` to the timing command to pin it to one core. The measurement protocol records affinity, CPU information and allocation evidence; without an independently supplied allocation file, timing is labelled pinned/unverified rather than scheduler-enforced exclusive.

The numerical horizon storage is a preview capacity, not an assumed optimum. Each returned equality-branch optimum must exclude all larger horizons using a feasible objective and the nonnegative time-cost lower bound. A later equality search can instead prove that no candidate meets the ATCS decrease threshold, which certifies switching to C2. Exhausting the preview without such a certificate is reported as a search-capacity failure, not as infeasibility. C2 uses the original finite bound of the previous accepted horizon minus one.

`make orbital-check` runs the twelve numerical/model/dispatch tests, replays all 120 episodes, repeats the full same-input oracle, regenerates the table and plots, and compares the archived summaries and analytical failure certificates. `make orbital` creates fresh `immediate/`, `measured/`, and `audit/` folders under `ORBITAL_OUT`; use an empty destination. Its deadline campaign includes all 96 episodes even when they fail. The code never substitutes archived latency for a fresh measurement.

The implementation is limited by repeated LP construction/solves in the long equality search. A future improvement should first reduce the initial 272 ms screened solve or explicitly evaluate pre-maneuver initialization as a separate protocol. Preloading a plan would change the cold-start experiment and is not part of the reported results.

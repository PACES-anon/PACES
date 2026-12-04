# Canonical score oracles on recorded inputs

This analysis addresses the requested oracle comparison using existing archives. It runs no solver, physics simulation, or remote job. It compares **canonical planning scores on the same numerical input**, not the closed-loop execution cost that a different horizon policy would induce.

## Definitions

For each recorded request `i`, `q_i(T)` is the score used by that experiment's canonical Full scan. The candidate domain and time-price coefficient are unchanged within a request. Earliest horizon breaks ties.

- **Per-request oracle:** `D = sum_i min_T q_i(T)`.
- **Hindsight single horizon:** `S = sum_e min_T sum_{i in episode e} q_i(T)`. Each recorded episode gets one fixed horizon chosen after seeing its frozen input sequence.
- **Development fixed horizon:** `F = sum_i q_i(N_dev)`, with `N_dev = 30` for hover and `10` for Scout.
- **PACES:** `P = sum_i q_i(T_PACES,i)`.

The archives independently verify `P = D <= S <= F`. Consequently, `P - S` can be negative: adapting the horizon at each request can outperform the best *single* horizon on the recorded sequence. It would be incorrect to assert that PACES necessarily has zero gap against both oracle definitions.

Each percentage is `100 * (A - B) / B`, where `B` is the stated comparator. These are ratios of aggregate score differences, not means of per-episode percentages. Receding-horizon objectives overlap in time; their sum is a fixed-input diagnostic, not an accumulated physical task cost, a closed-loop bound, or a regret guarantee for an independently evolved controller.

## Score fields and populations

| Archive | Score used for the oracle | Kept separate |
| --- | --- | --- |
| Hover strict audit | `search_trace[0].solved[].verified_cost_upper`, the canonical feasible upper score for each affine-QP candidate | Native candidate `J`, selected `local_QP_J`, and the final post-SQP-refinement return `J` are different fields. No all-horizon post-SQP curve is inferred. |
| Scout measured task-value proof | `full_candidate_costs[T]`, the guarded recovered candidate `J` | This historical guarded score is not an outward-interval certificate and is not the exact global nonlinear optimum `J*`. |

**Hover:** 144 registered records, 120 unique input hashes, from 48 start–disturbance cases (24 physical starts). The source is the archived PACES immediate-controller input flow at cycles 0, 7, and 19. Each Full scan covers the seven horizons `{30,35,40,45,50,55,60}`. All six replay passes are checked, but each registered record is scored once. The shared nominal/gust initial states remain separate registered case slots; the 120 unique hashes are disclosed rather than presented as 144 independent numerical inputs. The three archived releases do not represent every release of a complete flight.

**Scout:** 22,892 dispatched request records from 576 measured episodes, with every candidate horizon `3..60` archived. The 148 busy release slots have no numerical input or score curve and are counted separately, never imputed as zero. The twelve source streams are kept separate: three actual controllers (`full`, `paces`, `fixed`) × two measurement orders (`primary`, `reverse`) × two deadlines (50 and 100 ms), each containing 48 held-out starts. Each episode schedules 40 releases at 200 ms intervals; 50/100 ms denotes the installation deadline, not the release period. All comparisons within a row reuse that row's actual recorded input stream. No rows from different controllers or measurement orders are pooled.

## Results and interpretation

The generated supplement table selects hover and the four Scout **Full-source** streams. The complete JSON/CSV exports include all twelve Scout streams, so this selection does not hide the dependence on the source trajectory.

| Recorded source stream | Scored requests | Fixed − request oracle | Fixed − hindsight single | PACES − request oracle | PACES − hindsight single |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hover PACES immediate, 3 sampled releases | 144 | +6.296% | +3.093% | 0.000% | −3.014% |
| Scout Full, primary, 50 ms | 1,880 | +29.296% | +29.160% | 0.000% | −0.105% |
| Scout Full, primary, 100 ms | 1,885 | +29.388% | +29.251% | 0.000% | −0.106% |
| Scout Full, reverse, 50 ms | 1,886 | +29.337% | +29.201% | 0.000% | −0.105% |
| Scout Full, reverse, 100 ms | 1,881 | +29.369% | +29.234% | 0.000% | −0.104% |

Hover's episode-wise hindsight horizon is 35 in 44 cases and 40 in 4 cases. Its aggregate `D`, `S`, and `F` are respectively 25,437.310278626646, 26,227.686299935544, and 27,038.85704290029.

The Scout Full-source flow largely remains near its starting region because Full misses the measured installation deadlines. Its roughly 29% fixed-score gap must **not** be interpreted as a 29% execution-cost benefit, or generalized to the input flows produced by the other controllers. The differing results in the other eight source streams are retained in `oracle_groups.csv`. Neither zero canonical-score gap nor an adaptive advantage against a single-horizon oracle makes certification cost-free: latency and certification work remain separately measured quantities.

## What is checked

`oracle.py` verifies the archive checksum chains and census before computing a score:

- Hover completion → summary → registration/input and six pair archives; all seven candidate records, score fields, finite complete four-motor candidate sequences, and exact repeated candidate/output equality across the six passes.
- Hover Full, previous PACES, and current PACES selected horizon, post-refinement objective, raw controls, and entire returned control queue; every PACES-visited candidate is equal to its Full counterpart.
- Scout summary/protocol/proof lineage, the 576 proof-file hashes, recorded episode hashes, existing physics-replay equality, source method/measurement order/deadline/start identity, and each request's frozen state/model key.
- Scout all 58 candidate scores, their canonical winner, exact Full/PACES horizon/objective/entire returned queue, fixed/reference horizon/objective/entire queue, and the actual source controller's return against its recorded plan.

Scout proofs do **not** archive every unselected candidate's control queue. This analysis verifies every candidate score and the selected/fixed queues; it does not claim an independent reconstruction of those missing unselected queues or rerun the historical physics proof.

The generated `sources_sha256` manifest records the exact source paths and SHA-256 hashes. Inputs are under:

- `experiments/gc_lifetime_confirmation/rental/audit/`
- `experiments/fixed_nmpc/data/selection.json`
- `experiments/task_value_measured/data/{summary.json,raw/,proof/}`
- `experiments/scout_fixed_mpc/{inputs.json,registration.json}`
- `experiments/task_value/data/guard_selection/{selection.json,development.jsonl.gz,validation.jsonl.gz}`

## What remains unavailable from these archives

The Scout development archive covers all 58 fixed horizons on 24 development starts (1,392 trajectories). Its held-out immediate validation archive covers only horizons 10 and 12 on 48 starts (96 trajectories). The script records this census as `scout_closed_loop_task_grid_coverage`.

Thus a development-set task oracle could be computed, but it would be an in-sample result. A held-out, all-horizon **closed-loop task-cost oracle** is not present. It would require independently evolving the missing fixed-horizon controllers on the same held-out starts/disturbances and declaring the latency/installation protocol in advance. It cannot be synthesized by summing candidate planning scores or reusing another controller's future states. Likewise, hover's archived all-candidate affine-QP scores do not provide all-candidate post-SQP trajectories.

## Reproduce

From the repository root, using Python 3.10 or newer (standard library only):

```sh
python -B -m experiments.paper_followup_20261122.oracle
python -B -m experiments.paper_followup_20261122.oracle --check
```

The first command regenerates only the analysis exports below. `--check` recomputes the complete archive analysis and fails if any saved export or bound source checksum differs. It does not write outputs or mutate archived logs. `--root PATH` can point at another checkout containing the same source archives.

| Output | Contents |
| --- | --- |
| `data/oracle_summary.json` | Definitions, population counts, source hashes, limitations, 13 stream-level rows, task-grid coverage. |
| `data/oracle_groups.csv` | One hover stream and twelve separate Scout streams with absolute and normalized differences. |
| `data/oracle_episodes.csv` | 624 source episodes with their hindsight fixed horizon and score totals. |
| `data/oracle_episode_candidate_scores.csv` | Per-episode cumulative score for every candidate; independently sufficient to recompute the hindsight single-horizon and development-fixed totals. |
| `data/oracle_requests.csv` | 23,036 request records, selected/fixed/oracle scores, provenance and score/complete-queue hashes. All-candidate scores remain in the checksum-bound original proof archives. |
| `data/oracle_table.tex` | A supplement-ready table via `\input`, requiring `booktabs`; no main-paper files are edited by this script. |

No confidence interval or independent-start/generalization claim is made from these deterministic, overlapping fixed-input score sums.

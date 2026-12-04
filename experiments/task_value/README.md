# When does selecting the horizon help the robot?

The quadrotor and Scout studies answer two questions. A frozen-input comparison checks whether PACES can save solves while returning the exhaustive search's horizon, objective and full control sequence. A closed-loop comparison with a development-selected fixed horizon measures whether choosing the horizon helps the physical task. Different service times can change subsequent observations.

## Results for the Letter

| Simulator and condition | Variable versus fixed horizon | Interpretation |
| --- | --- | --- |
| Quadrotor hover, measured delivery, 50/100 ms | PACES and fixed SQP at N=30 each captured 48/48 flights in all 12 host/order/budget groups. Fixed SQP had lower pooled P95 and lower executed cost. The paired cost increase for PACES was 0.73–0.79% on the Gold 6430, 0.47–0.49% on the Platinum 8358 and 0.08–0.09% on the Threadripper PRO 7965WX. | Faster selection relative to exhaustive search did not yield a task advantage over fixed SQP on these hover cases. |
| Scout docking, measured delivery, 50/100 ms | With development-selected fixed N=10, PACES and fixed each delivered all 7,680 plans on time and docked in 47 or 48 of 48 starts per group. Full never delivered a timely plan or docked. | The mean PACES settling time was lower in three groups. Every group-specific paired 95% interval included zero. |
| Scout docking, immediate installation, fixed horizon reselected on the guarded executor | All three methods docked 48/48. Full and PACES followed identical trajectories. PACES settled in 4.109 s versus 4.368 s for fixed N=10. The reduction was 5.92% (95% interval 4.83–6.94%). | Equal installation time isolates the horizon choice. The executed-cost difference was −0.070% (−0.290% to +0.140%). |

The hover data cover 24 starts under nominal and gust conditions on the Xeon Gold 6430, Xeon Platinum 8358 and AMD Threadripper PRO 7965WX. Each host has its own primary and reversed measurement orders. The five candidate fixed horizons were evaluated on 16 development episodes each. On the 144 frozen inputs per host, PACES and full scan matched in all 864 comparisons. They required 876 and 6,048 candidate QPs, respectively. Table II reports the primary run order for each processor. Fig. 4(a) separates first and later requests at 50 ms. The combined record contains both run orders and the frozen-input timings. [Gold 6430 campaign](../gc_lifetime_confirmation/README.md) · [Platinum 8358 campaign](../rental_hover_repeat/README.md) · [Threadripper PRO 7965WX campaign and reproduction](../rental_hover_repeat/workstation/README.md) · [Measured results](data/recorded_groups.json)

### Scout settling with measured planner delivery

Each group has 48 paired starts. Values are mean seconds until the robot meets the registered docking and stop conditions. A failed episode contributes 8 s. The interval is for the paired mean difference in seconds. Negative differences favor PACES.

| Run order | Deadline | Full | PACES | Fixed N=10 | PACES minus fixed, s (95% interval) | Change relative to fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 50 ms | 8.000 | 4.478 | 4.547 | −0.069 (−0.214, +0.089) | −1.52% |
| Primary | 100 ms | 8.000 | 4.526 | 4.683 | −0.157 (−0.393, +0.079) | −3.36% |
| Reverse | 50 ms | 8.000 | 4.545 | 4.690 | −0.145 (−0.356, +0.069) | −3.09% |
| Reverse | 100 ms | 8.000 | 4.651 | 4.637 | +0.014 (−0.236, +0.287) | +0.31% |

All four groups used one logical CPU on the rented Xeon Platinum 8358. Physical-host exclusivity was unverified. PACES had 0.64–3.93% higher mean eight-second execution cost than fixed MPC. Full, PACES and fixed MPC had zero sampled wheel-speed violations. The respective counts of ticks with a motor-acceleration excursion were 1,334, 994 and 1,187. [Rental run and verification](../task_value_measured/README.md) · [Complete results by deadline and order](../task_value_measured/data/summary.json)

The same-input replay covered all 22,892 dispatched requests. Full and PACES agreed on the horizon, objective and every entry of the wheel-reference queue. Their chosen horizon differed from N=10 on 20,723 inputs. The 148 remaining release slots found Full still busy. The physical replay checked applied four-wheel commands and state trajectories at all 2,304,000 MuJoCo ticks across the 576 episodes. [Numerical and physical replay evidence](../task_value_measured/data/summary.json)

The earlier measured campaign on shared `soar` used N=12, the choice from the earlier executor. PACES and fixed docked on all 48 starts per group and PACES had 4.74–6.63% shorter mean settling. Across immediate and measured phases in that archive, Full and PACES agreed on 28,782 audited request returns. [Historical guarded Scout comparison](../scout_execution_guard/README.md)

## Fixed-horizon selection and validation

The original Scout executor selected N=12. We repeated the same development procedure after introducing the common guarded executor. Both searches covered every integer horizon from 3 through 60 on the same 24 development starts. Selection first maximizes successes, then minimizes mean capped settling time, then mean executed cost, and finally picks the smaller horizon. A failed task counts as eight seconds when computing mean settling. All 58 horizons succeeded on all 24 starts under the guarded executor. N=10 won on settling time (4.317 s versus 4.399 s for N=12). [Frozen protocol](guard_protocol.json) · [Original development frontier](../scout_fixed_mpc/data/selection.json) · [Guarded development frontier](data/guard_selection/selection.json)

After selection, we ran fixed N=10 and N=12 on the 48 retained validation starts and paired each record with the archived immediate Full/PACES result on that start. Every N=12 development and validation run matched the archived physics trajectory, actual motor commands, and the sequence of observations, selected objectives, horizons and full returned queues. All three immediate controller arms had zero sampled wheel speed or acceleration violations. PACES settled sooner than N=10 on 45 of 48 starts. The near/far mean settling reductions were 6.55% and 5.43%. The near/far cost changes were −1.97% and +0.15%. These are repeated validation starts across a frozen set of distances, turn directions and initial speeds. [Validation outcomes](data/guard_selection/result.json)

The [immediate-installation comparison](data/guard_selection/result.json) isolates horizon selection. The earlier measured-delay campaign retained N=12 throughout. The [rental retest](../task_value_measured/README.md) uses the guarded development choice, N=10. Its planners release a request every 200 ms. The 50 and 100 ms conditions specify how long a plan can take to arrive. The scheduler charges the measured service for reference construction and planning, gives the wheel governor priority every 2 ms, and discards late plans. Request P95 measures planning and reference service on each method's own closed-loop inputs. The simulated time to install a plan is recorded separately.

All settling comparisons count a failed run as eight seconds. Changes in settling and full eight-second task cost use the fixed controller's mean on the same starts as the denominator. Exploratory 95% intervals use 2,000 paired bootstrap draws of whole starts within the twelve design strata (four starts per stratum), seed 20261119. Each order and deadline has its own interval.

## Check the archives

Run from the repository root. The two checks need Python and NumPy and run without a simulator. The first checks the paper rows against the archived measurements for all three hover processors and the Scout docking campaign. The second independently reconstructs the original and guarded development rankings, verifies the linked source and result hashes, compares fresh N=12 controls against the original N=12 archives, and recomputes the new N=10 task effects and their paired intervals.

```sh
python -B -m experiments.task_value.report --check
python -B -m experiments.task_value.verify_guard_selection
```

The archived records include the per-start [development results](data/guard_selection/development.jsonl.gz), [validation results](data/guard_selection/validation.jsonl.gz), [runtime environment](data/guard_selection/environment.json) and [final report and checksums](data/guard_selection/result.json). Each compact episode includes the full physics and applied-command trace hashes and a digest over all 40 planning returns. The full historical immediate reference trajectories are in the [guarded Scout archive](../scout_execution_guard/data/immediate). The measured closed-loop table can also be rebuilt separately. [LaTeX rows](data/measured_rows.tex)

## Rerun the Scout selection in MuJoCo

Use the pinned Linux numerical environment for exact cross-run trace checks. The archived producer ran on shared `soar` with eight low-priority workers, single-threaded numerical libraries, and 573 s elapsed for the complete job. The runtime is recorded only as execution provenance. The runner checks the original solver, plant and guard registration before accepting results. Choose a fresh output directory. [Scout model preparation](../scout_mujoco/README.md) · [Guarded selection runner](guard_selection.py)

```sh
python -m pip install -r requirements_experiments.txt mujoco==3.10.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B experiments/scout_mujoco/model/prepare.py --source build/scout_source --out build/scout_plant
python -B -m experiments.task_value.guard_selection --model build/scout_plant --workers 4 --out rerun/scout-guard-selection
python -B -m experiments.task_value.verify_guard_selection --data rerun/scout-guard-selection
```

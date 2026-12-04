# Fixed-horizon NMPC: primary sources and implementation boundary

Research checked on 2026-11-12, before the new validation measurements.
This experiment adapts a published NMPC architecture to the existing hover
capture task. It does **not** reproduce an author's complete quadrotor controller,
airframe, training data, tuning, or flight results.

## Published controller architecture

**Torrente, Kaufmann, Foehn and Scaramuzza, “Data-Driven MPC for Quadrotors,”
IEEE Robotics and Automation Letters, 2021.**
[Author paper](https://rpg.ifi.uzh.ch/docs/RAL21_Torrente.pdf),
[author repository](https://github.com/uzh-rpg/data_driven_mpc).

Actually read: Sec. III-B, equations (1)–(3); Sec. III-D, equations (9)–(10);
and the public `Quad3DOptimizer` constructor, model construction and solver
configuration in
[quad_3d_optimizer.py](https://github.com/uzh-rpg/data_driven_mpc/blob/master/ros_gp_mpc/src/quad_mpc/quad_3d_optimizer.py).
The paper models individual rotor thrusts, quaternion rigid-body dynamics,
RK4 integration, quadratic tracking penalties and actuator bounds. Its MPC uses
multiple shooting and SQP real-time iteration through acados and CasADi. The
public nominal implementation selects Gauss–Newton, full-condensing HPIPM and
SQP-RTI; default horizon arguments are 20 nodes and 1 s. Its terminal penalty
is disabled by default unless explicitly requested.

Design consequence: include a genuine nonlinear, hard-motor-bound SQP-RTI
controller as an external controller comparison. Retain this project's physical
model, state coordinates, objective and terminal penalty rather than copying the
author defaults. The model adaptation, absence of Gaussian-process corrections,
and different discretization must be explicit. Cite the publication for the
architecture, not as evidence that this experiment reproduces its reported
performance.

**Sun, Romero, Foehn, Kaufmann and Scaramuzza, “A Comparative Study of Nonlinear
MPC and Differential-Flatness-Based Control for Quadrotor Agile Flight,”
IEEE Transactions on Robotics, 2022.**
[Author project description](https://rpg.ifi.uzh.ch/research_drone_racing.html),
[author manuscript](https://rpg.ifi.uzh.ch/docs/Arxiv21_MPC_Sun.pdf).

Actually read for this design: the author's project abstract describing the
comparison axes and the separate inner-loop/drag-model studies. A complete
configuration extraction from this manuscript was not completed; no horizon,
weight, hardware or latency setting in this experiment is attributed to it.
Its methodological relevance is to distinguish predictor/controller differences
from optimizer speed. Accordingly, only the two affine arms are a horizon
ablation; comparing affine PACES against nonlinear NMPC changes the predictor
and numerical solver together.

## acados source and APIs actually checked

The implementation pins acados commit
`503364817c872d474ab5bed219c26760ac267769` (release `v0.6.0`) in `bootstrap.py`.
Online documentation is supporting material; the pinned code determines behavior.

| Inspected primary location | Checked API or example | Consequence for this experiment |
| --- | --- | --- |
| [Official discrete-dynamics example](https://github.com/acados/acados/blob/main/examples/acados_python/generic_dyn_disc/main.py) and [model documentation](https://docs.acados.org/python_interface/index.html#acados_template.acados_model.AcadosModel.disc_dyn_expr) | `disc_dyn_expr`, `integrator_type='DISCRETE'` | Supply the existing 50 ms Euler map directly. |
| [Pinned options source](https://github.com/acados/acados/blob/503364817c872d474ab5bed219c26760ac267769/interfaces/acados_template/acados_template/acados_ocp_options.py) | `cost_scaling`, default `[time_steps, 1]` | Explicit all-ones scaling preserves our discrete-sum objective. |
| Same pinned options source | `qp_solver_warm_start`, `nlp_solver_warm_start_first_qp` | QP warm starts and shifted nonlinear trajectory guesses are distinct; record both settings. |
| [Official closed-loop example](https://github.com/acados/acados/blob/main/examples/acados_python/getting_started/minimal_example_closed_loop.py) | `lbu`, `ubu`, `idxbu`, Gauss–Newton, `solve_for_x0`, `time_tot` | Use explicit motor boxes, but retain our end-to-end wall timer and delayed executor. |
| [Official RTI/AS-RTI example](https://github.com/acados/acados/blob/main/examples/acados_python/pendulum_on_cart/as_rti/as_rti_closed_loop_example.py) | Preparation/feedback phases; SQP and RTI comparisons | Main RTI arm includes both phases in each request. |
| [Pinned solver source](https://github.com/acados/acados/blob/503364817c872d474ab5bed219c26760ac267769/interfaces/acados_template/acados_template/acados_ocp_solver.py) | `get_cost`, `get_residuals(recompute=True)` | Store shooting cost/defects separately from nonlinear replay cost; residual evaluation is not free online work. |

The two NMPC arms use standard SQP-RTI and SQP with at most 20 nonlinear
iterations and tolerance `1e-6`. They are not AS-RTI, globally optimal nonlinear
solvers, or proofs of recursive feasibility. Full SQP reaching its iteration
limit is distinguished from an invalid physical command queue.

## Shared problem and numerical audit

The independent reference is `experiments/multistep_reach/flight.py` together
with the pinned HOP `systems.py`, as used by `rotor_deadline_feedback`.
The plant has 12 states, the existing rotor mixer, 1 kg mass, inertia
`diag(0.02, 0.02, 0.04)`, translational damping `0.05`, and angular damping
`0.01`. All arms receive the same absolute state and hover goal at height 1 m.
The physical motor box is `[0, 4.905]` N. With hover thrust `m = 2.4525` N,
the control penalty is on physical increments `f - m`, with
`R = (0.08 / m**2) I`, not on `tanh` latent coordinates.

For horizon `N`, all prediction objectives have running state weights
`diag(5,5,5,1,1,1,20,20,10,1,1,1)`, terminal weights `300 I`, the same
factor `1/2`, and the same `0.05 N` time penalty. The time term is constant
within each fixed-horizon solve. The affine and nonlinear arms use different
prediction dynamics, so equal weight matrices do not imply identical predicted
costs or control sequences. Closed-loop comparison uses a common physical
trajectory cost over the same 4 s simulation, rather than ranking different
predictors by their reported internal objective.

The independent tests compare the symbolic map and its Jacobians against the
upstream NumPy dynamics, check mixer signs and the hover linearization, and
recompute trajectory costs outside the backend. A returned RTI shooting-state
sequence can have nonlinear dynamics defects. Because this task imposes motor
bounds but no prediction-state constraints, a finite nonlinear rollout of the
checked motor queue is a valid recovered trajectory even if the shooting-state
sequence is not dynamically exact. Do not erase its raw defect, solver status
or numerical motor correction from the logs.

## Choices made by this study, not claimed as author settings

Each fixed-horizon arm chooses from `N = 10, 20, 30, 45, 60` using the same
eight already observed development starts under nominal and fixed-gust
conditions. Tuning uses zero delivery delay; the predeclared ranking is task
success, then exits/violations/invalid requests, then common 4 s physical
trajectory cost. Completed episodes retain their finite cost even if they miss
the strict endpoint threshold; physical exits or incomplete episodes receive
infinite selection cost. Runtime is not a tuning criterion. Preserve all
development results and freeze each chosen horizon before validation.

All arms share the existing 200 ms request releases, 50 ms command slots and
5 ms plant ticks, including observation-time queue aging and late-plan policy.
Shift a warm guess by the elapsed number of command slots, normally four but
larger after missed releases. Its time origin must remain correct after a
failed solve. State-dependent initialization, warm shifting, solve, recovery
and queue validation belong inside the request wall timer. Code generation,
state-independent preparation and disjoint warmup are reported separately.

The existing `bounded_quad` experiment is bounded-input nonlinear trajectory
optimization, not the closed-loop fixed-horizon NMPC comparator used here.
This new comparison can establish a latency/control-quality tradeoff on the
declared task; it cannot establish dominance over arbitrary robotics planners.

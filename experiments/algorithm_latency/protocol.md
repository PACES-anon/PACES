# Algorithm initialization and certificate scheduling

This study changes the declared algorithm while retaining the physical model,
objectives, constraints, horizon grid 30:5:60, exact-SQP/GN fallback, 1e-6 NLP and
1e-7 QP tolerances, 20 iterations per attempt, 1e-4 N motor correction cap, and
shared AVX dependencies. Numerical sources of all preceding studies remain
immutable. The three candidate choices are certificate thresholds (3,3), (1,3),
(1,1), proposal dynamics-costate initialization off/on, and nominal tail
zero/causal saturated feedback. These form twelve predeclared choices. Tail or
costate changes are algorithm initialization changes, not screening-only gains.

The four formal arms are current Full, current PACES, preceding frozen
shared-face PACES and the original fixed-horizon SQP. Current Full and PACES use
the same nominal, primal/costate seed and refinement; only screening differs.
The historical PACES arm calls shared_face.make_controller('paces'), never that
module's older dispatch comparator. All four arms share identical hardware,
resource profile, dependency libraries and precision. Each has a dedicated
worker and generated-code tree. Entire physical episodes run inside workers;
there is no request-to-installation IPC. Original timers include all preparation,
certificates, initializations, failed attempts, validation and fallback work.

Engineering uses the existing eight development starts only. The independently
reconstructed engineering probe retains every one of twelve candidates, six
balanced passes, all saved inputs, full-family references, costate checks and
failures. Closed-loop development evaluates the predeclared best admitted
representative of each (costate,tail) family, plus previous/fixed anchors. Its
complete raw episodes, quantitative cost/quality/latency gates, ranking and
criteria are recorded before final selection. The final choice is the first
admitted candidate under that declared development ranking. If none qualifies,
formal registration remains blocked; no retained-data feedback selects a new
candidate. All discarded engineering candidates remain archived.

A selection.json of role engineering_selection binds the probe and development
registrations, completions, full raw artifacts, summaries, criteria and exact
source hashes. It records the selected ID/full configuration and a relative
artifact bundle. Formal registration independently reconstructs both summaries
in scratch space and checks the winning gates/ranking. Later campaign checks
revalidate the sealed files and source hashes. A fresh resource reservation does
not substitute for engineering admission. ALGORITHM_LATENCY_SELECTION supplies
an explicit relocated bundle during independent reproduction.

Inputs and schedule are directly reused from shared_face.design and its frozen
inputs.json: 256 post-freeze eight-start confirmation episodes, 192 immediate
24-start episodes and 768 measured 24-start episodes, for 1,216 episodes and
24,320 scheduled requests. The previously observed 48 archival starts remain
provenance records, not new holdouts. Measured campaigns retain 50/100 ms budgets,
nominal/gust conditions and both balanced orders. No start, failed request,
missing cycle, slow repetition or confidence interval can be removed. Post-freeze
confirmation reports the original quality/cost/5 ms/P95 criteria but cannot
change the selected configuration or suppress retained measurements.

The current immediate campaign supplies the six-pass, 144-observation same-input
audit (864 comparisons and 2,592 timed requests). State, full previous control
queue and elapsed shift are restored identically in each arm. Current Full/PACES
and saved-current-source/current-replay require complete bitwise equality of
horizon, objective, returned motor sequence and all existing decision fields;
all excluded candidates retain the original lower-bound verification. Fresh
residuals and any supplied initial costates are checked explicitly. Every arm
must also reproduce its complete outputs across passes. Previous/current
horizons and complete arrays may differ. Those differences, shape differences,
KKT gains/regressions and original acceptance checks remain visible; they are
not relabeled as identity successes or truncated to matching prefixes. The
historical/current equality and unchanged-horizon gates are not applied to a
declared initialization change. Original acceptance tolerances are unchanged.

Four-second executed cost uses the same physical evaluator and 0.05 time price.
The planning arrival price remains 1.0; own-horizon planner values are not used
as cross-controller execution-cost claims. The current retained dataset has
identical complete PACES/fixed installation schedules despite a small cost
difference. Therefore initialization, selected horizon and common actuation-delay
sensitivity are reported separately; a screening-only speedup cannot be assumed
to fix this difference when both controls already install on the same tick.
The declared grid separates costate seeding from nominal continuation and
certificate scheduling. It does not establish a unique causal decomposition
of the fixed-N seed/reset and selected-horizon effects.

Resource.measure uses the frozen CPU inventory and reversible user-affinity
helpers, checks an already-applied journal and actual CPU 23/SMT47/L3 topology,
then records pre/post evidence around this new pipeline. The external outer
session owns apply and restore, and restoration must use a separate journal.
The label remains user-affinity-reserved shared host; root/system tasks remain
unconstrained. Fresh outputs/generated/profile trees, immutable source maps,
complete independent physical replay and byte-identical report regeneration
remain required. Observed resource effects are not claimed as algorithm gains.

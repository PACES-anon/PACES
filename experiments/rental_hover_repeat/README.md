# Reproduce the quadrotor hover benchmark

Run the four controllers on the same nonlinear plant and CPU at 50 and 100 ms. The primary experiment has 24 starts, two disturbances, 192 immediate-control episodes and 768 delayed episodes. The delayed simulation installs a valid planned motor queue on the first 5 ms tick it can reach. Two additional checks compare decisions across hosts on identical inputs and test cold candidate ordering on four starts. Run the measurements in the order below on one host.

## Results on the Xeon Platinum 8358

Each entry below covers the same 24 starts under two disturbances. The P95
includes certification, candidate solves, SQP refinement and queue validation.
A 5 ms hit counts the first optimized queue installed on the motor clock.
Equilibrium thrust is available at startup.

| Planner | Range of within-group pooled P95 (ms) | First queue by 5 ms | Hover capture | Effective deliveries |
| --- | ---: | ---: | ---: | ---: |
| Full scan | 7.90–8.24 | 0/192 | 192/192 | 3,840/3,840 |
| Strict PACES | 4.87–5.09 | 9/192 | 192/192 | 3,840/3,840 |
| Strict PACES with cleanup | 4.91–5.07 | 3/192 | 192/192 | 3,840/3,840 |
| Fixed SQP, horizon 30 | 2.57–2.60 | 192/192 | 192/192 | 3,840/3,840 |

The range spans four separately timed groups. Relative to Full in the same
group, PACES with cleanup reduced P95 by **35.9–39.0%**. Fixed SQP had the
lowest executed cost. The summed four-second cost of PACES with cleanup was
**0.47–0.49%** higher over the 48 pairs in each group. All four intervals for
the cleanup-induced change in pooled P95 include zero.

In primary order at 50 ms, the first request with cleanup had a **5.452 ms
median and 6.635 ms P95**. Median certificate and SQP times were 2.090 and
2.027 ms. The proposal batch occupied 0.590 ms, with a median per-request
share of 28.3% of certification. The longest return with cleanup occurred on
the sixth release of `new_23_nominal` in reverse order at 50 ms. It took
27.464 ms including 24.448 ms of generation-2 GC, of which at least 21.535 ms
overlapped the lower-bound evaluation window. The cgroup recorded zero
throttling over the closed-loop interval. The stage clocks bound the overlap
but do not identify the Python instruction that triggered collection.

Across the six restored-input orders, both PACES arms matched Full on **864/864**
horizons, objectives and complete raw and recovered motor sequences. Candidate
solves fell **6,048 to 876**. Complete same-input P95 was **8.487 ms** for Full,
**5.386 ms** for strict PACES and **5.443 ms** with cleanup. All **144/144**
state/history/elapsed-stage payloads and their reference plans matched the
historical processor bit for bit. The six passes vary measurement order while
reusing these 144 observations. In an independent physical replay, enforcing
at least one startup hold tick preserved every motor command, plant state and
cost in all 768 measured-delay flights.
[Restored-input checks](rental/audit/summary.json) · [Cross-processor verification](frozen-comparison/summary.json) ·
[Startup hold](diagnostics/hold/report.json)

In the separate four-start intervention, disabling pre-first-candidate
ordering increased initial candidate solves **32 to 96**. First-request P95
rose in all four settings, from **5.66–5.96 ms** with ordering to **7.65–8.47 ms**
without it. First-tick queue installations were **2/32** with ordering and
**0/32** without. All **128** episodes and **144/144** restored-input checks
completed. The first preflight detected an interpreter-specific difference
in how an abstract syntax tree is printed. Its full node and field structure,
all 709 inherited source files, the schedule and the solver settings matched.
The admission check records both the interpreter representation and the
portable structural digest before any measurement.
[Ordering results](ordering-report/README.md) · [Registered intervention](ordering_protocol.md)

[Full group statistics](report/groups.csv) · [Paired latency intervals](report/paired_p95.csv) ·
[Cold-path timing and GC events](diagnostics/cold/report.json)

## Three-processor comparison in Fig. 4

Panel (a) uses the primary 50 ms group on each host. Each P95 includes the complete request time for 48 first requests or 912 later requests per planner.

| Processor | First P95, Full → PACES with cleanup (ms) | Later P95, Full → PACES with cleanup (ms) |
| --- | ---: | ---: |
| Xeon Gold 6430 | 11.69 → 7.69 | 20.47 → 5.32 |
| Xeon Platinum 8358 | 9.14 → 6.64 | 7.04 → 4.26 |
| AMD Threadripper PRO 7965WX | 5.42 → 3.62 | 3.99 → 2.53 |

Panel (b) follows the same 48 Gold 6430 flights per planner over four seconds. Full captured 42/48, and PACES with cleanup and fixed SQP each captured 48/48. On the 8358 and 7965WX, all three planners captured 48/48 in this group. [Fig. 4](figures/rental_hosts.pdf) · [Gold 6430 campaign](../gc_lifetime_confirmation/README.md) · [Threadripper PRO 7965WX results and reproduction](workstation/README.md)

## Build the native AVX worker

Run the commands from the root of this repository in one Bash shell on x86-64 Linux with AVX, Git, a C/C++ toolchain, CMake, Make and util-linux `taskset`. The measured software stack uses CPython 3.12.12. The scripts pin the numerical dependencies, build acados/HPIPM and record their library hashes. A GPU is unnecessary. Use a writable volume with space for both native builds and the raw trajectories. The example creates a fresh directory under `PACES_WORK`, which defaults to the home directory.

```bash
set -euo pipefail
repo="$(pwd -P)"
test -f "$repo/experiments/rental_hover_repeat/frozen_inputs.py"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
work_volume="${PACES_WORK:-$HOME}"
mkdir -p "$work_volume"
install_root="$(mktemp -d "$work_volume/paces-hover.XXXXXXXX")"
py="$install_root/native-reference/env/bin/python"
hop="$install_root/hop"
original="$repo/experiments/gc_lifetime_confirmation/rental"
study="$repo/experiments/rental_hover_repeat"
cpu=23

python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 12)'
taskset -c "$cpu" true
git clone https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial.git "$hop"
git -C "$hop" checkout --detach 6efd35e2b468b1e4e07f1c177b15129a9d56516f
printf '%s  %s\n' 300037af8cefede1699101232e204366ec41221ac74056f26753a49ee00aea52 \
  "$hop/systems.py" | sha256sum -c -
python3.12 -B -m experiments.fixed_nmpc.bootstrap --root "$install_root/native-reference" --jobs 4
"$py" -B -m experiments.dispatch_latency.runtime --reference-root "$install_root/native-reference" \
  --output "$install_root/native-avx" --jobs 4
source "$install_root/native-avx/activate.sh"
runtimes="$install_root/native-avx/worker_runtimes.json"
```

CPU 23 is the registered logical CPU on the Xeon Platinum 8358 rental. On another machine set `cpu` to a permitted CPU and report that machine's resource conditions. The rental had one container, one numerical thread and unverified physical-core, SMT-sibling and host exclusivity. The controller and native libraries are already loaded when the first request begins. The request clock includes certification, candidate solves, SQP and final queue validation. The simulator uses that clock to determine installation. Worker initialization, RPC serialization and the separate replay audits occur outside it. See the [platform and timing protocol](PROTOCOL.md).

## Run the full cohort and same-input audit

Use the archived admission and complete registered checkout. The launch checks the 721-source closure and records the workers' actual numerical options. Retain the tracked `sitecustomize.cpython-312.pyc` in the historical admission evidence. Run the campaign serially. It records the container's observed activity before and after each phase.

```bash
"$py" -B -m experiments.gc_lifetime_confirmation.gate \
  --data experiments/gc_lifetime_confirmation/development --out "$install_root/admission.json"
cmp "$install_root/admission.json" experiments/gc_lifetime_confirmation/eligibility.json
"$py" -B -m unittest discover -s tests -p 'test_gc_lifetime_confirmation.py'
name=hover-confirmation
campaign="$install_root/campaigns/$name"
"$py" -B -m experiments.gc_lifetime_confirmation.campaign \
  --root "$install_root" --name "$name" --cpu "$cpu"
"$py" -B -m experiments.gc_lifetime_confirmation.report \
  --data "$campaign/data" --identity-audit "$campaign/audit" \
  --supplemental-validation "$campaign/supplemental" --hop "$hop" --out "$campaign/report"
"$py" -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["ready"]' \
  "$campaign/report/publication.json"
```

The two PACES arms instantiate the same strict controller. Their experimental difference is post-reply Python reference cleanup. Full and fixed SQP also use explicit cleanup. Full and PACES consider horizons 30 through 60 in increments of five. Fixed SQP uses 30. The recorded worker options expose the nonlinear and QP tolerances of 1e−6 and 1e−7 and the respective iteration limits of 20 and 100. The inherited actuator limits, nonlinear model, objective, solver options and Gauss–Newton fallback agree with the original campaign. All four arms run on the current AVX backend with ordinary GC. Each host builds its own native binaries and records their hashes. The audit restores 144 state, motor-history and elapsed-stage tuples over six balanced passes. It checks Full against each PACES arm on the selected horizon, objective and entire raw and recovered motor sequences. Fixed SQP's closed-loop execution cost has its own comparison. See the [frozen confirmation protocol](../gc_lifetime_confirmation/protocol.md).

## Replay the archived inputs and repeat cold ordering

The source simulation can reach slightly different states on different CPUs even with identical initial states. Compare the actual inputs by value. If any of the 144 inputs differ, the replay sends every archived input from the Xeon Gold 6430 to the three variable-horizon arms on the target CPU. If all match, it binds the complete target audit and compares archived source plans. The replay preserves the source controller configuration, worker factory and numerical precision. It reports within-target equality separately from cross-host bitwise and absolute differences.

```bash
frozen="$install_root/frozen-comparison"
"$py" -B -m experiments.rental_hover_repeat.frozen_inputs compare \
  --reference "$original/audit" --current "$campaign/audit" --out "$install_root/input-comparison.json"
taskset -c "$cpu" "$py" -u -B -m experiments.rental_hover_repeat.frozen_inputs replay \
  --reference "$original/audit" --current "$campaign/audit" --out "$frozen" \
  --runtimes "$runtimes" --hop "$hop" --generated "$install_root/generated/frozen-cross-host"
"$py" -B -m experiments.rental_hover_repeat.frozen_inputs verify \
  --reference "$original/audit" --current "$campaign/audit" --out "$frozen"

ordering="$install_root/ordering-repeat"
"$py" -B -m experiments.rental_hover_repeat.ordering check
taskset -c "$cpu" "$py" -u -B -m experiments.rental_hover_repeat.ordering measure \
  --runtime "$runtimes" --hop "$hop" --cpu "$cpu" \
  --generated "$install_root/generated/ordering-repeat" --out "$ordering"
"$py" -B -m experiments.rental_hover_repeat.ordering report \
  --data "$ordering" --out "$install_root/ordering-report"
```

The ordering intervention retains one start from each horizontal quadrant, eight first requests per method, budget and order, 128 flights and 24 restored inputs in six passes. All arms use explicit cleanup. Ordering-off skips the paid free-proposal batch before the first canonical candidate. The causal pilot can then encounter more candidate solves. Mandatory enumeration, strict validation, budget rules, subsequent certificate work, SQP and queue checks follow the original factory. Its report uses the four-start denominator. See the [frozen-input protocol](frozen_protocol.md) and [ordering protocol](ordering_protocol.md).

## Regenerate tables and figures

For fresh results, continue with the variables from the preceding steps. To work only from the released data, set `campaign="$study/rental"`, `frozen="$study/frozen-comparison"` and `ordering="$study/ordering-repeat"` instead. Pick a new directory for derived reports. The same-input verifier and ordering reporter above can run on their respective archived output directories without launching new workers. The hold replay uses the pinned HOP checkout.

```bash
products="$(mktemp -d "$work_volume/paces-hover-report.XXXXXXXX")"
"$py" -B -m experiments.rental_hover_repeat.report --campaign "$campaign" --out "$products/report"
"$py" -B -m experiments.runtime_allocation.diagnostics.cold_cost \
  --rental "$campaign" --out "$products/diagnostics/cold"
"$py" -B -m experiments.runtime_allocation.diagnostics.hold \
  --campaign "$campaign" --hop "$hop" --out "$products/diagnostics/hold"
"$py" -B -m experiments.rental_hover_repeat.plot_hosts \
  --original "$original" --repeat "$study/rental" \
  --workstation "$study/workstation/campaign" --out "$products/figures"
```

The Fig. 4 command uses the three released campaigns. For the Gold 6430 settling curves, the plotter reads the 5 ms plant states. An eligible flight counts from its last entry into all four capture tolerances through 4 s. The plotter checks CPU records, report and trajectory hashes, and agreement with published endpoint counts. The single-campaign report takes the CPU name from its own resource snapshot.

| Release path under this directory | Measurement or check |
| --- | --- |
| `rental/data/`, `rental/supplemental/`, `rental/audit/` | Complete schedules, physical replay and six-pass identity evidence, including failed or late returns. |
| `rental/report/paper_table.tex`, `rental/report/publication.json` | Native results table and integrity verdict. |
| `report/groups.csv`, `report/paired_p95.csv` | First, later and pooled request P50/P95, effective delivery, 5 ms queue installations, successes, paired execution cost, and 1,000-draw paired start-cluster intervals for the P95 difference. |
| `report/hover_repeat.pdf`, `figures/rental_hosts.pdf` | Single-campaign report figure and three-processor Fig. 4, with PNG previews. |
| `diagnostics/cold/`, `diagnostics/hold/` | Nested stage clocks and GC overlap, plus offline first-tick hold and settling replay. |
| `frozen-comparison/summary.json`, `ordering-report/statistics.csv` | Archived-input equality checks and supplementary four-start ordering results. |

First-queue success means a valid **planned** queue was installed by tick one. The initial equilibrium-thrust command is separately available to the simulated plant. Effective planning delivery uses all scheduled releases as the denominator. Latency quantiles use every attempted request. Closed-loop cost uses paired full-duration episodes and records every exclusion. The [offline reporting notes](reporting.md) give the estimands and the limits of the GC and hold diagnostics.

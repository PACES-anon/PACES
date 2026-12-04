<div align="center">

# PACES: Certified Horizon Pruning for Horizon-Optimal Trajectory Planning

[![Review](https://img.shields.io/badge/IEEE%20RA--L-Anonymous%20Review-39376B.svg)](#overview)
[![CI](https://github.com/PACES-anon/PACES/actions/workflows/ci.yml/badge.svg)](https://github.com/PACES-anon/PACES/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-506C93.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-506C93.svg)](#quickstart)
[![C99](https://img.shields.io/badge/C99-Strict%20IEEE--754-47766E.svg)](#numerical-contract)

**Exact and ε-certified early stopping for horizon-optimal trajectory planning, preserving canonical exhaustive horizons, objectives, and complete control queues under explicit numerical contracts.**

[Video](#supplementary-video) · [Overview](#overview) · [Key Results](#key-results) · [Quickstart](#quickstart) · [Paper-to-Code Map](#paper-to-code-map) · [Numerical Contract](#numerical-contract)

</div>

![PACES simulation and onboard physical hardware testbeds](docs/teaser_robots.jpg)

<div align="center">
<sub>Simulated trajectories (top) and four physical robots executing PACES onboard under real-time deadlines (bottom): custom quadrotor (Orange Pi 5 Max), AgileX Scout Mini (Jetson AGX Orin), Unitree Go2 (Jetson Orin NX), and AgileX PiPER 6-DoF manipulator (Jetson AGX Orin).</sub>
</div>

---

## Supplementary Video

https://github.com/user-attachments/assets/b9f9b4ce-bc89-483c-80e9-2dc5da8fed85

<div align="center">
<sub>1080p double-anonymous overview (2 min 02 s): prefix stopping bound, six shared-solver benchmarks, and onboard real-robot closed-loop runs on Custom Quadrotor, AgileX Scout Mini, Unitree Go2, and AgileX PiPER.</sub>
</div>

---

## Overview

Evaluating every admissible horizon in horizon-optimal planning (HOP) often misses real-time control deadlines, whereas fixed-horizon approximations sacrifice arrival performance. **Prefix-Aware Certified Early Stopping (PACES)** certifies which candidate horizons can be skipped while preserving the canonical exhaustive solution:

- **Sharp Prefix Stopping & Lag Bounds (Propositions 1–4):** The free-endpoint prefix cost plus the next-step time charge yields the strongest uniform stopping test over unconstrained continuations, with finite lag bounds and complete-return preservation through deterministic refinement.
- **Tightened Certificates for Hard Regimes (Proposition 5):** Extends exact pruning to zero time prices, saturated state/input boxes, locked-motion tails, and exact rational arithmetic via four C99 kernels and solver-matched bounds:
  - **LTV Loewner-clipped suffix Riccati** and certified **ε-stopping** (1,152-cell scaling sweep);
  - **Shared-Riccati box warm-ADMM witnesses** and **concave Rump binary64 enclosure** (`FE_TONEAREST`, zero inner-loop stalls);
  - **Sparse-checkpoint Fenchel dual C kernel** (PiPER locked motion) and **residual-gated prefix LPs** (Orbital ATCS);
  - **Exact `__int128` rational C screening** (Unitree Go2, bit-for-bit identical to Python `Fraction` and MuJoCo rollout).

![PACES architecture, candidate screening loop, and shared-prefix stopping example](docs/paces_architecture.png)

---

## Key Results

![PACES strong-baseline speedups and Affine LTV pruning overview](docs/paces_benchmarks.png)

### Strong-Baseline Benchmarks *(Single-Threaded Apple M5, Table IV)*

| Benchmark | Metric | Baseline | PACES | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Persson Recursive-LDL** | Total QPs (114 inputs) | 4,231 | **279** | **−95.7%** |
| **Quartullo Orbital ATCS** | P95 latency (436 calls) | 196.0 ms | **11.6 ms** | **16.9×** |
| **PiPER 6-Axis** | Locked-motion QPs | 1,323 | **593** | **−55.2%** |
| **Unitree Go2** | P95 latency (1,750 queries) | 291.6 µs | **9.98 µs** | **29.2×** |
| **Hover C Verification** | 7-horizon cert P95 | 454.8 µs | **35.3 µs** | **12.9×** |
| **Affine LTV Sweep** | Exact median lag (1,152) | 12 steps | **4 steps** | **3.0×** |

<sub><b>100% exact canonical agreement across all six cohorts:</b> 114/114 T* on Recursive-LDL (4.0–5.5× P95, Scout All P50 11.3×, 0/114 exhausted), 436/436 Orbital ATCS (0.00 error, P50 3.31 vs. 3.53 ms Envelope), 400/400 PiPER bitwise (1.30× P95 / 1.47× P50 locked), 1,750 Go2 ℚ (−20% P50 vs. C-Full, 0.00 MuJoCo error), 1,008/1,008 Hover checks (576 exclusions, 0 escalations), and 1,152 LTV cells (85.2% skipped at ε=0.5%, 7.95× wall speedup at w=0, 0 violations).</sub>

### Onboard Physical Robot Experiments *(ARM64, Tables V–VI)*

| Robot | Compute | Success | Closed-Loop Highlight |
| :--- | :--- | ---: | :--- |
| **Custom Quadrotor** | Orange Pi 5 Max | **40 / 48** | Scheduled capture (vs. 0 / 48 release-age) · 775/775 bitwise |
| **AgileX Scout Mini** | Jetson AGX Orin | **96 / 96** | 5.3–5.5% faster settling than Fixed MPC · 7,680 plans installed |
| **Unitree Go2** | Jetson Orin NX | **10 / 10** | 44.4% fewer QPs · 5.15 W average power · 5,250/5,250 exact |
| **AgileX PiPER** | Jetson AGX Orin | **8 / 8** | 0.401 mm final error · 3,198/3,198 bitwise queue match |

---

## Quickstart

Requires **Python 3.10+** and a C99 compiler (`clang` or `gcc`). Verified automatically by CI on **Ubuntu x86\_64** and **macOS Apple Silicon**.

> [!TIP]
> All four C99 certificate kernels build automatically on first import or via `build_kernels` (selecting `.so` on Linux and `.dylib` on macOS). Benchmarks write fresh JSON outputs to `build/benchmark_results/` without modifying the archived reference results in `certificates/results/`.

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/PACES-anon/PACES.git
cd PACES
pip install numpy scipy mujoco matplotlib pytest
```

### 2. Verify Archive Integrity, Compile C99 Kernels & Run Tests *(~5 s)*
```bash
# Cryptographic SHA-256 inventory (2,821 tracked files) & zero-dependency replay audits
python3 -B verify_package.py
python3 -B examples/archived_hover/verify.py
python3 -B extensions/quadrotor_closed_loop/verify_designs.py

# Compile all four C99 kernels with strict IEEE-754 flags
python3 -m certificates.kernels.build_kernels -v

# Run the Proposition 5 verification test suite (works with plain python3 or pytest)
python3 -B tests/test_tightened_certificates.py
```

### 3. Reproduce Strong-Baseline Benchmarks *(~70 s)* & Vector Figures *(~2 s)*
```bash
# Single-threaded reproduction of Hover, Go2, PiPER, Orbital ATCS, and Affine LTV
python3 -m certificates.benchmarks.run_all --only hover,go2,piper,orbital,ltv

# Optional: build pinned upstream Persson Recursive-LDL C++ library and run all 114 inputs
python3 -m certificates.kernels.build_kernels --with-persson
python3 -m certificates.benchmarks.run_all --only persson

# Regenerate all six publication vector PDFs (Main Fig. 5 & Supplement Figs. S1-S5)
python3 scripts/generate_paper_figures.py --out-dir build/figures
```

---

## Paper-to-Code Map

**Core Theory & Archived Studies**
- **Propositions 1–4, Fig. 3, Figs. S2–S3** — Square-root prefix recursion, lag bounds & figure-eight QR-iLQR: [prefix_v3.py](reproduction/prefix_v3.py) · [inclined_flight/run.py](experiments/inclined_flight/run.py) · [certification_lag/](experiments/certification_lag/)
- **Sec. V-A–D, Table III, Tables S7–S18** — x86 hover replay, closed-loop delay & Scout Mini docking: [onboard_three_arm/replay.py](experiments/onboard_three_arm/replay.py) · [task_value_measured/runner.py](experiments/task_value_measured/runner.py)
- **Sec. VI, Tables V–VI, Tables S19–S26** — Onboard ARM64 replay & physical hardware logs: [hardware_closed_loop/](experiments/hardware_closed_loop/) · [quadrotor_closed_loop/](extensions/quadrotor_closed_loop/)

**Proposition 5 Tightened Certificates & Strong Baselines (Sec. V-E, Table IV, Tables S27–S31)**
- **Persson Recursive-LDL (114 inputs)** — Box warm-ADMM + Rump: [persson_witness.c](certificates/kernels/persson_witness.c) · [bench_persson_ldl.py](certificates/benchmarks/bench_persson_ldl.py)
- **Quartullo Orbital ATCS (218×2)** — Residual-gated prefix LP: [bench_orbital_atcs.py](certificates/benchmarks/bench_orbital_atcs.py) · [orbital_fast/](experiments/orbital_fast/)
- **PiPER 6-Axis (400×6)** — Sparse-checkpoint Fenchel dual C kernel: [piper_fenchel_cert.c](certificates/kernels/piper_fenchel_cert.c) · [bench_piper_fenchel.py](certificates/benchmarks/bench_piper_fenchel.py)
- **Unitree Go2 (1,750 + MuJoCo)** — Exact `__int128` rational C planner: [go2_exact_rational.c](certificates/kernels/go2_exact_rational.c) · [bench_go2_exact.py](certificates/benchmarks/bench_go2_exact.py)
- **Hover Verification (144×6)** — Concave Rump box-dual C kernel (`FE_TONEAREST`): [hover_rump_cert.c](certificates/kernels/hover_rump_cert.c) · [bench_hover_rump.py](certificates/benchmarks/bench_hover_rump.py)
- **Affine LTV Sweep (1,152 cells)** — LTV Loewner suffix Riccati & ε-stopping: [bench_affine_ltv.py](certificates/benchmarks/bench_affine_ltv.py) · [design.csv](experiments/scaling/data/design.csv)
- **Publication Vector Figures (Fig. 5 & Figs. S1–S5)** — One-command generator: [generate_paper_figures.py](scripts/generate_paper_figures.py)

<details>
<summary><strong>Repository Layout</strong> (click to expand)</summary>

```text
PACES/
├── README.md
├── LICENSE                              # MIT License (third_party/ retains upstream licenses)
├── pyproject.toml                       # Python package & pytest configuration
├── verify_package.py & SHA256SUMS       # Cryptographic integrity checks across all tracked files
├── .github/workflows/ci.yml             # Dual-platform CI (Ubuntu x86_64 + macOS arm64)
├── docs/                                # Lightweight README figures (teaser, architecture, benchmarks)
├── certificates/
│   ├── kernels/                         # 4 C99 kernels + cross-platform loader.py & build_kernels.py
│   ├── benchmarks/                      # 6 strong-baseline benchmarks + run_all.py
│   └── results/                         # Verified single-threaded Apple M5 JSON reference outputs
├── scripts/generate_paper_figures.py    # Reproduces Main Fig. 5 & Supplement Figs. S1-S5
├── tests/test_tightened_certificates.py # Automated Proposition 5 exactness & contract tests
├── experiments/                         # Full archived experimental suites & frozen datasets
├── extensions/quadrotor_closed_loop/    # Onboard quadrotor activation & design checks
├── models/                              # Quadrotor, Unitree Go2, and PiPER robot models
├── build/reviewer-dependencies/         # Verified Scout Mini MuJoCo plant model & meshes
├── reproduction/                        # Core square-root prefix & QR-iLQR implementations
├── examples/archived_hover/             # Standalone 144-record frozen hover verifier
└── third_party/                         # Pinned acados/HPIPM/BLASFEO & HOP setup helpers
```

</details>

---

## Numerical Contract

- **Strict Binary64 Verification:** [hover_rump_cert.c](certificates/kernels/hover_rump_cert.c) and [piper_fenchel_cert.c](certificates/kernels/piper_fenchel_cert.c) are compiled automatically by [loader.py](certificates/kernels/loader.py) with `-std=c99 -O3 -fno-fast-math -ffp-contract=off -frounding-math`, and verify `fegetround() == FE_TONEAREST` plus gradual underflow at runtime before certifying any exclusion.
- **Single-Threaded Timing:** [run_all.py](certificates/benchmarks/run_all.py) enforces `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=1` in alternating method order against each benchmark's shared canonical solver.
- **Optional Native Solvers:** See [third_party/ACADOS_BUILD.md](third_party/ACADOS_BUILD.md) and [third_party/prepare_hop.sh](third_party/prepare_hop.sh) for native `acados` / HPIPM / BLASFEO and upstream HOP builds.

## License

Released under the [MIT License](LICENSE). Third-party software and robot models under `third_party/` and `models/` remain governed by their original upstream licenses.

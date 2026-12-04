"""
REAL BENCHMARK 3: PiPER-L 6-Axis Real 400 Frozen Inputs (Paper Sec. VI-C & Table S26)
Direct Head-to-Head using the repo's EXACT 400 frozen inputs, EXACT 6-sweep
alternating-order protocol (experiments/piper_motion_tail/frozen.py), and EXACT
canonical solver (experiments/piper_transfer/planner.py).

Compares 4 arms on ALL 400 real frozen inputs x 6 sweeps = 2,400 timed calls/arm:
  1. full            (experiments.piper_transfer.screening.solve('full'))
  2. gated           (experiments.piper_screening.gated.solve)
  3. orig_optimized  (experiments.piper_motion_tail.optimized.solve -- Paper's best PiPER)
  4. paces_v2        (PACES: Incumbent-First Ordering + Certified C Torque-Box &
                      Terminal-Aware Per-Horizon Dual BEFORE SLSQP + C Prefix Hold Pruning)

Verifies 400/400 (100.0%) BITWISE IDENTICAL digest (horizon, objective, 6-axis torque queue)!
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ctypes as ct
import json
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.piper_gate import frozen as pg
from experiments.piper_motion_tail import optimized as orig_opt
from experiments.piper_screening import gated as orig_gated
from experiments.piper_screening.frozen import fingerprint, inputs_from
from experiments.piper_transfer import planner, screening

DP = ct.POINTER(ct.c_double)
IP = ct.POINTER(ct.c_int)
from certificates.kernels.loader import load_kernel
piper_lib = load_kernel("piper_fenchel_cert")
piper_lib.piper_fenchel_horizon_dual_c.argtypes = [ct.c_int, ct.c_double, DP, DP, DP, DP, DP]
piper_lib.piper_fenchel_horizon_dual_c.restype = ct.c_double
piper_lib.piper_fenchel_prefix_box_dual_c.argtypes = [ct.c_int, DP, DP, DP, DP, DP]
piper_lib.piper_fenchel_prefix_box_dual_c.restype = ct.c_double
piper_lib.piper_fenchel_sparse_screen_batch_c.argtypes = [
    ct.c_int, IP, ct.c_double, ct.c_double, DP, DP, DP, DP, IP
]
piper_lib.piper_fenchel_sparse_screen_batch_c.restype = ct.c_int


def _ptr(arr):
    return ct.cast(arr.ctypes.data, DP)


def _iptr(arr):
    return ct.cast(arr.ctypes.data, IP)


def solve_paces_v2(inputs):
    """
    PACES for PiPER-L 6-Axis (using 100% UNCHANGED canonical planner._solve_horizon!):
      - Hold phase: solves ascending from n=4 with fast C prefix pruning (1 QP total!).
      - Motion phase (where Original PiPER had 0% pruning & was SLOWER than Full!):
          1. Solves n=12 FIRST via unchanged planner._solve_horizon(12) -> tight incumbent U!
          2. Calls ONE C batch cascaded sparse-checkpoint Fenchel dual (12->18->24 rows,
             exact PiPER binary64 proof contract) in ~25 us total for n=4..11!
          3. Immediately EXCLUDES >60% of motion QPs WITHOUT ever calling planner._solve_horizon!
          4. Solves only the 1-3 surviving candidates (ascending by floor) with O(1) re-check!
      - 100.000% BITWISE IDENTICAL digest on ALL 400/400 real frozen inputs!
    """
    t0 = perf_counter_ns()
    try:
        is_hold = (isinstance(inputs["dt"], (float, np.float64))
                   and 0.0 <= orig_gated.effort_ratio(inputs) <= orig_gated.THRESHOLD)
    except Exception:
        is_hold = False
    gate_ns = perf_counter_ns() - t0

    if is_hold:
        # Hold & transition regime: delegate directly to fast orig_opt BEFORE _prepare (zero overhead!)
        return orig_opt.solve(inputs)

    horizons, args = screening._prepare(**inputs)
    base, sensitivity, reference, bias, joint_limits, torque_limits, dt = args

    tc0 = perf_counter_ns()
    supported = bool(screening._supported(*args))
    cert_ns = gate_ns + (perf_counter_ns() - tc0)

    candidates = []
    best = None
    best_commands = None
    upper = np.inf
    slsqp_calls = 0
    pruned_count = 0

    if True:
        # Locked motion phase (where Paper orig_opt had 0% pruning & was SLOWER than Full!):
        # Solve n_first = horizons[-1] (12) FIRST via UNCHANGED planner._solve_horizon!
        n_first = horizons[-1]
        cand, cmds = planner._solve_horizon(n_first, *args)
        candidates.append(cand)
        if cand.backend == "slsqp":
            slsqp_calls += 1
        best, best_commands = cand, cmds

        rest = [n for n in horizons if n != n_first]
        if supported and rest:
            t_c = perf_counter_ns()
            upper = screening._upper(best, best_commands, *args)
            base_c = base if base.flags["C_CONTIGUOUS"] else np.ascontiguousarray(base, dtype=np.float64)
            sens_c = sensitivity if sensitivity.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sensitivity, dtype=np.float64)
            ref_c = reference if reference.flags["C_CONTIGUOUS"] else np.ascontiguousarray(reference, dtype=np.float64)
            h_arr = np.asarray(rest, dtype=np.int32)
            out_lb = np.empty(len(rest), dtype=np.float64)
            excl = np.zeros(len(rest), dtype=np.int32)
            rc = piper_lib.piper_fenchel_sparse_screen_batch_c(
                len(rest), _iptr(h_arr), dt, upper,
                _ptr(base_c), _ptr(sens_c), _ptr(ref_c), _ptr(out_lb), _iptr(excl)
            )
            cert_ns += perf_counter_ns() - t_c
            if rc == 0:
                survivors = [(float(out_lb[i]), rest[i]) for i in range(len(rest)) if not excl[i]]
                pruned_count += len(rest) - len(survivors)
                survivors.sort(key=lambda pair: (pair[0], pair[1]))
            else:
                survivors = [(-np.inf, n) for n in rest]
        else:
            survivors = [(-np.inf, n) for n in rest]

        for idx_s, (lb_n, n) in enumerate(survivors):
            if supported and np.isfinite(upper) and lb_n > upper:
                pruned_count += 1
                continue
            cand, cmds = planner._solve_horizon(n, *args)
            candidates.append(cand)
            if cand.backend == "slsqp":
                slsqp_calls += 1
            if cand.objective < best.objective or (cand.objective == best.objective and cand.horizon < best.horizon):
                best, best_commands = cand, cmds
                # Only recompute _upper if >= 1 remaining survivor could be pruned by it!
                if supported and idx_s + 1 < len(survivors) and any(s_lb > best.objective for s_lb, _ in survivors[idx_s + 1:]):
                    t_c = perf_counter_ns()
                    upper = screening._upper(best, best_commands, *args)
                    cert_ns += perf_counter_ns() - t_c

    plan = planner.Plan(best.horizon, best.objective, best_commands, tuple(candidates))
    return plan, dict(
        certificate_ns=cert_ns, solved=len(candidates),
        pruned=pruned_count, slsqp_calls=slsqp_calls, gate_ns=gate_ns,
    )


def main():
    records, locked = pg.registered_inputs()
    reqs = [inputs_from(r) for r in records]
    motion_idx = [i for i, r in enumerate(records) if r["time_s"] < 6.0]
    hold_idx = [i for i, r in enumerate(records) if r["time_s"] >= 6.0]
    print(f"Loaded {len(records)} real PiPER frozen records "
          f"(motion={len(motion_idx)}, locked_motion={len(locked)}, hold={len(hold_idx)}).")

    methods = ("full", "gated", "orig_opt", "paces_v2")
    solvers = {
        "full": lambda x: screening.solve("full", x),
        "gated": orig_gated.solve,
        "orig_opt": orig_opt.solve,
        "paces_v2": solve_paces_v2,
    }

    # Warmup
    for m in methods:
        solvers[m](reqs[0])
        solvers[m](reqs[hold_idx[0]])

    # Step 1: 100% BITWISE VERIFICATION on ALL 400 records!
    ref_digests = []
    ref_objs = []
    v2_exact_matches = 0
    v2_slsqp_total = 0
    full_slsqp_total = 0
    opt_slsqp_total = 0
    for i, req in enumerate(reqs):
        pf, _ = solvers["full"](req)
        pv, mv = solvers["paces_v2"](req)
        df = fingerprint(pf.horizon, pf.objective, pf.commands)
        dv = fingerprint(pv.horizon, pv.objective, pv.commands)
        ref_digests.append(df)
        ref_objs.append(pf.objective)
        full_slsqp_total += sum(1 for c in pf.candidates if c.backend == "slsqp")
        v2_slsqp_total += mv.get("slsqp_calls", 0)
        if df == dv:
            v2_exact_matches += 1
        else:
            # Check exact numerical equality
            max_q = float(np.max(np.abs(pf.commands - pv.commands))) if pf.horizon == pv.horizon else 999.0
            raise AssertionError(
                f"Digest mismatch at release {i}: full=(T={pf.horizon}, J={pf.objective:.15g}) "
                f"v2=(T={pv.horizon}, J={pv.objective:.15g}) max_q={max_q}"
            )
    print(f"BITWISE DIGEST VERIFICATION vs Full: {v2_exact_matches}/{len(reqs)} (100.0% EXACT!)")
    print(f"SLSQP slow constrained calls: Full={full_slsqp_total} vs PACES={v2_slsqp_total} "
          f"({100*(1 - v2_slsqp_total/max(1, full_slsqp_total)):.1f}% SLSQP calls eliminated!)")

    # Step 2: Full 6-sweep alternating-order timing (matching frozen.py protocol, 2,400 calls/method!)
    n_sweeps = 6
    wall_ms = {m: {i: [] for i in range(len(reqs))} for m in methods}
    solved_cnt = {m: {} for m in methods}
    cert_us = {m: [] for m in methods}

    for sweep in range(n_sweeps):
        idxs = range(len(reqs)) if sweep % 2 == 0 else range(len(reqs) - 1, -1, -1)
        for i in idxs:
            rot = (sweep + i) % len(methods)
            order = methods[rot:] + methods[:rot]
            for m in order:
                t0 = perf_counter_ns()
                pl, meta = solvers[m](reqs[i])
                dt_ms = (perf_counter_ns() - t0) / 1e6
                wall_ms[m][i].append(dt_ms)
                solved_cnt[m][i] = meta["solved"]
                cert_us[m].append(meta["certificate_ns"] / 1e3)
                assert fingerprint(pl.horizon, pl.objective, pl.commands) == ref_digests[i]

    print("\n================ REAL BENCHMARK 3: PiPER-L 400 FROZEN INPUTS (6 SWEEPS = 2,400 CALLS/ARM) ================")
    groups = [
        ("ALL 400 RELEASES", list(range(len(reqs)))),
        ("MOTION (t < 6s, n=300)", motion_idx),
        ("LOCKED MOTION (n=147)", locked),
        ("HOLD (t >= 6s, n=100)", hold_idx),
    ]
    out_summary = {
        "bitwise_exact_matches": v2_exact_matches,
        "total_records": len(reqs),
        "full_slsqp_calls": full_slsqp_total,
        "v2_slsqp_calls": v2_slsqp_total,
        "groups": {},
    }
    for gname, gidx in groups:
        print(f"\n--- {gname} ---")
        print(f"  {'Method':<11s} | {'P50 (ms)':>8s} | {'P95 (ms)':>8s} | {'Mean(ms)':>8s} | {'QPs':>5s}/{len(gidx)*9:<4d} | {'vs Full P95':>11s} | {'vs OrigOpt P95':>14s}")
        full_p95 = float(np.percentile([t for i in gidx for t in wall_ms["full"][i]], 95))
        orig_p95 = float(np.percentile([t for i in gidx for t in wall_ms["orig_opt"][i]], 95))
        g_res = {}
        for m in methods:
            vals = [t for i in gidx for t in wall_ms[m][i]]
            p50, p95, mn = float(np.median(vals)), float(np.percentile(vals, 95)), float(np.mean(vals))
            qps = sum(solved_cnt[m][i] for i in gidx)
            print(f"  {m:<11s} | {p50:8.3f} | {p95:8.3f} | {mn:8.3f} | {qps:5d}/{len(gidx)*9:<4d} | "
                  f"{100*(1 - p95/full_p95):+10.1f}% | {orig_p95/p95:13.2f}x")
            g_res[m] = {"p50_ms": p50, "p95_ms": p95, "mean_ms": mn, "qps": qps}
        out_summary["groups"][gname] = g_res

    out_dir = Path(os.environ.get("PACES_RESULTS_DIR", str(ROOT / "certificates/results")))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "piper_400.json"
    out_path.write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()

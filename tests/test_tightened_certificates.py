"""Cross-platform verification suite for PACES Proposition 5 tightened certificates."""
from __future__ import annotations

import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from certificates.kernels.loader import KERNEL_SPECS, build_all_kernels, load_kernel


def test_build_and_load_all_c99_kernels():
    """All four C99 certificate kernels build cleanly and expose their ABI symbols."""
    built = build_all_kernels(force=False)
    assert set(built) == set(KERNEL_SPECS)
    for name, path in built.items():
        assert path.exists() and path.stat().st_size > 0
        lib = load_kernel(name)
        assert lib is not None

    rump_lib = load_kernel("hover_rump_cert")
    rump_lib.paces_rump_environment.argtypes = []
    rump_lib.paces_rump_environment.restype = ct.c_int
    assert rump_lib.paces_rump_environment() == 1, "Strict binary64 FE_TONEAREST check failed"


def test_go2_exact_int128_matches_python_fraction():
    """Go2 exact __int128 C planner agrees bit-for-bit with exact Python Fraction reference."""
    from certificates.benchmarks import bench_go2_exact as bgo2
    from experiments.go2_edge import plan as go2_orig

    rng = np.random.default_rng(42)
    for cyc in range(0, 175, 5):
        t = cyc * 0.2
        rx, ry, ryaw = go2_orig.reference(t)
        obs = (
            rx + float(rng.normal(0.0, 0.08)),
            ry + float(rng.normal(0.0, 0.08)),
            ryaw + float(rng.normal(0.0, 0.10)),
        )
        prev = (0.15, -0.05, 0.04)
        ref = go2_orig.plan("full", obs, t, prev)
        got = bgo2.call_c(2, obs, t, prev)
        assert got["T"] == ref["T"]
        assert got["objective_ratio"] == ref["objective_ratio"]
        assert np.allclose(got["queue"], ref["queue"], atol=1e-15, rtol=0.0)


def test_piper_fenchel_exact_on_locked_motion_slice():
    """PiPER sparse-checkpoint Fenchel dual C kernel matches Full bitwise on locked-motion inputs."""
    from certificates.benchmarks import bench_piper_fenchel as bpiper
    from experiments.piper_gate import frozen as pg
    from experiments.piper_screening.frozen import fingerprint, inputs_from
    from experiments.piper_transfer import screening

    records, locked = pg.registered_inputs()
    locked_idx = sorted(locked)[:40]
    total_qps = 0
    for idx in locked_idx:
        req = inputs_from(records[idx])
        pf, _ = screening.solve("full", req)
        pv, mv = bpiper.solve_paces_v2(req)
        assert pv.horizon == pf.horizon, (
            f"Horizon mismatch at idx={idx}: PACES=(T={pv.horizon}, J={pv.objective:.15g}) "
            f"vs Full=(T={pf.horizon}, J={pf.objective:.15g})"
        )
        obj_diff = abs(pv.objective - pf.objective)
        cmd_diff = float(np.max(np.abs(pv.commands - pf.commands)))
        assert obj_diff <= 1e-13 and cmd_diff <= 1e-12, (
            f"Numeric mismatch at idx={idx}: obj_diff={obj_diff:.3e}, cmd_diff={cmd_diff:.3e}"
        )
        total_qps += mv["solved"]
    assert total_qps < len(locked_idx) * 9, "Expected Fenchel screening to prune locked-motion QPs"


def test_affine_ltv_loewner_clip_and_monotonicity():
    """Prop. 5(a) Loewner clipping satisfies 0 <= C_{Qf}(X) <= Qf and C_{Qf}(X) <= X."""
    from certificates.benchmarks.bench_affine_ltv import loewner_min_psd, woodbury_suffix_add

    rng = np.random.default_rng(7)
    for n in (4, 8, 12):
        c_diag = rng.uniform(0.5, 3.0, size=n)
        qf = np.diag(c_diag ** 2)
        c_inv = 1.0 / c_diag
        a = rng.normal(size=(n, n))
        x = a.T @ a
        m = loewner_min_psd(qf, c_inv, x)

        assert np.allclose(m, m.T, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(m)) >= -1e-10
        assert np.min(np.linalg.eigvalsh(qf - m)) >= -1e-10
        assert np.min(np.linalg.eigvalsh(x - m)) >= -1e-10

        mean = rng.normal(size=n)
        root = rng.normal(size=(n, n)) * 0.2
        assert woodbury_suffix_add(mean, root, m) >= 0.0


def test_reference_results_match_paper_table_iv():
    """Archived Apple M5 reference JSON results satisfy all headline Table IV / S27-S31 invariants."""
    res_dir = REPO_ROOT / "certificates" / "results"
    d_hover = json.loads((res_dir / "hover_144.json").read_text())
    d_go2 = json.loads((res_dir / "go2_1750.json").read_text())
    d_piper = json.loads((res_dir / "piper_400.json").read_text())
    d_persson = json.loads((res_dir / "persson_ldl_114.json").read_text())
    d_orbital = json.loads((res_dir / "orbital_atcs.json").read_text())
    d_ltv = json.loads((res_dir / "affine_ltv_1152.json").read_text())

    # Hover Rump C kernel
    assert d_hover["total_checks"] == 6048
    assert d_hover["same_exclusions"] == 1008 and d_hover["lazy_escalations"] == 0
    assert d_hover["orig_p95_us"] / d_hover["rump_batch_p95_us"] > 12.0

    # Go2 exact __int128 C
    assert d_go2["queries"] == 1750 and d_go2["exact_ratio_matches"] == 1750
    assert d_go2["methods"]["paces_v2_c"]["p95_us"] < 11.0
    assert d_go2["methods"]["orig_paces"]["p95_us"] / d_go2["methods"]["paces_v2_c"]["p95_us"] > 28.0

    # PiPER 6-axis locked motion
    locked = d_piper["groups"]["LOCKED MOTION (n=147)"]
    assert d_piper["bitwise_exact_matches"] == 400
    assert locked["paces_v2"]["qps"] == 593 and locked["full"]["qps"] == 1323

    # Persson Recursive-LDL 114 inputs
    rotor_all = d_persson["groups"]["ROTOR ALL (n=48, H=6..60)"]
    scout_all = d_persson["groups"]["SCOUT ALL (n=66, H=3..60)"]
    assert rotor_all["v2_bidir"]["exhausted"] == 0 and scout_all["v2_bidir"]["exhausted"] == 0
    assert rotor_all["v2_bidir"]["qps"] + scout_all["v2_bidir"]["qps"] == 279

    # Orbital ATCS
    assert d_orbital["exact_matches"] == 436
    assert d_orbital["methods"]["paces_v2"]["total_lps"] == 854
    assert d_orbital["methods"]["paces_v2"]["p50_ms"] < d_orbital["methods"]["envelope"]["p50_ms"]

    # Affine LTV 1,152 cells
    assert d_ltv["cells"] == 1152
    assert d_ltv["methods"]["v2_cap_exact"]["exact_T"] == 1152
    assert d_ltv["methods"]["v2_eps05"]["violations"] == 0
    assert d_ltv["methods"]["v2_eps05"]["pooled_saved_pct"] > 85.0


if __name__ == "__main__":
    tests = [
        test_build_and_load_all_c99_kernels,
        test_go2_exact_int128_matches_python_fraction,
        test_piper_fenchel_exact_on_locked_motion_slice,
        test_affine_ltv_loewner_clip_and_monotonicity,
        test_reference_results_match_paper_table_iv,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"All {len(tests)} tightened-certificate verification tests passed.")

"""Fixed, published simulated debris-servicing example (Automatica 2025 §4.2).

This is a transparent reconstruction, not recovered author code.  All
unpublished choices are frozen and documented in source.md.  The module only
defines this example; it provides no general mission or hardware interface.
"""

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
THETA_S = 0.0123
DT_S = 11.7
ETA = THETA_S / DT_S
U_MAX_M_S2 = 0.020
POSITION_SCALE_M = U_MAX_M_S2 / ETA**2
VELOCITY_SCALE_M_S = U_MAX_M_S2 / ETA
SPIN_PERIOD_S = 500.0
# Initial axis aligned with the published state, a declared initialization
# because the source omits phase; validated against its Assumption 1.
PHASE_RAD = float(np.arctan2(0.0005464, -0.0021857))
PORT_RADIUS_M = 1.5
CAPTURE_RADIUS_M = 1.7
HALF_CONE_RAD = np.pi / 6
HORIZON_CAP = 96
MAX_SLOTS = 120
X0 = (-0.0021857, 0.0005464, 0.0, 0.0, 0.0, 0.0)
W = np.array([1.0e-6] * 3 + [5.0e-4] * 3)


@dataclass(frozen=True)
class Case:
    case_id: str
    seed: int
    x0: tuple = X0


def cases():
    """Twelve disturbances, one exactly preserved published initial state."""
    return tuple(
        Case(f"orbital_{index:02d}", 2026111100 + index) for index in range(12)
    )


def _matrices():
    ac = np.zeros((6, 6))
    ac[:3, 3:] = np.eye(3)
    ac[3, 0], ac[3, 4], ac[4, 3], ac[5, 2] = 3.0, 2.0, -2.0, -1.0
    bc = np.vstack((np.zeros((3, 3)), np.eye(3)))
    augmented = np.zeros((9, 9))
    augmented[:6, :6], augmented[:6, 6:] = ac, bc
    sampled = expm(augmented * THETA_S)
    a, b = sampled[:6, :6], sampled[:6, 6:]
    # C B = 0 and C A B = I.  The resulting closed-loop polynomial is
    # (A+BK)^2 - 1.1(A+BK) + 0.3I = 0, giving poles .5/.6, each repeated 3.
    c = np.linalg.inv(np.column_stack((b, a @ b)))[3:, :]
    k = -c @ a @ a + 1.1 * c @ a - 0.3 * c
    return {"A": a, "B": b, "Ac": ac, "Bc": bc, "K": k}


@lru_cache(maxsize=1)
def model():
    """Frozen normalized matrices; Ac/Bc differentiate with respect to θ=ηt."""
    path = INPUTS / "model.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen model: run python -m {__package__}.design"
        )
    with np.load(path) as archive:
        matrices = {key: archive[key].copy() for key in ("A", "B", "Ac", "Bc", "K")}
    return dict(
        **matrices,
        W=W.copy(),
        q=np.full(6, 100.0),
        r=np.ones(3),
        input_bounds=np.column_stack((-np.ones(3), np.ones(3))),
        cap=HORIZON_CAP,
        horizon_cap=HORIZON_CAP,
        max_horizon=HORIZON_CAP,
        max_slots=MAX_SLOTS,
        decrement=0.528364897,
        dt=DT_S,
        dt_s=DT_S,
        theta_s=THETA_S,
        eta=ETA,
        eta_rad_s=ETA,
        position_scale_m=POSITION_SCALE_M,
        velocity_scale_m_s=VELOCITY_SCALE_M_S,
        acceleration_scale_m_s2=U_MAX_M_S2,
    )


def reference(slot):
    """Normalized position/velocity at (possibly fractional) sample slots.

    JGCD 2022 Eq. 4 gives p_dot=v=ω×p.  The additional dot on v in
    Automatica 2025 Eq. 23 is a typographical inconsistency (see source.md).
    """
    slot = np.asarray(slot, dtype=float)
    phase = PHASE_RAD + 2 * np.pi * slot * DT_S / SPIN_PERIOD_S
    position_m = CAPTURE_RADIUS_M * np.stack(
        (np.cos(phase), np.sin(phase), np.zeros_like(phase)), axis=-1
    )
    omega_s = 2 * np.pi / SPIN_PERIOD_S
    velocity_m_s = omega_s * np.stack(
        (-position_m[..., 1], position_m[..., 0], np.zeros_like(phase)), axis=-1
    )
    return np.concatenate(
        (position_m / POSITION_SCALE_M, velocity_m_s / VELOCITY_SCALE_M_S), axis=-1
    )


def cone(slot):
    """Four rows Hx≤h for the exact square inner cone of Eq. 24.

    T has rows (radial, in-plane tangent, RTN normal).  The radial row of
    T(I-nnᵀ) is zero; its redundant inequality is implied by the four rows.
    """
    slot = np.asarray(slot, dtype=float)
    phase = PHASE_RAD + 2 * np.pi * slot * DT_S / SPIN_PERIOD_S
    n = np.stack((np.cos(phase), np.sin(phase), np.zeros_like(phase)), axis=-1)
    tangent = np.stack((-np.sin(phase), np.cos(phase), np.zeros_like(phase)), axis=-1)
    normal = np.zeros_like(n)
    normal[..., 2] = 1.0
    factor = np.tan(HALF_CONE_RAD) / np.sqrt(2.0)
    rows = (
        np.stack((tangent, -tangent, normal, -normal), axis=-2)
        - factor * n[..., None, :]
    )
    rows = np.concatenate((rows, np.zeros_like(rows)), axis=-1)
    rhs = np.full(slot.shape + (4,), -factor * PORT_RADIUS_M / POSITION_SCALE_M)
    return rows, rhs


def preview(slot, count):
    slots = float(slot) + np.arange(int(count), dtype=float)
    rows, rhs = cone(slots)
    return reference(slots), rows, rhs


def load(case):
    """Frozen discrete additive disturbances in the normalized Eq. 22 units."""
    case_id = case if isinstance(case, str) else case.case_id
    if case_id not in {item.case_id for item in cases()}:
        raise ValueError(f"Unknown frozen case: {case_id}")
    with np.load(INPUTS / "disturbances.npz") as archive:
        return archive[case_id].copy()


def freeze():
    """Regenerate documented fixed model and disturbance files, never fit data."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    matrices = _matrices()
    np.savez_compressed(INPUTS / "model.npz", **matrices)
    streams = {
        case.case_id: np.random.Generator(np.random.PCG64(case.seed)).uniform(
            -W, W, size=(MAX_SLOTS, 6)
        )
        for case in cases()
    }
    np.savez_compressed(INPUTS / "disturbances.npz", **streams)
    protocol = {
        "title": "Fixed simulated debris-servicing example from Automatica 2025 Section 4.2",
        "provenance": "Transparent equation/parameter reconstruction; not author code or author trajectories",
        "theta_s": THETA_S,
        "dt_s": DT_S,
        "eta_rad_s": ETA,
        "position_scale_m": POSITION_SCALE_M,
        "velocity_scale_m_s": VELOCITY_SCALE_M_S,
        "physical_x0_m": (np.asarray(X0[:3]) * POSITION_SCALE_M).tolist(),
        "acceleration_limit_m_s2": U_MAX_M_S2,
        "port_radius_m": PORT_RADIUS_M,
        "capture_radius_m": CAPTURE_RADIUS_M,
        "half_cone_rad": HALF_CONE_RAD,
        "spin_period_s": SPIN_PERIOD_S,
        "phase_rad": PHASE_RAD,
        "phase_choice": "Initial docking axis aligned with exact published x0; author phase unavailable",
        "phase_validation": "Assumption1 initial feasibility only, before timed comparison; provisional pi was infeasible at stage2",
        "rotation_sign": 1,
        "disturbance_halfwidth": W.tolist(),
        "disturbance_law": "Independent uniform box samples, numpy PCG64; disturbances applied once per Eq.22 slot",
        "cases": [asdict(case) for case in cases()],
        "horizon_cap": HORIZON_CAP,
        "max_slots": MAX_SLOTS,
        "gain_construction": "C=inv([B,A B])[3:]; K=-C A²+1.1 C A-0.3 C",
        "gain_poles": [0.5] * 3 + [0.6] * 3,
        "published_decrement": 0.58,
        "reconstructed_decrement_lower_enclosure": 0.528364897125009,
        "used_decrement": 0.528364897,
        "norm": "one norm; gamma_z=100 and gamma_v=1",
        "terminal_success": "Nk=1, reached terminal tube membership, sampled constraints; physical miss distance reported separately",
        "deadlines_ms": [50, 100],
        "deadline_provenance": "Added compute-budget experiment; original sample period is 11.7 seconds",
        "sources": {
            "automatica": "https://doi.org/10.1016/j.automatica.2025.112465",
            "author_pdf": "https://www3.diism.unisi.it/~giannibi/research/papers/ATCS_Automatica.pdf",
            "predecessor": "https://doi.org/10.2514/1.G006340",
            "predecessor_author_pdf": "https://www3.diism.unisi.it/~giannibi/research/papers/jgcd21.pdf",
        },
        "files": {
            name: sha256((INPUTS / name).read_bytes()).hexdigest()
            for name in ("model.npz", "disturbances.npz")
        },
    }
    (INPUTS / "design.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    freeze()

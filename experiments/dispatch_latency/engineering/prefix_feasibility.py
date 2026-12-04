"""Offline work-potential arithmetic, not a native timing or solver experiment.

Read the preceding campaign's first balanced pass, reconstruct its affine
models using the pinned symbolic Euler dynamics, and diagnose prefix bounds.
No OCP/QP solver or closed-loop experiment is run; numerical sources are unchanged.
NumPy's reduction order differs from the native C implementation; these
numbers are not directed-rounding certificates for use in a controller.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import backend
from experiments.nonlinear_screen import bounds

ROOT = Path(__file__).resolve().parents[3]


def rebuild(sample, plan, linearize):
    controls = np.asarray(plan["initial_controls"])
    x0 = np.asarray(sample["state"])
    x = x0.copy()
    A, B, d = [], [], []
    for u in controls:
        nxt, a, b = (np.asarray(v) for v in linearize(x, u))
        nxt = nxt.reshape(-1)
        A.append(a); B.append(b); d.append(nxt-a@x-b@u)
        x = nxt
    case = backend.case_for(len(controls))
    return bounds.LocalQuadraticModel(np.array(A), np.array(B), np.array(d),
        x0, backend.GOAL, case.q, case.r, case.qf, case.umin, case.umax,
        plan["planner_time_price"])


def free_prefix(model):
    """b[t] minimizes only running stages 0..t-1, with no terminal cost."""
    n = len(model.q)
    sq = np.sqrt(model.q)
    C = np.zeros((n, n)); mu = model.x0.copy(); values = [0.]
    for A, B, d in zip(model.A, model.B, model.d):
        S = np.eye(n)+sq[:, None]*C*sq[None, :]
        e = sq*(model.goal-mu)
        z = np.linalg.solve(S, e)
        values.append(values[-1]+.5*float(e@z))
        posterior_mu = model.goal-z/sq
        posterior_C = (np.eye(n)-np.linalg.solve(S, np.eye(n)))/sq[:, None]/sq[None, :]
        posterior_C = .5*(posterior_C+posterior_C.T)
        C = A@posterior_C@A.T+(B/model.r)@B.T
        C = .5*(C+C.T)
        mu = A@posterior_mu+d
    return np.asarray(values)


def diagnose(source):
    import casadi as ca
    x, u, nxt = backend.symbolic_dynamics()
    linearize = ca.Function("prefix_diagnostic", [x, u],
        [nxt, ca.jacobian(nxt, x), ca.jacobian(nxt, u)])
    rows = []; counts = Counter(); exceptions = []; unique_states = set()
    with gzip.open(source, "rt") as handle:
        for line_index, line in enumerate(handle):
            if line_index >= 144:
                break
            record = json.loads(line)
            sample, plan = record["sample"], record["paces"]
            if sample["cycle"] != 0:
                continue
            unique_states.add(tuple(sample["state"]))
            trace = plan["search_trace"][0]
            solved = {s["N"]: s for s in trace["solved"]}
            if trace["order"][:2] != [30, 40] or trace["frontloaded_free_pass"]:
                raise ValueError("Archived initial search differs from the diagnosed population")
            model = rebuild(sample, plan, linearize)
            b = free_prefix(model)
            hs = trace["horizons"]
            U30, U40 = solved[30]["J"], solved[40]["J"]
            def first_cross(upper, grid):
                guard = 1e-7*max(1., abs(upper))
                for t in range(model.cap):
                    next_h = min(h for h in hs if h > t) if grid else t+1
                    if b[t]+model.price*next_h > upper+guard:
                        return t
                return None
            seed = np.asarray(solved[40]["controls"])
            X = bounds.rollout(model, seed)
            y = bounds.adjoint_witness(model, X)
            yp = bounds.adjoint_witness(model, X, prefix=True)
            D = bounds.horizon_dual(model, 40, y)
            prefix = bounds.prefix_dual(model, 40, y)
            prefix_adjoint = bounds.prefix_dual(model, 40, yp)
            mask = (seed >= model.umax-2e-5) | (seed <= model.umin+2e-5)
            faces = [e for e in trace["bound_evaluations"] if e["kind"] == "face"]
            counts["requests"] += 1
            if not faces:
                counts["no_face_requests"] += 1
            else:
                same = True
                for e in faces:
                    for h, c, solves in zip(e["horizons"], e["active_faces"], e["riccati_solves_by_horizon"]):
                        counts["face_targets"] += 1
                        counts["face_solves"] += solves
                        counts["face_stages"] += solves*h
                        if solves == 1 and c == int(mask[:h].sum()):
                            counts["common_mask_singlepass_targets"] += 1
                        else:
                            same = False
                            exceptions.append({"case_id": sample["case_id"], "N": h,
                                "active_faces": c, "seed_faces": int(mask[:h].sum()), "passes": solves})
                counts["all_face_targets_common_onepass_requests"] += same
            rows.append({"case_id": sample["case_id"], "start_id": sample["start_id"],
                "input_sha256": sample["input_sha256"], "timing_order": record["timing_order"],
                "candidate_order": trace["order"], "selected_horizon": trace["selected_horizon"],
                "U30": U30, "U40": U40, "free_prefix_curve": b.tolist(),
                "first_cross_U30_unit": first_cross(U30, False),
                "first_cross_U30_grid": first_cross(U30, True),
                "first_cross_U40_grid": first_cross(U40, True),
                "b59_plus60_minus_U30": float(b[59]+60*model.price-U30),
                "source_Qf_dual_gap": U40-D,
                "same_y_prefix_loss": U40-prefix,
                "new_W_adjoint_prefix_loss": U40-prefix_adjoint,
                "same_y_prefix_excluded_horizons": [h for h in hs if h > 40 and
                    prefix+(h-40)*model.price > U40+1e-7*max(1., abs(U40))],
                "new_W_adjoint_excluded_horizons": [h for h in hs if h > 40 and
                    prefix_adjoint+(h-40)*model.price > U40+1e-7*max(1., abs(U40))]})
    if len(rows) != 48 or len({r["start_id"] for r in rows}) != 24:
        raise ValueError("Expected the 48 archived cycle-zero observations from 24 starts")
    def span(key):
        a = [r[key] for r in rows]
        return {"minimum": min(a), "median": float(np.median(a)), "maximum": max(a)}
    return {"scope": __doc__, "source": str(source.relative_to(ROOT)),
        "archive_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy_version": np.__version__, "casadi_version": ca.__version__,
        "observations": len(rows), "unique_states": len(unique_states),
        "U30_unit_crosses": sum(r["first_cross_U30_unit"] is not None for r in rows),
        "U30_grid_crosses": sum(r["first_cross_U30_grid"] is not None for r in rows),
        "U40_grid_cross_counts": dict(Counter(str(r["first_cross_U40_grid"]) for r in rows)),
        "b59_plus60_minus_U30": span("b59_plus60_minus_U30"),
        "source_Qf_dual_gap": span("source_Qf_dual_gap"),
        "same_y_prefix_loss": span("same_y_prefix_loss"),
        "new_W_adjoint_prefix_loss": span("new_W_adjoint_prefix_loss"),
        "prefix_transfer_excluding_any": sum(bool(r["same_y_prefix_excluded_horizons"]) for r in rows),
        "recomputed_W_adjoint_excluding_any": sum(bool(r["new_W_adjoint_excluded_horizons"]) for r in rows),
        "shared_face_work": dict(counts), "shared_face_exceptions": exceptions, "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
        default=ROOT/"experiments/refinement_latency/data/same_input/pairs.jsonl.gz")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.source.resolve())
    serialized = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()

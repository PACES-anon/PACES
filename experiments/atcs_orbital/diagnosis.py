"""Untimed, analytical diagnosis of the fixed orbital benchmark's failures.

No candidate LP is solved. A positive first-stage halfspace minimum rules out
every horizon N>=2; a separate terminal reach-box separator rules out N=1.
These are post-hoc certificates, distinct from the planner's SearchLimit status.
"""

import argparse
import gzip
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from . import design


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(folder):
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def cone_witness(state, slot, model):
    rows, rhs = design.cone(slot)
    residuals = rows @ np.asarray(state) - rhs
    facet = int(np.argmax(residuals))
    norm = float(np.linalg.norm(rows[facet, :3]))
    return {
        "sample": int(slot),
        "facet": facet,
        "normalized_residual": float(residuals[facet]),
        "signed_plane_distance_m": float(
            residuals[facet] * model["position_scale_m"] / norm
        ),
        "halfspace_row": rows[facet].tolist(),
        "halfspace_rhs": float(rhs[facet]),
    }


def infeasibility_witness(query, model, tolerance):
    """Necessary-condition separators for the C1 problem with empty history."""
    if query["history"] is not None:
        raise ValueError(
            "This fixed-input certificate requires terminal equality (empty history)"
        )
    slot = int(query["slot"])
    state = np.asarray(query["observation"])
    bounds = model["input_bounds"]
    center = bounds.mean(axis=1)
    radius = np.diff(bounds, axis=1)[:, 0] / 2
    drift = model["A"] @ state
    rows, rhs = design.cone(slot + 1)
    support_w = abs(rows) @ model["W"]
    coefficients = rows @ model["B"]
    minimum = (
        rows @ drift
        + coefficients @ center
        - abs(coefficients) @ radius
        - rhs
        + support_w
    )
    facet = int(np.argmax(minimum))
    # Independent eight-corner check of the affine minimization over the input box.
    vertices = np.asarray(list(product(*bounds.tolist())))
    corner_values = rows @ drift + vertices @ coefficients.T - rhs + support_w
    corner_minima = corner_values.min(axis=0)
    if not np.allclose(minimum, corner_minima, atol=1e-12, rtol=1e-12):
        raise ValueError("Analytic halfspace minimum disagrees with input-box corners")
    reference = design.reference(slot + 1)
    reachable_center = drift + model["B"] @ center
    reachable_radius = abs(model["B"]) @ radius
    terminal_separation = abs(reference - reachable_center) - reachable_radius
    coordinate = int(np.argmax(terminal_separation))
    position_coordinate = int(np.argmax(terminal_separation[:3]))
    first_cone = float(minimum[facet])
    terminal_gap = float(terminal_separation[coordinate])
    # The margin is many orders above floating-point rounding and is also
    # required to exceed the archived physical-constraint checking tolerance.
    guard = max(float(tolerance), 1e-10)
    decisive = first_cone > guard and terminal_gap > guard
    return {
        "slot": slot,
        "time_s": slot * model["dt_s"],
        "original_solver_status": query["status"],
        "original_solver_reason": query.get("reason"),
        "observation": state.tolist(),
        "history": query["history"],
        "certificate_tolerance_normalized": guard,
        "all_integer_horizons_excluded": bool(decisive),
        "n_one": {
            "reason": "Terminal equality is outside a necessary one-step component reach box",
            "coordinate": coordinate,
            "target": float(reference[coordinate]),
            "reachable_center": float(reachable_center[coordinate]),
            "reachable_radius": float(reachable_radius[coordinate]),
            "positive_separation_normalized": terminal_gap,
            "position_coordinate": position_coordinate,
            "position_separation_m": float(
                terminal_separation[position_coordinate] * model["position_scale_m"]
            ),
        },
        "n_at_least_two": {
            "reason": "Every N>=2 imposes this same first-stage tightened cone halfspace",
            "formula": "min_u H(Ax+Bu)-b+support_W(H) = HAx-b+|H|W+HB*c-|HB|rho",
            "facet": facet,
            "halfspace_row": rows[facet].tolist(),
            "halfspace_rhs": float(rhs[facet]),
            "disturbance_support": float(support_w[facet]),
            "positive_minimum_normalized": first_cone,
            "positive_minimum_plane_distance_m": float(
                first_cone * model["position_scale_m"] / np.linalg.norm(rows[facet, :3])
            ),
            "corner_minimum_normalized": float(corner_minima[facet]),
        },
    }


def diagnose(data, out):
    data, out = Path(data), Path(out)
    model = design.model()
    repo = Path(__file__).resolve().parents[2]
    groups = {name: read(data / name) for name in ("immediate", "measured")}
    protocols = {
        name: json.loads((data / name / "protocol.json").read_text()) for name in groups
    }
    for name, protocol in protocols.items():
        for relative, expected in protocol["sources_sha256"].items():
            if (
                relative.endswith("design.py") or "/atcs_orbital/inputs/" in relative
            ) and digest(repo / relative) != expected:
                raise ValueError(
                    f"{name}: frozen design/source hash differs: {relative}"
                )
    tolerance = protocols["immediate"]["constraint_tolerance_normalized"]
    failures = []
    for episode in groups["immediate"]:
        witnesses = []
        for slot, state in enumerate(episode["sample_states"]):
            witness = cone_witness(state, slot, model)
            if witness["normalized_residual"] > tolerance:
                witness["is_terminal_sample"] = slot == episode["sample_steps"]
                witnesses.append(witness)
        if witnesses:
            last = episode["logs"][-1]
            nominal = cone_witness(last["states"][-1], episode["sample_steps"], model)
            failures.append(
                {
                    "case_id": episode["case_id"],
                    "method": episode["method"],
                    "terminal": episode["terminal"],
                    "terminal_branch": last["branch"],
                    "final_horizon": last["horizon"],
                    "terminal_set_member": episode["terminal_set_member"],
                    "nominal_terminal_cone": nominal,
                    "actual_cone_violations": witnesses,
                    "raw_input_violations": episode["input_violating_segments"],
                }
            )
    queries = {}
    for episode in groups["measured"]:
        for query in episode["logs"]:
            if query["status"] != "search_limit":
                continue
            identity = {key: query[key] for key in ("slot", "observation", "history")}
            key = sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            item = queries.setdefault(key, {"query": query, "records": []})
            item["records"].append(
                {
                    "case_id": episode["case_id"],
                    "method": episode["method"],
                    "order": episode["order"],
                    "budget_ms": episode["budget_ms"],
                    "prior_statuses": [
                        row["status"]
                        for row in episode["logs"]
                        if row["slot"] < query["slot"]
                    ],
                    "prior_delivered": sum(
                        row["delivered"]
                        for row in episode["logs"]
                        if row["slot"] < query["slot"]
                    ),
                }
            )
    certificates = []
    for key, item in queries.items():
        proof = infeasibility_witness(
            item["query"],
            model,
            protocols["measured"]["constraint_tolerance_normalized"],
        )
        proof.update(query_sha256=key, records=item["records"])
        certificates.append(proof)
    result = {
        "scope": "Untimed analytical diagnosis; original solver statuses are preserved",
        "data_sha256": {
            f"{name}/{filename}": digest(data / name / filename)
            for name in groups
            for filename in ("episodes.jsonl.gz", "protocol.json")
        },
        "source_sha256": digest(Path(__file__)),
        "model_sha256": digest(design.INPUTS / "model.npz"),
        "immediate": {
            "episodes": len(groups["immediate"]),
            "completed": sum(
                row["terminal"] == "completed" for row in groups["immediate"]
            ),
            "strict_success": sum(row["success"] for row in groups["immediate"]),
            "violating_episode_records": len(failures),
            "violating_unique_cases": sorted({row["case_id"] for row in failures}),
            "all_violations_terminal_only": all(
                w["is_terminal_sample"]
                for row in failures
                for w in row["actual_cone_violations"]
            ),
            "explanation": "Eq.9 imposes intermediate cone constraints at j=1,...,N-1, but does not impose that cone on the terminal zonotope",
            "witnesses": failures,
        },
        "measured": {
            "episodes": len(groups["measured"]),
            "initial_returns_all_valid_but_late": all(
                row["logs"][0]["status"] == "late" and "inputs" in row["logs"][0]
                for row in groups["measured"]
            ),
            "delivered_plans": sum(
                q["delivered"] for row in groups["measured"] for q in row["logs"]
            ),
            "search_limit_records": sum(
                len(item["records"]) for item in queries.values()
            ),
            "unique_search_limit_inputs": len(certificates),
            "all_horizon_infeasibility_certified": sum(
                p["all_integer_horizons_excluded"] for p in certificates
            ),
            "explanation": "Initial feasible plans miss the added deadlines; after zero-command fallback, the moving first-stage cone becomes unreachable. The analytical diagnosis is distinct from the solver's finite-cap SearchLimit result.",
            "certificates": certificates,
        },
        "limitations": [
            "The post-hoc certificates use the same frozen reconstructed model and missing-parameter choices, not unavailable author trajectories.",
            "The 50/100 ms budgets are additional deadlines; the paper's physical sampling period is 11.7 seconds.",
            "Two execution orders repeat each of 12 disturbance realizations and do not create 24 independent physical cases.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Folder containing immediate/ and measured/",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON file")
    args = parser.parse_args()
    result = diagnose(args.data, args.out)
    print(
        json.dumps(
            {
                "terminal_only_violations": result["immediate"][
                    "all_violations_terminal_only"
                ],
                "violating_cases": result["immediate"]["violating_unique_cases"],
                "all_horizon_certificates": result["measured"][
                    "all_horizon_infeasibility_certified"
                ],
                "unique_failed_inputs": result["measured"][
                    "unique_search_limit_inputs"
                ],
            },
            indent=2,
        )
    )

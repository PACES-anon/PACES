"""Development-input replay for certificate scheduling; not publication timing.

Only the eight original development starts are read.  The nominal model is
reconstructed outside the search timer; the complete candidate/certificate work
is inside it.  Final end-to-end timing remains the common closed-loop campaign.
"""
import argparse
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen.backend import NativeFlight, QpPool
from experiments.nonlinear_screen.controller import hover_gain, model_for, search as eager_search
from experiments.nonlinear_screen.native_bounds import NativeBounds
from experiments.horizon_policy.screening import search as previous_search
from experiments.tail_latency.screening import search
from experiments.tail_latency.screening_bounds import NativeBounds as FastBounds


def run(generated, price=None):
    source = Path(__file__).resolve().parents[3]/"horizon_policy/data/development/candidate_13"
    files = sorted(source.glob("episodes-*.jsonl.gz"))
    episodes = []
    for p in files:
        with gzip.open(p, "rt") as handle:
            for line in handle:
                item = json.loads(line)
                if item["phase"] == "primary":
                    if item["cohort"] != "development":
                        raise ValueError("Engineering pilot may only read development inputs")
                    episodes.append(item)
    if len(episodes) != 16 or len({ep["start_id"] for ep in episodes}) != 8:
        raise ValueError("Expected the eight development starts, two conditions, primary order")
    native = NativeFlight(generated)
    horizons = tuple(range(30, 61, 5))
    pool = QpPool(horizons, generated, native=native)
    gain = hover_gain()
    tight = {"previous":NativeBounds(generated), "forward":FastBounds(generated,stop_on_exclusion=False), "stopped":FastBounds(generated)}
    rows = []
    policies = ("full", "previous", "forward", "stopped")
    for ep in episodes:
        for plan in ep["plans"]:
            x0 = physical.relative(np.array(plan["state"], float))+physical.GOAL
            nominal_u = np.asarray(plan["initial_controls"], float)
            model, _ = model_for(native, x0, nominal_u)
            if price is not None:
                model = replace(model, price=price)
            oracle = None
            for repeat in range(2):
                for policy in (policies if repeat == 0 else policies[::-1]):
                    # Each request owns a newly constructed immutable model.
                    # In particular, no free-bound cache survives the repeats.
                    current = replace(model)
                    started = perf_counter_ns()
                    fn = previous_search if policy == "previous" else search
                    found = fn(current, pool, horizons, plan["initial_horizon"],
                               "full" if policy == "full" else "paces", gain,
                               tight.get(policy), policy="lazy")
                    wall = perf_counter_ns()-started
                    digest = hashlib.sha256(found.solution["raw_controls"].tobytes()).hexdigest()
                    answer = (found.horizon, found.solution["J"], digest)
                    if oracle is None:
                        oracle = answer
                    if oracle != answer:
                        raise AssertionError((ep["case_id"], plan["cycle"], policy, oracle, answer))
                    trace = found.trace
                    bound_calls = trace["bound_evaluations"]
                    rows.append({"case_id": ep["case_id"], "cycle": plan["cycle"],
                                 "repeat": repeat, "policy": policy,
                                 "source_horizon": plan["initial_horizon"],
                                 "N": answer[0], "J": answer[1], "raw_U_sha256": digest,
                                 "wall_ns": wall, "certificate_ns": trace["certificate_ns"],
                                 "native_qp_ns": trace["native_qp_ns"],
                                 "solves": trace["candidate_solves"], "order": trace["order"],
                                 "excluded": len(trace["excluded"]),
                                 "forward_passes": sum(b.get("forward_counters", {}).get("forward_passes", 0) for b in bound_calls),
                                 "face_riccati_solves": sum(b.get("riccati_solves", 0) for b in bound_calls),
                                 "adjoint_calls": sum(b.get("kind") == "adjoint" for b in bound_calls),
                                 "certificate_failures": trace["certificate_failures"]})
    summary = {}
    for group, selected in (("all", rows), ("cold", [r for r in rows if r["cycle"] == 0]),
                            ("warm", [r for r in rows if r["cycle"] != 0])):
        summary[group] = {}
        for policy in policies:
            keep = [r for r in selected if r["policy"] == policy]
            summary[group][policy] = {"queries": len(keep),
                **{key: float(np.percentile([r[key] for r in keep], pct))/1e6
                   for key, pct in (("wall_ns", 95), ("certificate_ns", 95), ("native_qp_ns", 95))},
                **{key: sum(r[key] for r in keep) for key in ("solves", "excluded", "forward_passes", "face_riccati_solves")}}
    return {"purpose": "Development-only same-input search microbenchmark, shared workstation",
            "model_construction_in_timer": False, "all_certificate_work_in_timer": True,
            "arrival_price": model.price,
            "same_input_all_horizon_objective_raw_controls_bitwise": True,
            "development_starts": len({ep["start_id"] for ep in episodes}),
            "source_files": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "native": native.metadata, "pool": pool.metadata, "bounds": {name:engine.metadata for name,engine in tight.items()},
            "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--price", type=float)
    args = parser.parse_args()
    result = run(args.generated, args.price)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result["summary"], indent=2))

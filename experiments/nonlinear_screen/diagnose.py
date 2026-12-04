"""Read-only decomposition of the archived fixed-N MPC campaign; no re-solving."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import design
from experiments.fixed_nmpc import run as prior


def quantiles(values):
    finite = [float(x) for x in values if x is not None and np.isfinite(x)]
    return {"count": len(finite), "minimum": min(finite) if finite else None,
                "p25": float(np.percentile(finite, 25)) if finite else None,
                "median": float(np.median(finite)) if finite else None,
                "p75": float(np.percentile(finite, 75)) if finite else None,
                "p95": float(np.percentile(finite, 95)) if finite else None,
                "maximum": max(finite) if finite else None}


def key(record):
    return tuple(record[k] for k in ("kind", "phase", "budget_ms", "cohort", "condition", "case_id", "mode"))


def executed_components(record):
    states = np.asarray(record["states"], dtype=float)
    motors = np.asarray(record["motors"], dtype=float)
    error = states[:-1] - prior.backend.GOAL
    error[:, 6:9] = (error[:, 6:9] + np.pi) % (2*np.pi)-np.pi
    stage = np.column_stack([.05*np.sum(error[:, start:start+3]**2*design.Q[start:start+3], axis=1)
                             for start in (0, 3, 6, 9)]
                            + [.05*np.sum((motors-prior.backend.MID)**2*design.R, axis=1)])
    names = ("position", "velocity", "attitude", "body_rate", "motor")
    total = {name:float(np.sum(stage[:, i])) for i, name in enumerate(names)}
    if not np.isclose(sum(total.values()), record["observed_stage_cost"], rtol=2e-13, atol=2e-8):
        raise AssertionError("Executed stage decomposition does not reproduce archived cost")
    end = prior.physical.relative(np.array(record["last_valid_state"]))
    terminal = {name:float(.5*np.sum(end[start:start+3]**2*design.QF[start:start+3]))
                for name, start in zip(names[:4], (0, 3, 6, 9), strict=True)}
    windows = []
    for start in range(0, design.TICKS, 200):
        rows = stage[start:start+200]
        windows.append(dict(start_s=start*.005, ticks=len(rows), cost=float(rows.sum()),
                            **{name:float(rows[:, i].sum()) for i, name in enumerate(names)}))
    return {"stage": total, "terminal": terminal, "windows": windows,
                "time_charge": design.PRICE*len(motors)*.005/.05}


def read_campaign(data):
    data = Path(data)
    manifest = json.loads((data/"manifest.json").read_text())
    for shard in manifest["archives"]:
        if prior.digest(data/shard["file"]) != shard["sha256"]:
            raise ValueError("Changed archived observations")
    audit = json.loads((data/"audit/verification.json").read_text())
    if not audit["verified"] or audit["manifest_sha256"] != prior.digest(data/"manifest.json"):
        raise ValueError("Missing matching archived replay audit")
    return manifest


def collect(base):
    episodes, requests, first = [], [], {}
    provenance = {}
    for kind in ("immediate", "measured"):
        data = Path(base)/kind
        read_campaign(data)
        provenance[kind] = prior.digest(data/"manifest.json")
        for record in prior.load_episodes(data):
            meta = {name:record[name] for name in ("phase", "budget_ms", "cohort", "condition", "case_id", "start_id", "mode")}
            meta["kind"] = kind
            component = executed_components(record)
            episode = meta | {"completed": record["completed"], "success": record["success"],
                                   "exit": record["exit"], "endpoint_errors": record["endpoint_errors"],
                                   "cost": record["observed_cost"], "components": component}
            timing = []
            for plan in record["plans"]:
                if plan["delivery_status"] == "busy":
                    continue
                r = meta | {name:plan.get(name) for name in (
                    "cycle", "T", "J", "common_rollout_J", "wall_ns", "backend_wall_ns", "elapsed_ns", "native_ns",
                    "certificate_ns", "solver_time_s", "iterations", "trajectory_defect", "warm_started", "warm_rollout_reset",
                    "delivery_status", "status", "iteration_limit", "converged", "error")}
                r["position_error"] = float(np.linalg.norm(np.array(plan["state"][:3])-prior.backend.GOAL[:3]))
                r["speed_error"] = float(np.linalg.norm(plan["state"][3:6]))
                r["attitude_error"] = float(np.linalg.norm(prior.physical.relative(np.array(plan["state"]))[6:9]))
                r["delay_ticks"] = (plan["scheduled_install_tick"]-plan["release_tick"]
                                    if "scheduled_install_tick" in plan else None)
                if "states" in plan:
                    r["predicted_terminal_position_error"] = float(np.linalg.norm(np.array(plan["states"][-1][:3])-prior.backend.GOAL[:3]))
                if "queue" in plan:
                    r["first_motor_deviation_norm"] = float(np.linalg.norm(np.array(plan["queue"][0])-prior.backend.MID))
                requests.append(r)
                timing.append({name:r[name] for name in ("cycle", "delay_ticks", "wall_ns", "delivery_status", "T", "trajectory_defect")})
                if plan["cycle"] == 0:
                    first[key(meta)] = {"queue": plan.get("queue"), "raw_queue": plan.get("raw_queue"), "J": plan.get("J"), "T": plan.get("T")}
            episode["timing"] = timing
            episodes.append(episode)
    return episodes, requests, first, provenance


def request_groups(requests):
    result = []
    for kind in ("immediate", "measured"):
        subset = [r for r in requests if r["kind"] == kind]
        phases = sorted({r["phase"] for r in subset})
        for phase in phases:
            for mode in design.ARMS:
                for segment, criterion in (("first", lambda r:r["cycle"] == 0), ("all", lambda r:True),
                                           ("late_3_to_4s", lambda r:r["cycle"] >= 15)):
                    rows = [r for r in subset if r["phase"] == phase and r["mode"] == mode and criterion(r)]
                    timing = defaultdict(list)
                    for r in rows:
                        wall = r["wall_ns"]*1e-6
                        inner = r["elapsed_ns"] if mode == "paces" else r["backend_wall_ns"]
                        timing["wall_ms"].append(wall)
                        if inner is not None:
                            timing["inner_ms"].append(inner*1e-6)
                            timing["outside_inner_ms"].append(wall-inner*1e-6)
                        for source, target, factor in (("native_ns", "native_ms", 1e-6), ("certificate_ns", "certificate_ms", 1e-6),
                                                       ("solver_time_s", "acados_solve_ms", 1e3)):
                            if r[source] is not None:
                                timing[target].append(r[source]*factor)
                        if r["solver_time_s"] is not None and inner is not None:
                            timing["backend_non_solver_ms"].append(inner*1e-6-r["solver_time_s"]*1e3)
                    result.append({"kind": kind, "phase": phase, "mode": mode, "segment": segment, "requests": len(rows),
                                       "horizon": quantiles([r["T"] for r in rows]),
                                       "position_error": quantiles([r["position_error"] for r in rows]),
                                       "motor_deviation": quantiles([r.get("first_motor_deviation_norm") for r in rows]),
                                       "timing": {k:quantiles(v) for k, v in timing.items()}})
    return result


def paces_cycles(requests):
    result = []
    for kind in ("immediate", "measured"):
        for condition in design.CONDITIONS:
            for cycle in range(design.RELEASES):
                rows = [r for r in requests if r["kind"] == kind and r["mode"] == "paces"
                        and r["condition"] == condition and r["cycle"] == cycle]
                result.append({"kind": kind, "condition": condition, "cycle": cycle, "count": len(rows),
                                   "horizon": quantiles([r["T"] for r in rows]), "minimum_horizon": sum(r["T"] == 6 for r in rows),
                                   "time_only_certifies_minimum": sum(r["T"] == 6 and r["J"] < 7*design.PRICE for r in rows),
                                   "position_error": quantiles([r["position_error"] for r in rows]),
                                   "speed_error": quantiles([r["speed_error"] for r in rows]),
                                   "objective": quantiles([r["J"] for r in rows])})
    return result


def cost_pairs(episodes):
    lookup = {key(e):e for e in episodes}
    result = []
    for e in episodes:
        if e["mode"] != "paces":
            continue
        for mode in ("fixed_affine", "nmpc_sqp"):
            other_key = (*key(e)[:-1], mode)
            other = lookup[other_key]
            if not e["completed"] or not other["completed"]:
                raise AssertionError("Cost diagnosis requires both complete physical trials")
            row = {name:e[name] for name in ("kind", "phase", "budget_ms", "cohort", "condition", "case_id", "start_id")}
            row.update(comparator=mode, paces_cost=e["cost"], comparator_cost=other["cost"], total_delta=e["cost"]-other["cost"],
                       position_error_delta=e["endpoint_errors"][0]-other["endpoint_errors"][0])
            for group in ("stage", "terminal"):
                for name, value in e["components"][group].items():
                    row[f"{group}_{name}_delta"] = value-other["components"][group][name]
            for left, right in zip(e["components"]["windows"], other["components"]["windows"], strict=True):
                row[f"seconds_{int(left['start_s'])}_{int(left['start_s'])+1}_delta"] = left["cost"]-right["cost"]
            result.append(row)
    return result


def rti_pairs(episodes, first):
    lookup = {key(e):e for e in episodes}
    pairs = []
    for e in episodes:
        if e["kind"] != "measured" or e["mode"] != "nmpc_rti" or e["phase"] != "primary":
            continue
        other_key = (e["kind"], "reverse", *key(e)[2:])
        other = lookup[other_key]
        original, reverse = first[key(e)], first[other_key]
        exact = original == reverse
        if not exact:
            raise AssertionError("Same initial RTI input did not produce identical complete first motor queue")
        by_cycle = {r["cycle"]:r for r in other["timing"]}
        differences = [{"cycle": r["cycle"], "primary_ticks": r["delay_ticks"], "reverse_ticks": by_cycle[r["cycle"]]["delay_ticks"]}
                       for r in e["timing"] if r["cycle"] in by_cycle and r["delay_ticks"] != by_cycle[r["cycle"]]["delay_ticks"]]
        pairs.append({"case_id": e["case_id"], "budget_ms": e["budget_ms"], "cohort": e["cohort"], "condition": e["condition"],
                          "primary_success": e["success"], "reverse_success": other["success"],
                          "primary_exit": e["exit"], "reverse_exit": other["exit"], "first_queue_exact": exact,
                          "primary_first_delay_ticks": e["timing"][0]["delay_ticks"], "reverse_first_delay_ticks": other["timing"][0]["delay_ticks"],
                          "first_differing_delay": differences[0] if differences else None})
    return pairs


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("experiments/fixed_nmpc/data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    episodes, requests, first, provenance = collect(args.data)
    result = {"archived_manifests": provenance, "request_segments": request_groups(requests),
                  "paces_cycles": paces_cycles(requests), "rti_order_pairs": rti_pairs(episodes, first),
                  "limitations": ["No controller re-solving or parameter selection performed", "P95 components do not add to total P95",
                               "PACES outside-inner time includes affine reconstruction and shared nonlinear validation",
                               "acados solve time excludes warm rollout, set/get and residual recomputation",
                               "Observed order/latency associations do not isolate a fixed 5 versus 10 ms causal effect"]}
    args.out.mkdir(parents=True)
    (args.out/"diagnosis.json").write_text(json.dumps(prior.safe_json(result), indent=2, allow_nan=False)+"\n")
    write_csv(args.out/"paired_cost_decomposition.csv", cost_pairs(episodes))
    write_csv(args.out/"requests.csv", requests)
    print(json.dumps({"episodes": len(episodes), "requests": len(requests), "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()

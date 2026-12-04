"""Paired original/new search implementations on the unchanged orbital task.

The nominal sample period is the paper's 11.7 s. Delayed installations split
that interval into two exact HCW transitions. The archived discrete disturbance
is injected at the end of each original sample, identically for both searches.
"""

import argparse
import gzip
import hashlib
import json
import platform
import warnings
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import OptimizeWarning, linprog

from ..atcs_orbital.planner import InfeasiblePlan, SearchLimit
from ..atcs_orbital.planner import Planner as OriginalPlanner
from ..atcs_recovery.isolation import probe
from ..cross_task.design import digest
from . import design

METHODS = ("legacy_atcs", "legacy_screen", "atcs", "screen")
BUDGETS = (50, 100)
ORDERS = ("primary", "reverse")
INSTALL_QUANTUM_S = 0.005
NOMINAL_TOL = 1e-7
MEMBERSHIP_TOL = 1e-9
CONSTRAINT_TOL = 1e-7


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    temporary.replace(path)


def make_planner(method):
    if method in ("legacy_atcs", "legacy_screen", "exhaustive"):
        return OriginalPlanner(design.model(), mode=method.removeprefix("legacy_"))
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    from .planner import Planner

    return Planner(design.model(), mode=method)


def schedule(cases=None, methods=METHODS):
    first = []
    for i, case in enumerate(design.cases() if cases is None else cases):
        for j, budget in enumerate(BUDGETS if i % 2 == 0 else BUDGETS[::-1]):
            shift = (i + j) % len(methods)
            modes = methods[shift:] + methods[:shift]
            if (i + j) % 2:
                modes = modes[::-1]
            first.extend((case, mode, budget) for mode in modes)
    return [
        (order, *item)
        for order, seq in (("primary", first), ("reverse", reversed(first)))
        for item in seq
    ]


def history(planner):
    p = planner.previous
    return (
        None
        if p is None
        else {
            "horizon": int(p.horizon),
            "objective": float(p.objective),
            "generators": p.generators.tolist(),
        }
    )


@lru_cache(maxsize=64)
def _transition(seconds):
    model = design.model()
    matrix = np.zeros((9, 9))
    matrix[:6, :6] = model["Ac"]
    matrix[:6, 6:] = model["Bc"]
    out = expm(matrix * model["eta_rad_s"] * seconds)
    return out[:6, :6], out[:6, 6:]


def transition(model, seconds):
    """Exact zero-order-hold normalized HCW transition over physical seconds."""
    return _transition(round(float(seconds), 12))


def packed(plan):
    return {
        "horizon": int(plan.horizon),
        "objective": float(plan.objective),
        "inputs": plan.inputs.tolist(),
        "states": plan.states.tolist(),
        "generators": plan.generators.tolist(),
        "branch": plan.branch,
        "solved_lps": int(plan.solved_lps),
        "unreachable": int(plan.unreachable),
        "cost_skips": int(plan.cost_skips),
        "suffix_skips": int(plan.suffix_skips),
        "certified_horizon_limit": int(plan.certified_horizon_limit),
        "global_horizon_certified": bool(plan.global_horizon_certified),
        "diagnostics": getattr(plan, "diagnostics", {}),
    }


def validate(plan, model, state):
    n = plan.horizon
    if plan.inputs.shape != (n, 3) or plan.states.shape != (n + 1, 6):
        raise ValueError("Bad state or control queue dimensions")
    if (
        not np.isfinite(plan.objective)
        or not np.isfinite(plan.inputs).all()
        or not np.isfinite(plan.states).all()
        or np.max(abs(plan.states[0] - state)) > 1e-7
        or np.max(abs(plan.inputs)) > 1 + 1e-7
        or np.max(
            abs(
                plan.states[1:]
                - plan.states[:-1] @ model["A"].T
                - plan.inputs @ model["B"].T
            )
        )
        > 1e-7
    ):
        raise ValueError("Nominal acceleration queue failed common validation")


def propose(planner, model, state, slot):
    start = perf_counter_ns()
    observation = state.copy()
    previous = history(planner)
    try:
        plan = planner.plan(observation, *design.preview(slot, model["cap"] + 1))
        validate(plan, model, observation)
        queue = packed(plan)
        outcome, reason = "accepted", None
    except (InfeasiblePlan, SearchLimit) as exc:
        plan, queue = (
            None,
            {
                key: int(getattr(exc, key, 0))
                for key in ("solved_lps", "unreachable", "cost_skips", "suffix_skips")
            },
        )
        queue["diagnostics"] = getattr(exc, "diagnostics", {})
        outcome = "infeasible" if isinstance(exc, InfeasiblePlan) else "search_limit"
        reason = str(exc)
    elapsed = perf_counter_ns() - start
    return {
        "slot": slot,
        "observation": observation.tolist(),
        "history": previous,
        "elapsed_ns": elapsed,
        "latency_ms": elapsed / 1e6,
        "status": outcome,
        "reason": reason,
        "delivered": False,
        **queue,
    }, plan


def command(model, queue, slot, state, offset_s=0.0):
    if queue is None:
        return np.zeros(3), "empty"
    index = slot - queue["slot"]
    if index < 0:
        raise ValueError("A future queue was dispatched")
    if index >= queue["horizon"]:
        return np.zeros(3), "expired"
    nominal_u = np.asarray(queue["inputs"][index])
    nominal_x = np.asarray(queue["states"][index])
    if offset_s:
        a, b = transition(model, offset_s)
        nominal_x = a @ nominal_x + b @ nominal_u
    return nominal_u + model["K"] @ (state - nominal_x), "active"


def terminal_membership(error, generators):
    generators = np.asarray(generators, dtype=float).reshape(6, -1)
    if not generators.shape[1]:
        return bool(np.max(abs(error)) <= MEMBERSHIP_TOL)
    # Scale rows so HiGHS feasibility tolerance is not larger than the small position tube.
    scale = np.maximum(np.sum(abs(generators), axis=1), MEMBERSHIP_TOL)
    # HiGHS uses a process-global scheduler. Untimed membership checks must use
    # the same single-thread configuration as the candidate planning LPs.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=OptimizeWarning,
            message=r"Unrecognized options detected: .*threads.*parallel.*",
        )
        result = linprog(
            np.zeros(generators.shape[1]),
            A_ub=np.vstack((generators / scale[:, None], -generators / scale[:, None])),
            b_ub=np.r_[
                (error + MEMBERSHIP_TOL) / scale, (-error + MEMBERSHIP_TOL) / scale
            ],
            bounds=(-1, 1),
            method="highs",
            options={
                "threads": 1,
                "parallel": False,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
    if result.status not in (0, 2):
        raise RuntimeError(f"Terminal membership LP failed: {result.message}")
    return bool(result.success)


def cone_violation(model, state, slot):
    h, b = design.cone(slot)
    return float(np.max(h @ state - b, initial=0))


def episode(case, mode, budget, order, planner, archive=None, immediate=False):
    model = design.model()
    dt = model["dt_s"]
    ceiling = int(model["max_slots"])
    loads = design.load(case)
    planner.reset()
    state = np.asarray(case.x0, dtype=float).copy()
    queue = None
    logs, segments, raw_segments, states = [], [], [], [state.copy()]
    busy_until = 0.0
    terminal = "time_limit"
    nbar = None
    state_excess = []
    input_excess = []
    final_generators = None
    for slot in range(ceiling):
        t = slot * dt
        old_u, old_kind = command(model, queue, slot, state)
        if busy_until > t:
            row = {
                "slot": slot,
                "status": "busy",
                "elapsed_ns": None,
                "latency_ms": None,
                "delivered": False,
            }
            plan = None
        elif archive is not None:
            row = dict(archive["logs"][slot])
            if (
                row["status"] == "busy"
                or np.max(abs(state - row["observation"])) > 1e-9
            ):
                raise ValueError("Replay differs at planning input")
            plan = None
            row["status"] = "accepted" if "inputs" in row else row["status"]
            row["delivered"] = False
        else:
            row, plan = propose(planner, model, state, slot)
        row["prior_queue_age_samples"] = None if queue is None else slot - queue["slot"]
        row["fallback_status"] = old_kind
        logs.append(row)
        if row["status"] == "search_limit":
            terminal = "search_limit"
            break
        elapsed = (row["elapsed_ns"] or 0) / 1e9
        busy_until = max(busy_until, t + elapsed)
        valid = "inputs" in row
        timely = immediate or elapsed <= budget / 1000
        install = valid and timely and elapsed < dt
        if valid and not timely:
            row["status"] = "late"
        delay = (
            0.0
            if immediate
            else min(dt, np.ceil(elapsed / INSTALL_QUANTUM_S) * INSTALL_QUANTUM_S)
        )
        if not install:
            delay = dt
        if delay:
            a, b = transition(model, delay)
            before = state.copy()
            applied_u = np.clip(old_u, -1.0, 1.0)
            state = a @ state + b @ applied_u
            segments.append([t, delay, *before, *applied_u])
            raw_segments.append([t, delay, *old_u])
            input_excess.append(float(max(0, np.max(abs(old_u)) - 1)))
        if install:
            queue = row
            queue["delivered"] = True
            queue["install_s"] = t + delay
            if archive is None:
                planner.commit(plan)
            if queue["branch"] == "C1":
                nbar = queue["horizon"]
            new_u, _ = command(model, queue, slot, state, delay)
            a, b = transition(model, dt - delay)
            before = state.copy()
            applied_u = np.clip(new_u, -1.0, 1.0)
            state = a @ state + b @ applied_u
            segments.append([t + delay, dt - delay, *before, *applied_u])
            raw_segments.append([t + delay, dt - delay, *new_u])
            input_excess.append(float(max(0, np.max(abs(new_u)) - 1)))
        state += loads[slot]
        states.append(state.copy())
        state_excess.append(cone_violation(model, state, slot + 1))
        if install and row["horizon"] == 1:
            terminal = "completed"
            final_generators = np.column_stack(
                (np.asarray(row["generators"]).reshape(6, -1), np.diag(model["W"]))
            )
            break
        if not np.isfinite(state).all():
            terminal = "nonfinite"
            break
    count = len(states) - 1
    reference = design.preview(count, 1)[0][0]
    error = state - reference
    position_error = float(np.linalg.norm(error[:3]) * model["position_scale_m"])
    velocity_error = float(np.linalg.norm(error[3:]) * model["velocity_scale_m_s"])
    state_count = int(np.count_nonzero(np.asarray(state_excess) > CONSTRAINT_TOL))
    input_count = int(np.count_nonzero(np.asarray(input_excess) > CONSTRAINT_TOL))
    membership = (
        terminal_membership(error, final_generators)
        if final_generators is not None
        else False
    )
    success = bool(
        terminal == "completed" and membership and state_count == 0 and input_count == 0
    )
    trace = np.asarray(states)
    return {
        "case_id": case.case_id,
        "cohort": getattr(case, "cohort", "original"),
        "seed": getattr(case, "seed", None),
        "method": mode,
        "budget_ms": budget,
        "order": order,
        "immediate": immediate,
        "logs": logs,
        "terminal": terminal,
        "success": success,
        "sample_steps": count,
        "scheduled_opportunities": len(logs),
        "duration_s": count * dt,
        "nbar": nbar,
        "terminal_position_error_m": position_error,
        "terminal_velocity_error_m_s": velocity_error,
        "terminal_set_member": membership,
        "state_violating_samples": state_count,
        "input_violating_segments": input_count,
        "peak_state_violation": float(max(state_excess, default=0)),
        "peak_input_violation": float(max(input_excess, default=0)),
        "sample_states": trace.tolist(),
        "segments": segments,
        "raw_segments": raw_segments,
        "applied_input_violating_segments": int(
            sum(
                np.max(abs(np.asarray(segment[-3:]))) > 1 + CONSTRAINT_TOL
                for segment in segments
            )
        ),
        "peak_applied_input_violation": float(
            max(
                (
                    max(0.0, np.max(abs(np.asarray(segment[-3:]))) - 1)
                    for segment in segments
                ),
                default=0.0,
            )
        ),
        "trace_sha256": digest(trace),
    }


def sources():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    numerical = ("design.py", "planner.py", "backend.py", "bounds.py", "run.py")
    files = [here / name for name in numerical if (here / name).exists()]
    old = root / "experiments" / "atcs_orbital"
    files += [old / name for name in ("design.py", "planner.py", "run.py")]
    files += [
        root / "experiments" / "cross_task" / "planner.py",
        root / "experiments" / "atcs_quad" / "atcs.py",
    ]
    for directory in (here / "inputs", old / "inputs"):
        files += sorted(directory.glob("*.npz"))
        files += [directory / "design.json"]
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }


def verify_sources(folder, allow_source_mismatch=False):
    recorded = json.loads((folder / "protocol.json").read_text())["sources_sha256"]
    current = sources()
    changed = [
        key
        for key in sorted(set(recorded) | set(current))
        if recorded.get(key) != current.get(key)
    ]
    if changed and not allow_source_mismatch:
        raise ValueError(
            f"Frozen scientific source/input mismatch: {changed}. Use --allow-source-mismatch only for explicitly labelled compatibility replay."
        )
    return {
        "match": not changed,
        "changed_files": changed,
        "compatibility_override": allow_source_mismatch,
    }


def measure(
    folder,
    allocation=None,
    cpu=None,
    immediate=False,
    case_limit=None,
    cohort="all",
    methods=METHODS,
):
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "episodes.jsonl.gz").exists() or (
        folder / "episodes.partial.gz"
    ).exists():
        raise FileExistsError("Use a new output folder")
    allocation_start = probe(allocation)
    if cpu is not None and allocation_start["affinity"] != [cpu]:
        raise ValueError("Wrong CPU affinity")
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in METHODS for m in methods)
    ):
        raise ValueError("Select distinct known methods")
    selected_cases = design.cases(cohort)[:case_limit]
    meta = {
        "source": "orbital search optimization, unchanged public-paper task",
        "methods": list(methods),
        "cohort_selection": cohort,
        "sources_sha256": sources(),
        "allocation_start": allocation_start,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "immediate": immediate,
        "cases": [asdict(c) for c in selected_cases],
        "setup_ms": {},
        "model_cap": design.model()["cap"],
        "max_slots": design.model()["max_slots"],
        "sample_period_s": design.model()["dt_s"],
        "warmup": {},
        "timing_scope": "state copy, history, preview, planner, common nominal validation, queue serialization",
        "installation_quantum_s": INSTALL_QUANTUM_S,
        "validation_tolerance_normalized": NOMINAL_TOL,
        "membership_tolerance_normalized": MEMBERSHIP_TOL,
        "constraint_tolerance_normalized": CONSTRAINT_TOL,
        "deadline_policy": "discard late; continue accepted queue with Eq.4 feedback; zero if empty/expired",
        "history_policy": "retain last delivered (N,J,G); log stale age; no theorem claimed after missed delivery",
        "success_definition": "applied N=1, final membership in G plus W, zero sampled cone/raw requested input violations",
        "actuator_policy": "clip applied normalized acceleration to [-1,1]; count raw pre-limit excursions separately",
    }
    controllers = {}
    for method in methods:
        start = perf_counter_ns()
        controllers[method] = make_planner(method)
        meta["setup_ms"][method] = (perf_counter_ns() - start) / 1e6
    # A shared first-input warmup initializes backend and templates without installing a queue.
    for method in methods:
        warm, _ = propose(
            controllers[method], design.model(), np.asarray(design.cases()[0].x0), 0
        )
        meta["warmup"][method] = {
            k: warm[k] for k in ("status", "elapsed_ns", "solved_lps")
        }
        controllers[method].reset()
    jobs = (
        [("immediate", c, m, 0) for c in selected_cases for m in methods]
        if immediate
        else schedule(selected_cases, methods)
    )
    write_json(folder / "protocol.json", meta)
    with gzip.open(folder / "episodes.partial.gz", "wt") as f:
        for i, (order, c, m, b) in enumerate(jobs, 1):
            row = episode(c, m, b, order, controllers[m], immediate=immediate)
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()
            print(
                f"{i}/{len(jobs)} {c.case_id} {m} {b} {row['terminal']} {row['terminal_position_error_m']:.3f} m",
                flush=True,
            )
    meta["allocation_end"] = probe(allocation)
    write_json(folder / "protocol.json", meta)
    (folder / "episodes.partial.gz").rename(folder / "episodes.jsonl.gz")


def replay(folder, allow_source_mismatch=False):
    provenance = verify_sources(folder, allow_source_mismatch)
    protocol = json.loads((folder / "protocol.json").read_text())
    ctls = {m: make_planner(m) for m in protocol["methods"]}
    cases = {c.case_id: c for c in design.cases()}
    count, peak = 0, 0.0
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as f:
        for line in f:
            old = json.loads(line)
            row = episode(
                cases[old["case_id"]],
                old["method"],
                old["budget_ms"],
                old["order"],
                ctls[old["method"]],
                archive=old,
                immediate=old["immediate"],
            )
            a, b = np.asarray(row["sample_states"]), np.asarray(old["sample_states"])
            if a.shape != b.shape:
                raise ValueError("Replay length differs")
            for field in ("sample_states", "segments", "raw_segments"):
                actual, expected = np.asarray(row[field]), np.asarray(old[field])
                if actual.shape != expected.shape:
                    raise ValueError(f"Replay {field} shape differs")
                peak = max(peak, float(np.max(abs(actual - expected), initial=0)))
            if peak > 1e-9 or any(
                row[k] != old[k]
                for k in (
                    "success",
                    "terminal",
                    "terminal_set_member",
                    "state_violating_samples",
                    "input_violating_segments",
                )
            ):
                raise ValueError("Replay physical metrics differ")
            count += 1
    result = {
        "episodes": count,
        "peak_normalized_state_error": peak,
        "sources_sha256": sources(),
        "source_verification": provenance,
    }
    write_json(folder / "replay.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "immediate", "replay", "verify"))
    p.add_argument("--data", "--out", type=Path, required=True)
    p.add_argument("--allocation", type=Path)
    p.add_argument("--cpu", type=int)
    p.add_argument("--case-limit", type=int)
    p.add_argument("--allow-source-mismatch", action="store_true")
    p.add_argument("--cohort", choices=("original", "new", "all"), default="all")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    a = p.parse_args()
    if a.action in ("replay", "verify"):
        print(json.dumps(replay(a.data, a.allow_source_mismatch)))
    else:
        measure(
            a.data,
            a.allocation,
            a.cpu,
            immediate=a.action == "immediate",
            case_limit=a.case_limit,
            cohort=a.cohort,
            methods=tuple(a.methods),
        )

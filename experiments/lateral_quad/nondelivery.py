"""Classify measured on-time infeasible PACES releases and trace their installed queues."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..cross_task.design import frozen_model, write_json
from ..cross_task.planner import InfeasiblePlan, Planner
from ..cross_task.tasks import HOLD, PERIOD, PHYSICS_DT, TICKS, reference
from .controller import flat_reference, guidance_model, physical_observation
from .design import cohorts, preview
from .runner import TICK_NS

AXES = ("x", "z", "vx", "vz", "ax")


def diagnose(r, c, planner):
    x = physical_observation(
        SimpleNamespace(
            state=np.asarray(r["observation"]), actual=np.asarray(r["actual_pair"])
        )
    )
    bounds = planner.state_boxes[0]
    axes = [a for a, v, (lo, hi) in zip(AXES, x, bounds) if v < lo or v > hi]
    if axes:
        if r["reason"] != "State outside the common physical box":
            raise AssertionError("Observed guide-state violation did not match failure")
        return "guidance_envelope", axes
    ref = flat_reference(preview(c, r["slot"]))
    hist = r["history"]
    planner.reset()
    try:
        fresh = planner.plan(x, ref)
    except InfeasiblePlan:
        fresh = None
    if hist is None:
        if fresh is not None:
            raise AssertionError("Archived empty-history result differed")
        return "fresh_infeasible_without_history", []
    # Try every inherited candidate directly with the same LP. This bypasses all screens.
    h = hist["horizon"]
    gens = np.column_stack(
        (np.asarray(hist["generators"]).reshape(len(x), -1), planner.generators[h - 1])
    )
    gens = gens[:, np.any(gens != 0, axis=0)]
    if any(
        not p.empty and p.solve(x, ref, gens) is not None
        for p in planner.problems[: h - 1]
    ):
        raise AssertionError("Inherited C2 has a feasible candidate")
    if fresh is None:
        return "fresh_and_inherited_infeasible", []
    if fresh.objective <= hist["objective"] - planner.decrement:
        raise AssertionError("Fresh C1 should have passed cost decrease")
    return "fresh_feasible_decrement_failed_inherited_infeasible", []


def dispatch(e, c, w, counts):
    """Union interval from an infeasible return until the next installed queue or end."""
    ticks = np.arange(e["steps"])
    active = np.zeros(len(ticks), bool)
    prior = np.zeros(len(ticks), bool)
    expired = np.zeros(len(ticks), bool)
    full_regulation = np.zeros(len(ticks), bool)
    installed = [r for r in e["logs"] if r["delivered"]]
    for i, r in enumerate(installed):
        start = r["install_tick"]
        end = installed[i + 1]["install_tick"] if i + 1 < len(installed) else len(ticks)
        prior[start:end] = True
        expired[start:end] = ticks[start:end] >= (r["slot"] + r["horizon"]) * PERIOD
        # servo.c blends toward position regulation, independent of horizon expiration.
        pre = np.vstack((c.x0, w[:-1, :6]))[start:end]
        end_state = np.asarray(r["states"][-1])
        if max(abs(end_state[2:4])) <= 0.06:
            radius = np.max(
                np.column_stack(
                    (
                        np.abs(pre[:, :2] - end_state[:2]) / [0.38, 0.30],
                        np.abs(pre[:, 3:5]) / [0.65, 0.45],
                    )
                ),
                axis=1,
            )
            full_regulation[start:end] = radius <= 0.7
    for r in e["logs"]:
        if (
            r.get("error_kind") != "infeasible"
            or r["elapsed_ns"] > e["budget_ms"] * 1_000_000
        ):
            continue
        tick = r["slot"] * PERIOD + max(1, (r["elapsed_ns"] + TICK_NS - 1) // TICK_NS)
        next_install = next(
            (q["install_tick"] for q in installed if q["install_tick"] >= tick),
            len(ticks),
        )
        active[tick:next_install] = True
    inside = np.all(
        abs(w[:, :6] - reference(c, (ticks + 1) * PHYSICS_DT))
        <= frozen_model("rotor")["thresholds"],
        axis=1,
    )
    dwell = ticks >= TICKS - round(HOLD / PHYSICS_DT)
    if e["success"] != bool(
        e["steps"] == TICKS and e["terminal"] == "finished" and np.all(inside[dwell])
    ):
        raise ValueError("Archived dwell outcome disagrees with samples")
    counts.update(
        episodes=1,
        truncated_episodes=int(e["steps"] < TICKS),
        successful_episodes=int(e["success"]),
        episodes_with_infeasible_return=int(active.any()),
        dwell_ticks=int(dwell.sum()),
        all_recovery_interval_ticks=int(active.sum()),
        recovery_ticks_without_installed_queue=int((active & ~prior).sum()),
        recovery_ticks_on_unexpired_queue=int((active & prior & ~expired).sum()),
        recovery_ticks_on_expired_endpoint=int((active & expired).sum()),
        dwell_ticks_after_infeasible_return=int((active & dwell).sum()),
        dwell_ticks_after_failure_unexpired_queue=int(
            (active & dwell & prior & ~expired).sum()
        ),
        dwell_ticks_after_failure_expired_endpoint=int(
            (active & dwell & expired).sum()
        ),
        dwell_ticks_after_failure_full_local_regulation=int(
            (active & dwell & full_regulation).sum()
        ),
        dwell_violation_ticks_after_failure=int((active & dwell & ~inside).sum()),
    )


def run(data, out):
    groups = {}
    cache = {}
    planner = Planner(guidance_model(), "screen")
    cs = {c.case_id: c for cc in cohorts().values() for c in cc}
    with (
        gzip.open(data / "episodes.jsonl.gz", "rt") as f,
        np.load(data / "waveforms.npz", allow_pickle=False) as waves,
    ):
        for line in f:
            e = json.loads(line)
            if (e["method"], e["order"]) != ("screen", "primary"):
                continue
            c = cs[e["case_id"]]
            counts = groups.setdefault((e["cohort"], e["budget_ms"]), Counter())
            dispatch(e, c, waves[e["trace_sha256"]], counts)
            for r in e["logs"]:
                counts["submitted"] += int(r.get("elapsed_ns") is not None)
                counts["delivered"] += r["delivered"]
                if (
                    r.get("error_kind") != "infeasible"
                    or r["elapsed_ns"] > e["budget_ms"] * 1_000_000
                ):
                    continue
                counts["timely_infeasible"] += 1
                key = json.dumps(
                    [
                        c.case_id,
                        r["slot"],
                        r["history"],
                        r["observation"],
                        r["actual_pair"],
                    ],
                    separators=(",", ":"),
                )
                if key not in cache:
                    cache[key] = diagnose(r, c, planner)
                cause, axes = cache[key]
                counts[cause] += 1
                for axis in axes:
                    counts["outside_" + axis] += 1
    total = Counter()
    for counts in groups.values():
        for category in (
            "guidance_envelope",
            "fresh_and_inherited_infeasible",
            "fresh_infeasible_without_history",
            "fresh_feasible_decrement_failed_inherited_infeasible",
        ):
            counts.setdefault(category, 0)
        total.update(counts)
    result = {
        "scope": "Primary order of revised PACES for both budgets and cohorts",
        "distinct_failed_inputs": len(cache),
        "archive_sha256": hashlib.sha256(
            (data / "episodes.jsonl.gz").read_bytes()
        ).hexdigest(),
        "interval": "Union of physical ticks from an on-time infeasible return (rounded up to the next 5 ms tick) to the next installed plan or episode end.",
        "fresh": "Reset history and solve C1 on the same state, measured motor forces and frozen preview.",
        "inherited": "Directly solve each inherited fixed-horizon LP up to previous horizon minus one, with its archived generators. No screening.",
        "dwell": "Whether the archived six-state trajectory stayed within the unchanged final 0.5 s thresholds; this is observational.",
        "total": dict(total),
        "groups": [
            dict(cohort=co, budget_ms=b, **d) for (co, b), d in sorted(groups.items())
        ],
    }
    write_json(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(run(args.data, args.out)["total"]))

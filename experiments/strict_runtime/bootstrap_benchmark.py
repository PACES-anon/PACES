"""Development-only balanced paired comparison of baseline and compact free proposal generation."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import gc
from time import perf_counter_ns

import numpy as np

from experiments.certificate_budget.witness import (
    install_native_witnesses,
    release_native_witnesses,
)
from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen import bounds, controller
from experiments.runtime_tail.native_backend import NativeFlight
from experiments.shared_face.engineering.bounder import NativeBounds
from . import bootstrap
from .gc_probe import DEFAULT_DATA, ROOT, load_incident


def materialize(bounder, model, hs):
    """Include both objectives, full control trajectories and full multiplier sequences for all targets."""
    signature = hashlib.sha256()
    for h in hs:
        f, proxy, controls = bounder._free_cache[h]
        y = bounder.forward.multipliers[h]
        if controls.shape != (h, 4) or y.shape != (h, 12):
            raise ArithmeticError("The full native cache entry is incomplete")
        for value in (f, proxy, controls, y):
            signature.update(np.asarray(value, dtype="<f8").tobytes(order="C"))
    return signature.hexdigest()


def run(generated, passes):
    if not gc.isenabled():
        raise ValueError("This comparison requires ordinary enabled GC")
    data = json.loads((ROOT / "experiments/shared_face/inputs.json").read_text())
    _, _, archived, _ = load_incident(DEFAULT_DATA)
    starts = [
        dict(name=x["start_id"], x=x["x0"], previous=None, elapsed=0)
        for x in data["starts"]
        if x["cohort"] == "development"
    ]
    starts.append(
        dict(
            name="historical_warm_incident",
            x=archived["state"],
            previous=np.asarray(archived["previous_controls"]),
            elapsed=archived["elapsed_stages"],
        )
    )
    native = NativeFlight(generated, pointer_mode="address", output_mode="arrays")
    bounders = {
        arm: NativeBounds(
            generated,
            bound_engine="multirhs",
            stop_on_exclusion=True,
            pointer_mode="address",
        )
        for arm in ("original", "compact")
    }
    for bounder in bounders.values():
        if not install_native_witnesses(bounder):
            raise RuntimeError("Native witness unavailable")
    rows = []
    for i in range(passes):
        for j, trial in enumerate(starts):
            x = physical.relative(np.asarray(trial["x"])) + physical.GOAL
            u = controller.extend_controls(trial["previous"], 60, trial["elapsed"])
            state = native.rollout(x, u)
            a, b, d = native.linearize(state, u)
            case = native.case
            order = ["original", "compact"] if (i + j) % 2 == 0 else ["compact", "original"]
            hs = list(range(30 if trial["previous"] is None else 35, 61, 5))
            signatures = {}
            times = {}
            for arm in order:
                bounder = bounders[arm]
                m = bounds.LocalQuadraticModel(
                    a,
                    b,
                    d,
                    x,
                    physical.GOAL,
                    case.q,
                    case.r,
                    case.qf,
                    case.umin,
                    case.umax,
                    1.0,
                )
                start = perf_counter_ns()
                if arm == "compact":
                    bootstrap.populate(bounder, m, hs)
                else:
                    bounder.evaluate(m, hs, face_passes=0)
                times[arm] = perf_counter_ns() - start
                signatures[arm] = materialize(bounder, m, hs)
                release_native_witnesses(bounder)
            if len(set(signatures.values())) != 1:
                raise ArithmeticError(f"Different full proposal cache for {trial['name']}")
            rows.append(
                dict(
                    fixture=trial["name"],
                    cold=trial["previous"] is None,
                    order=order,
                    pass_index=i,
                    wall_ns=times,
                    cache_sha256=signatures["original"],
                )
            )
    summary = {}
    for label, cold in (("cold", True), ("incident", False)):
        subset = [row for row in rows if row["cold"] == cold]
        summary[label] = {
            arm: dict(
                zip(
                    ("median_ns", "p95_ns", "max_ns"),
                    np.quantile([r["wall_ns"][arm] for r in subset], [0.5, 0.95, 1]).tolist(),
                )
            )
            for arm in bounders
        }
    return dict(
        scope="Isolated free-proposal work on the local host; ordinary GC enabled. No candidate QP, search decision or SQP measured.",
        passes=passes,
        fixture_count=len(starts),
        matching=len(rows),
        summary=summary,
        rows=rows,
        python=sys.version,
        platform=platform.platform(),
        gc_threshold=gc.get_threshold(),
        source_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(bootstrap.__file__),
                Path(__file__).with_name("gc_probe.py"),
            )
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generated", type=Path, required=True)
    p.add_argument("--passes", type=int, default=12)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    if opts.out.exists() or opts.passes <= 0:
        raise ValueError("Fresh destination and positive pass count required")
    result = run(opts.generated, opts.passes)
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    with opts.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

"""Counterbalanced, same-input test of a frozen reach-bound selection rule."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import platform as host
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import clarabel
import numpy as np
import scipy

from experiments.multistep_reach import common, flight, inputs
from experiments.multistep_reach.run import input_key, write_csv
from . import gate
from .planner import Prepared, model_key
from .summarize import summarize


METHODS = ("full", "paces", "uncached", "always", "adaptive")
ROOT = Path(__file__).resolve().parents[2]


def check(case, plans):
    oracle = plans["full"]
    enabled = bool(plans["adaptive"]["reach_enabled"])
    expected = plans["always"] if enabled else plans["paces"]
    if plans["adaptive"]["K"] != expected["K"] or plans["uncached"]["K"] != plans["always"]["K"]:
        raise ValueError(f"{case.name}: changing only the implementation or gate changed its branch decision")
    values = np.array([oracle["candidates"][t] for t in range(case.first, case.cap+1)])
    future = np.minimum.accumulate(values[::-1])[::-1]
    errors = {}
    for method, plan in plans.items():
        if plan["T"] != oracle["T"] or plan["queue"].shape != oracle["queue"].shape:
            raise ValueError(f"{case.name}: {method} differs from the full horizon")
        abs_j = abs(plan["J"] - oracle["J"])
        abs_u = float(np.max(np.abs(oracle["queue"] - plan["queue"])))
        if abs_j > 1e-9 or abs_u > 1e-9 or plan["violation"] > 0:
            raise ValueError(f"{case.name}: {method} returned a different solution")
        for t, lower in plan["bounds"].items():
            minimum = future[t+1-case.first]
            if lower > minimum + 1e-8*max(1., abs(minimum)):
                raise ValueError(f"{case.name}: invalid {method} suffix bound at {t}")
        errors[method] = (abs_j, abs_u)
    return errors


def query(system, case, platform, method):
    if method == "uncached":
        result = common.plan(case, system.templates, platform, "reach")
        result.update(reach_enabled=True, gate_ms=0., cache_build_ms=0.)
        return result
    return system.plan(case, method, gate=gate.enable if method == "adaptive" else None)


def cold_pairs(out, records):
    groups = {}
    for platform, case in records:
        groups.setdefault((platform, model_key(case)), case)
    rows = []
    # Each first call starts with a fresh Prepared and uses the same x0 as its
    # immediate repeat. Report both the common QP setup and the reach setup.
    for (platform, _), case in groups.items():
        for repeat in range(3):
            instance = Prepared(case, platform)
            for state in ("first", "warm"):
                result = query(instance, case, platform, "always")
                rows.append(dict(case=case.name, input_sha256=input_key(case), repeat=repeat+1,
                                 state=state, qp_setup_ms=instance.setup_ms, T=result["T"], K=result["K"],
                                 **{k:result[k] for k in ("latency_ms","cache_build_ms","bound_ms")}))
    write_csv(out/"cold.csv", rows)


def run(out, frozen_inputs, repeats):
    if repeats < len(METHODS) or repeats % len(METHODS):
        raise ValueError("Choose a positive multiple of five rotations")
    if (out/"protocol.json").exists():
        raise FileExistsError(f"A completed timing batch already exists in {out}")
    if frozen_inputs is None:
        from .cases import heldout
        records = heldout()
    else:
        records = inputs.load(frozen_inputs)
    out.mkdir(parents=True, exist_ok=True)
    inputs.save(out/"inputs.npz", records)
    dev_keys = {input_key(c) for _, c in inputs.load(ROOT/"experiments/multistep_reach/data/inputs.npz")}
    keys = [input_key(case) for _, case in records]
    if len(set(keys)) != len(records) or dev_keys.intersection(keys):
        raise ValueError("Duplicate model observations in the evaluation or development set")

    cold_pairs(out, records)
    systems = {}
    for platform, case in records:
        identifier = platform, model_key(case)
        if identifier not in systems:
            prepared = Prepared(case, platform)
            systems[identifier] = prepared
            warm = replace(case, x0=.73*case.x0)
            for method in METHODS:
                query(prepared, warm, platform, method)
    rows = []
    for repeat in range(repeats):
        order = np.random.default_rng(810200 + repeat).permutation(len(records))
        for position, i in enumerate(order):
            platform, case = records[i]
            system = systems[platform, model_key(case)]
            offset = (int(i) + repeat) % len(METHODS)
            methods = METHODS[offset:] + METHODS[:offset]
            plans = {m:query(system, case, platform, m) for m in methods}
            errors = check(case, plans)
            group = "flight" if platform is flight else ("dock" if "dock" in case.name else "moving")
            for slot, method in enumerate(methods, start=1):
                result = plans[method]
                rows.append(dict(case=case.name, group=group, repeat=repeat+1, slot=slot,
                                 position=position, method=method, input_sha256=keys[i],
                                 enabled=int(result["reach_enabled"]), J_error=errors[method][0],
                                 queue_max_abs=errors[method][1],
                                 **{k:result[k] for k in ("T","K","qps","J","latency_ms",
                                                         "bound_ms","gate_ms","cache_build_ms","violation")}))
        write_csv(out/"requests.csv", rows)
        print(f"Finished {repeat+1}/{repeats} rotations on {len(records)} inputs.", flush=True)
    protocol = dict(inputs=len(records), methods=METHODS, repeats=repeats, machine=host.platform(),
                    python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                    clarabel=clarabel.__version__, threads=1)
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    summarize(out, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=len(METHODS))
    args = parser.parse_args()
    run(args.out, args.inputs, args.repeats)

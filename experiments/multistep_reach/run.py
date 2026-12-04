"""Run all three policies on paired observations with balanced request order."""

import argparse
import csv
from dataclasses import fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform as host
import sys

# Set before importing numerical libraries, including Accelerate on macOS.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import clarabel
import numpy as np
import scipy

from . import flight, scout
from . import inputs
from .common import Case, HorizonQPs, plan
from .summarize import summarize

POLICIES = ("full", "paces", "relaxed", "geometry", "reach")


def input_key(case):
    digest = sha256()
    for field in fields(Case):
        if field.name == "name":
            continue
        val = np.ascontiguousarray(getattr(case, field.name), dtype="<f8")
        digest.update(f"{field.name}:{val.shape};".encode())
        digest.update(val.tobytes())
    return digest.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_triplet(case, results):
    full = results["full"]
    if not results["reach"]["K"] <= results["paces"]["K"] <= case.cap:
        raise ValueError(f"{case.name}: inconsistent stage counts")
    for mode, result in results.items():
        if result["T"] != full["T"] or abs(result["J"] - full["J"]) > 1e-9:
            raise ValueError(f"{case.name}: {mode} did not return the full-scan decision")
        np.testing.assert_allclose(result["queue"], full["queue"], atol=1e-9, rtol=0)
        for t, lower in result["bounds"].items():
            future = min(full["candidates"][j] for j in range(t+1, case.cap+1))
            if lower > future + 1e-8*max(1., abs(future)):
                raise ValueError(f"{case.name}: invalid {mode} lower bound at stage {t}")


def run(out, repeats, frozen_inputs=None):
    if repeats < len(POLICIES) or repeats % len(POLICIES):
        raise ValueError("repeats must be a positive multiple of the number of policies")
    out.mkdir(parents=True, exist_ok=True)
    groups = inputs.live_cases() if frozen_inputs is None else inputs.load(frozen_inputs)
    inputs.save(out/"inputs.npz", groups)
    rows, traces = [], {}
    records = []
    # The stationary templates contain no observation or price. Share the same
    # object between the policies; Clarabel solver instances are always fresh.
    systems = {}
    for package, case in groups:
        template_fields = ("A", "B", "q", "qf", "r", "umin", "umax", "xmin", "xmax")
        key = (case.first, case.cap, *(getattr(case, f).tobytes() for f in template_fields))
        if key not in systems:
            systems[key] = HorizonQPs(case)
        records.append((package, case, systems[key], input_key(case)))
    for package in (flight, scout):
        _, case, system, _ = next(row for row in records if row[0] is package)
        # A disjoint warmup state uses the same layout and independent fresh QPs.
        warm = replace(case, x0=case.x0*.73)
        for method in POLICIES:
            plan(warm, system, package, method)
    for repeat in range(repeats):
        order = np.random.default_rng(20261110 + repeat).permutation(len(records))
        for position, idx in enumerate(order):
            package, case, system, digest = records[idx]
            offset = (int(idx) + repeat) % len(POLICIES)
            methods = POLICIES[offset:] + POLICIES[:offset]
            results = {}
            for slot, method in enumerate(methods):
                result = plan(case, system, package, method)
                results[method] = result
                group = "flight" if package is flight else ("dock" if "dock-" in case.name else "moving")
                rows.append(dict(case=case.name, group=group, input_sha256=digest, repeat=repeat+1,
                                 position=position, slot=slot+1, method=method,
                                 **{k:result[k] for k in ("T","K","qps","J","latency_ms","bound_ms","violation")}))
            check_triplet(case, results)
            if repeat == 0:
                traces[case.name] = dict(
                    input_sha256=digest, full=results["full"]["candidates"],
                    bounds={m: results[m]["bounds"] for m in POLICIES if m != "full"})
        print(f"Finished rotation {repeat+1}/{repeats} on {len(records)} paired inputs.", flush=True)
        write_csv(out/"requests.csv", rows)
    (out/"traces.json").write_text(json.dumps(traces, separators=(",", ":"), allow_nan=False)+"\n")
    protocol = dict(repeats=repeats, domains=len(records), policies=POLICIES,
                    platform=host.platform(), python=sys.version.split()[0], numpy=np.__version__,
                    scipy=scipy.__version__, clarabel=clarabel.__version__,
                    threads={k:os.environ[k] for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS",
                                                        "VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS")})
    (out/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("rerun/multistep_reach"))
    parser.add_argument("--repeats", type=int, default=len(POLICIES))
    parser.add_argument("--inputs", type=Path, help="Use an archived binary64 input bank.")
    args = parser.parse_args()
    run(args.out, args.repeats, args.inputs)

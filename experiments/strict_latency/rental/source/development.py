"""Premeasurement cold-start development probe on registered development starts.

This is not a formal result population. Every return is retained, and all
variable-horizon methods must agree bitwise. No controller parameter is fitted.
"""
import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from . import audit, run
from .factory import MODES
from experiments.certificate_closed_loop.campaign import snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--generated", type=Path)
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.passes < 1:
        raise ValueError("Fresh directory component and positive passes required")
    os.sched_setaffinity(0, {args.cpu})
    out = args.root / "campaigns" / args.name
    out.mkdir(parents=True, exist_ok=False)
    spec = run.read(args.root / "native-avx/worker_runtimes.json")["current"]
    config = run.declaration()["config"]
    starts = [s for s in run.read(run.INPUTS)["starts"] if s["cohort"] == "development"]
    samples = [{"state": s["x0"], "previous_controls": None, "elapsed_stages": 0,
                "start_id": s["start_id"]} for s in starts]
    sources = run.source_map()
    generated = args.generated or args.root / "generated" / args.name
    run.write(out / "registration.json", dict(role="development_only", config=config,
        samples=samples, passes=args.passes, modes=MODES, sources=sources,
        policy="No tuning; inspect implementation-only gains before formal freeze"))
    run.write(out / "resources_before.json", snapshot(args.cpu))
    workers, records, setup, closed = {}, [], {}, {}
    try:
        for mode in MODES:
            workers[mode] = run.Worker(spec, generated / mode,
                                      mode, config, args.root / "hop")
            setup[mode] = workers[mode].metadata
        run.write(out / "setup.json", setup)
        with gzip.open(out / "returns.jsonl.gz", "wt") as stream:
            for p in range(args.passes):
                for i in (range(len(samples)) if p % 2 == 0 else reversed(range(len(samples)))):
                    shift = (p+i) % len(MODES)
                    order = MODES[shift:] + MODES[:shift]
                    outputs = {mode: workers[mode].request(samples[i])["record"] for mode in order}
                    comparisons = {mode: audit.compare(outputs["full"], outputs[mode])
                                   for mode in ("previous_paces", "paces")}
                    row = dict(pass_index=p, fixture=i, order=order, sample=samples[i],
                               outputs=outputs, comparisons=comparisons)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    records.append(row)
                print("development pass", p+1, "complete", flush=True)
    finally:
        for mode, worker in workers.items():
            closed[mode] = worker.close()
        run.write(out / "closed.json", closed)
        run.write(out / "resources_after.json", snapshot(args.cpu))
    stats = {}
    for mode in MODES:
        rows = [r["outputs"][mode] for r in records]
        fields = {"wall_ms": [r["wall_ns"]*1e-6 for r in rows],
                  "gc_ms": [r["gc_collection_ns"]*1e-6 for r in rows]}
        for group in ("component_ns", "policy_component_ns"):
            names = sorted({key for r in rows for key in r.get(group, {})})
            for name in names:
                fields[group+"."+name] = [r.get(group, {}).get(name, 0)*1e-6 for r in rows]
        stats[mode] = {k: dict(zip(("median", "p95", "maximum"),
                                  np.quantile(v, [.5, .95, 1]).tolist())) for k, v in fields.items()}
        stats[mode].update(count=len(rows), errors=sum("error" in r for r in rows),
            first_request_by_5ms=sum("error" not in r and r["wall_ns"] <= 5_000_000 for r in rows))
    summary = dict(groups=len(records), bitwise=all(d["bitwise"] for r in records
        for d in r["comparisons"].values()), unchanged_sources=sources == run.source_map(),
        statistics=stats, actual_first_installation="not measured by this offline probe")
    run.write(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    if not summary["bitwise"] or not summary["unchanged_sources"]:
        raise RuntimeError("Development numerical identity failed")


if __name__ == "__main__":
    main()

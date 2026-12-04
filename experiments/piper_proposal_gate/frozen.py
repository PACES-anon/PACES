"""Replay the fixed three-planner crossover against an independent canonical full scan."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_direct_fallback import frozen as direct
from experiments.piper_direct_fallback import frontend, planner as previous
from experiments.piper_gate import frozen as registry
from experiments.piper_motion_tail import confirm_native, frozen as audit, second
from experiments.piper_no_gain import frozen as stats
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.frozen import inputs_from, read_lines, write_lines
from experiments.piper_transfer import screening
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import closed_loop, planner


SOLVERS = dict(full=previous.solve_full, gated=previous.solve, optimized=planner.solve)


def sources():
    names = set(direct.sources())
    names.update(str(path.relative_to(ROOT)) for path in
                 (Path(__file__), Path(planner.__file__), Path(closed_loop.__file__), closed_loop.DESIGN, Path(direct.__file__)))
    return {name: digest(ROOT / name) for name in sorted(names)}


def canonical_decisions(requests):
    decisions = []
    for i, inputs in enumerate(requests):
        plan, _ = screening.solve("full", inputs)
        check_queue(plan, inputs)
        decisions.append(dict(release=i, horizon=plan.horizon, objective=plan.objective,
                              commands=plan.commands.tolist(), scores=[c.objective for c in plan.candidates]))
    return decisions


def summarize(records, cohorts, decisions, calls, design):
    rounds = design["frozen_rounds"]
    with confirm_native.frozen_orders(rounds):
        report = audit.summarize(records, cohorts["registered_147"], decisions, calls)
    if any(r.get("native_dispatch") is not True for r in calls):
        raise ValueError("A timed return bypassed its specified frontend")
    if any(r["solved"] != len(records[r["release"]]["input"]["horizons"]) for r in calls if r["method"] == "full"):
        raise ValueError("Shared-frontend full scan omitted a horizon")
    results = {}
    for name, indices in cohorts.items():
        result = stats.comparisons(calls, indices, rounds)
        chosen = set(indices)
        rows = [r for r in calls if r["release"] in chosen]
        result["p95_us"] = {m:float(np.percentile([r["wall_ns"] for r in rows if r["method"] == m], 95)/1000)
                            for m in SOLVERS}
        feature_counts = [(sum(r["dual_proposals"] for r in rows if r["sweep"] == j and r["method"] == "optimized"),
                           sum(r["proposal_skips"] for r in rows if r["sweep"] == j and r["method"] == "optimized"))
                          for j in range(rounds)]
        if len(set(feature_counts)) != 1:
            raise ValueError(f"Proposal decisions changed between identical sweeps in {name}")
        result["paid_proposals_per_sweep"], result["declined_proposals_per_sweep"] = feature_counts[0]
        result["equivalence"] = closed_loop.classify_interval(result["optimized_minus_comparator"]["full"]["ci95_us"],
                                                             design["equivalence_margin_us"])
        results[name] = result
    report["cohorts"] = results
    return report


def run(folder, cpu, rounds):
    design = json.loads(closed_loop.DESIGN.read_text())
    if (rounds != design["frozen_rounds"] or design["bootstrap_draws"] != stats.DRAWS
            or design["bootstrap_seed"] != stats.SEED):
        raise ValueError("Use the registered number of sweeps and bootstrap design")
    start_env = resources(cpu)
    cert = second.require_native()
    confirm_native.check_build(cert)
    adapter = frontend.require_native()
    mode = confirm_native.numeric_mode()
    records, locked = registry.registered_inputs()
    cohorts = direct.registration(records, locked)
    requests = [inputs_from(r) for r in records]
    for m, solver in SOLVERS.items():
        registry.measure(m, requests[0], solver)
    calls = []
    with confirm_native.frozen_orders(rounds):
        for j,i,m in audit.schedule(len(requests)):
            _, row = registry.measure(m, requests[i], SOLVERS[m])
            calls.append(dict(**row,release=i,sweep=j))
    end_env = resources(cpu)
    confirm_native.numeric_mode()
    decisions = canonical_decisions(requests)
    report = summarize(records, cohorts, decisions, calls, design)
    write_lines(folder / "calls.jsonl.gz", calls)
    write_lines(folder / "decisions.jsonl.gz", decisions)
    save_json(folder / "summary.json", report)
    save_json(folder / "protocol.json", dict(rounds=rounds, cpu=cpu, start=start_env, end=end_env,
              methods=closed_loop.ENTRIES, certificate_build=cert, frontend_build=adapter, numeric_mode=mode,
              cohorts=cohorts, sources=sources(), archive_sha256=digest(registry.ARCHIVE),
              previous_calls_sha256=digest(direct.closed_loop.OLD_FROZEN / "calls.jsonl.gz"), registration=design,
              reference="Independent original canonical full scan, computed after all timed sweeps",
              timing="Release to validated queue copy, including all dispatch, certificate and QP work"))
    save_json(folder / "sha256.json", {n:digest(folder/n) for n in audit.FILES})


def verify(folder):
    if json.loads((folder/"sha256.json").read_text()) != {n:digest(folder/n) for n in audit.FILES}:
        raise ValueError("Frozen archive changed")
    design = json.loads(closed_loop.DESIGN.read_text())
    p = json.loads((folder/"protocol.json").read_text())
    records, locked = registry.registered_inputs()
    cohorts = direct.registration(records,locked)
    confirm_native.check_build(p["certificate_build"])
    if (p["registration"] != design or p["rounds"] != design["frozen_rounds"] or p["cohorts"] != cohorts
            or p["methods"] != closed_loop.ENTRIES or p["archive_sha256"] != digest(registry.ARCHIVE)
            or p["sources"] != sources() or p["frontend_build"]["source_sha256"] != digest(frontend.SOURCE)
            or p["previous_calls_sha256"] != digest(direct.closed_loop.OLD_FROZEN / "calls.jsonl.gz")):
        raise ValueError("Inputs, solver or registered protocol changed")
    result = summarize(records,cohorts,read_lines(folder/"decisions.jsonl.gz"),read_lines(folder/"calls.jsonl.gz"),design)
    if result != json.loads((folder/"summary.json").read_text()):
        raise ValueError("Cannot reproduce the frozen results")
    print(f"Verified all {result['calls']} timed horizon, objective and full-queue fingerprints and certified suffixes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    timed = commands.add_parser("run")
    timed.add_argument("--cpu", type=int, required=True)
    timed.add_argument("--rounds", type=int, default=96)
    timed.add_argument("--out", type=Path, required=True)
    commands.add_parser("verify").add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.data)
    else:
        if args.out.exists():
            parser.error("Specify a fresh output directory")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            folder = Path(tmp)/"frozen"
            folder.mkdir()
            run(folder, args.cpu, args.rounds)
            folder.rename(args.out)

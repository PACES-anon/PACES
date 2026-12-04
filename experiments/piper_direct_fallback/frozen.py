"""Time both full-scan baselines and both PACES gates on identical frozen PiPER inputs."""
import argparse
from contextlib import contextmanager
from functools import partial
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.piper_gate import frozen as registry
from experiments.piper_motion_tail import confirm_native, frozen as audit, second
from experiments.piper_no_gain import frozen as prior, planner as old_gate
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_screening.frozen import inputs_from, read_lines, write_lines
from experiments.piper_transfer import screening
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import closed_loop, frontend, planner


SOLVERS = {
    "full": partial(screening.solve, "full"),
    "matched_full": planner.solve_full,
    "gated": old_gate.solve,
    "optimized": planner.solve,
}
METHODS = tuple(SOLVERS)
ORDERS = tuple(permutations(METHODS))
FILES = audit.FILES


@contextmanager
def crossover(rounds):
    if rounds <= 0 or rounds % len(ORDERS):
        raise ValueError("Use a positive multiple of 24 rounds to balance all four planner orders")
    with patch.object(audit, "METHODS", METHODS), patch.object(audit, "ORDERS", ORDERS * (rounds // len(ORDERS))):
        yield


def sources():
    names = set(prior.provenance())
    names.update(str(p.relative_to(ROOT)) for p in (Path(__file__), Path(planner.__file__),
                 Path(frontend.__file__), frontend.SOURCE, Path(closed_loop.__file__), Path(prior.__file__)))
    return {name: digest(ROOT / name) for name in sorted(names)}


def registration(records, locked):
    indexed = {closed_loop.interleaved.input_hash(inputs_from(records[i])): i for i in locked}
    direct = sorted(closed_loop.registered_direct(indexed).values())
    return dict(registered_147=locked, direct_146=direct,
                previous_open=sorted(set(locked) - set(direct)),
                motion=[i for i,r in enumerate(records) if r["time_s"] < 6],
                hold=[i for i,r in enumerate(records) if r["time_s"] >= 6])


def group_statistics(samples, indices, rounds, draws):
    clocks = {m: np.array([[samples[j,i,m]["wall_ns"] for i in indices] for j in range(rounds)]) / 1e3
              for m in METHODS}
    p95 = {m: float(np.percentile(x, 95)) for m,x in clocks.items()}
    # Use the same resampled round IDs for each method and hold observations within a sweep together.
    draws_p95 = {m: np.array([np.percentile(x[ids], 95) for ids in draws]) for m,x in clocks.items()}
    contrasts = {}
    for m in ("full", "matched_full", "gated"):
        rounds_delta = np.percentile(clocks["optimized"], 95, axis=1) - np.percentile(clocks[m], 95, axis=1)
        contrasts[m] = dict(p95_delta_us=p95["optimized"] - p95[m],
                            ci95_us=np.percentile(draws_p95["optimized"] - draws_p95[m], [2.5, 97.5]).tolist(),
                            paired_call_median_delta_us=float(np.median(clocks["optimized"] - clocks[m])),
                            paired_round_delta_us=rounds_delta.tolist(), rounds_faster=int((rounds_delta < 0).sum()))
    return dict(inputs=len(indices), p95_us=p95, optimized_minus=contrasts)


def summary(records, cohorts, decisions, calls, rounds):
    with crossover(rounds):
        report = audit.summarize(records, cohorts["registered_147"], decisions, calls)
    samples = {(r["sweep"], r["release"], r["method"]): r for r in calls}
    for r in calls:
        if r["method"] != "full" and r.get("native_dispatch") is not True:
            raise ValueError("A timed request missed its declared frontend")
        if r["method"] == "matched_full" and (r["gate_open"] or r["solved"] != len(r["scores"])
                                               or r["solved"] != len(records[r["release"]]["input"]["horizons"])):
            raise ValueError("Matched full frontend did not exhaust the candidate grid")
        if r["method"] == "optimized":
            other = samples[r["sweep"], r["release"], "gated"]
            for key in ("gate_open", "solved", "stop_before", "upper_at_stop", "lower_at_stop"):
                if other[key] != r[key]:
                    raise ValueError(f"Gate or certificate changed at {r['release']} ({key})")
    draws = np.random.default_rng(prior.SEED).integers(rounds, size=(prior.DRAWS, rounds))
    report["comparisons"] = {k:group_statistics(samples,v,rounds,draws) for k,v in cohorts.items()}
    return report


def run(folder, cpu, rounds):
    start = resources(cpu)
    cert_build = second.require_native()
    confirm_native.check_build(cert_build)
    new_build = frontend.require_native()
    mode = confirm_native.numeric_mode()
    records, locked = registry.registered_inputs()
    cohorts = registration(records, locked)
    requests = [inputs_from(r) for r in records]
    for m, solver in SOLVERS.items():
        registry.measure(m, requests[0], solver)
    calls, decisions = [], []
    with crossover(rounds):
        for j,i,m in audit.schedule(len(requests)):
            plan,row = registry.measure(m, requests[i], SOLVERS[m])
            if m == "full" and j == 0:
                decisions.append(dict(release=i, horizon=plan.horizon, objective=plan.objective,
                                      commands=plan.commands.tolist(), scores=row["scores"]))
            calls.append(dict(**row,sweep=j,release=i))
    end = resources(cpu)
    confirm_native.numeric_mode()
    write_lines(folder / "calls.jsonl.gz", calls)
    write_lines(folder / "decisions.jsonl.gz", decisions)
    save_json(folder / "protocol.json", dict(rounds=rounds, start=start, end=end, sources=sources(), cohorts=cohorts,
              cpu=cpu, methods=METHODS, orders=ORDERS, certificate_build=cert_build, frontend_build=new_build,
              numeric_mode=mode, archive_sha256=digest(registry.ARCHIVE),
              previous_calls_sha256=digest(closed_loop.OLD_FROZEN / "calls.jsonl.gz"),
              timing="Uninstrumented pipeline including gate, input validation, all solves and queue validation/copy.",
              uncertainty=dict(seed=prior.SEED, resamples=prior.DRAWS, unit="paired complete sweep of fixed releases")))
    save_json(folder / "summary.json", summary(records,cohorts,decisions,calls,rounds))
    save_json(folder / "sha256.json", {f:digest(folder/f) for f in FILES})


def verify(folder):
    if json.loads((folder/"sha256.json").read_text()) != {f:digest(folder/f) for f in FILES}:
        raise ValueError("Raw frozen data have changed")
    p = json.loads((folder/"protocol.json").read_text())
    confirm_native.check_build(p["certificate_build"])
    records, locked = registry.registered_inputs()
    cohorts = registration(records,locked)
    if (p["sources"] != sources() or p["cohorts"] != cohorts or p["methods"] != list(METHODS)
            or p["orders"] != [list(o) for o in ORDERS] or p["archive_sha256"] != digest(registry.ARCHIVE)
            or p["previous_calls_sha256"] != digest(closed_loop.OLD_FROZEN/"calls.jsonl.gz")
            or p["frontend_build"]["source_sha256"] != digest(frontend.SOURCE)):
        raise ValueError("Input, cohort, method or source mismatch")
    report = summary(records, cohorts, read_lines(folder/"decisions.jsonl.gz"), read_lines(folder/"calls.jsonl.gz"), p["rounds"])
    if report != json.loads((folder/"summary.json").read_text()):
        raise ValueError("Raw replay differs from archived summary")
    print(f"Verified {report['calls']} complete decisions, candidate suffixes and gate outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    timed = commands.add_parser("run")
    timed.add_argument("--cpu", type=int, required=True)
    timed.add_argument("--rounds", type=int, default=48)
    timed.add_argument("--out", type=Path, required=True)
    commands.add_parser("verify").add_argument("--data", type=Path, required=True)
    opts = parser.parse_args()
    if opts.command == "verify":
        verify(opts.data)
    else:
        if opts.out.exists():
            parser.error("Choose a fresh output directory")
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=opts.out.parent) as tmp:
            folder = Path(tmp)/"frozen"
            folder.mkdir()
            run(folder,opts.cpu,opts.rounds)
            folder.rename(opts.out)

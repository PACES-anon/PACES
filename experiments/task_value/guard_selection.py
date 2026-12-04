"""Select one fixed Scout horizon on the guarded executor, with immediate delivery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.scout_execution_guard import run as guard
from experiments.scout_fixed_mpc.report import select_horizon
from experiments.task_value.scout import DRAWS, SEED, paired
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SUMMARY = ("case_id", "split", "stratum", "distance", "side", "speed_mps", "phase", "order", "budget_ms",
           "method", "horizon", "success", "completed", "settled_s", "restricted_settle_s", "execution_cost",
           "physics_trace_sha256", "applied_trace_sha256", "physics_ticks", "violation_ticks", "applied_command_excess")
PLAN = ("cycle", "status", "observation", "requested_x0", "T", "J", "queue", "error", "error_type")
probe = template = prepared = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def compact(row):
    if row["physics_ticks"] != 4000 or len(row["plans"]) != 40 or row["control_skipped"] != 0:
        raise ValueError("Incomplete immediate Scout execution")
    complete_plans = [{k:p[k] for k in PLAN if k in p} for p in row["plans"]]
    data = json.dumps(complete_plans, separators=(",", ":"), allow_nan=False).encode()
    return {k:row[k] for k in SUMMARY} | dict(plan_sha256=hashlib.sha256(data).hexdigest())


def init_worker(model, registered):
    global probe, template, prepared
    template = guard.make_template()
    probe = guard.Probe(model)
    if (guard.guard_configuration(probe.governor) != registered["guard_configuration"]
            or probe.manifest != registered["guard_model_manifest"]):
        raise ValueError("Model or guard differs from registered executor")
    prepared = guard.Controller(template, "fixed", 12).prepared


def execute(job):
    case, horizon = job
    phase = "development" if case["split"] == "development" else "immediate"
    descriptor = dict(case_id=case["case_id"], method="fixed", horizon=horizon, budget_ms=0,
                      order="primary", interface="feedback", phase=phase)
    controller = guard.Controller(template, "fixed", horizon, prepared=prepared)
    return compact(guard.episode(probe, controller, template, case, descriptor))


def run_phase(pool, jobs, destination):
    results = []
    with gzip.open(destination, "xt") as stream:
        for row in pool.map(execute, jobs):
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            results.append(row)
            if len(results) % 100 == 0:
                print(f"{destination.name}: {len(results)} of {len(jobs)}", flush=True)
    return results


def reference_rows(directory):
    archive = directory / "episodes.jsonl.gz"
    protocol = json.loads((directory / "protocol.json").read_text())
    if digest(archive) != protocol["archive_sha256"]:
        raise ValueError("Original guarded archive does not match registered digest")
    with gzip.open(archive, "rt") as stream:
        return [compact(json.loads(line)) for line in stream]


def check_reference(fresh, archived):
    checks = {r["case_id"]:r for r in archived if r["method"] == "fixed"}
    observed = {r["case_id"]:r for r in fresh if r["horizon"] == 12}
    if not checks or checks != observed:
        missing = set(checks)^set(observed)
        unequal = {k:[f for f in checks[k] if checks[k][f] != observed[k][f]]
                   for k in checks.keys() & observed.keys() if checks[k] != observed[k]}
        raise ValueError(f"N=12 held-out archive comparison failed: {missing}, {unequal}")
    return len(observed)


def validate_effects(test, fixed_rows, archive):
    cases = {r["case_id"]:r for r in sorted(test, key=lambda r:r["case_id"])}
    cases3 = {(r["case_id"],r["method"]):r for r in archive if r["method"] != "fixed"}
    cases3.update({(r["case_id"],"fixed"):r for r in fixed_rows})
    fields = ("success", "restricted_settle_s", "execution_cost", "physics_trace_sha256", "applied_trace_sha256", "plan_sha256")
    for i in cases:
        if any(cases3[i,"full"][k] != cases3[i,"paces"][k] for k in fields):
            raise ValueError("Archived immediate Full/PACES disagree on the common input")
    strata = np.array([c["stratum"] for c in cases.values()])
    rng = np.random.default_rng(SEED)
    draws = np.concatenate([rng.choice(np.flatnonzero(strata == s), (DRAWS,4))
                            for s in sorted(set(strata))],axis=1)
    metrics = {}
    for m in ("full","paces","fixed"):
        rows = [cases3[i,m] for i in cases]
        metrics[m] = dict(successes=sum(r["success"] for r in rows),episodes=len(rows),
                          settle_s=float(np.mean([r["restricted_settle_s"] for r in rows])),
                          cost=float(np.mean([r["execution_cost"] for r in rows])),
                          violation_ticks={k:sum(r["violation_ticks"][k] for r in rows) for k in rows[0]["violation_ticks"]},
                          max_applied_command_excess=max(r["applied_command_excess"] for r in rows))
    return dict(methods=metrics, **paired(cases3, cases, draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT/"experiments/scout_execution_guard/data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    protocol = json.loads((HERE/"guard_protocol.json").read_text())
    if any(digest(ROOT/f) != sha for f,sha in protocol["source_sha256"].items()):
        raise ValueError("Registered study sources differ")
    registered, design = guard.check_registration(guard.HERE/"registration.json")
    dev = [c for c in design["cases"] if c["split"]=="development"]
    test = [c for c in design["cases"] if c["split"]=="test"]
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    save(args.out/"environment.json", dict(started_utc=datetime.now(timezone.utc).isoformat(),
         hostname=os.uname().nodename, workers=args.workers, runtime=guard.runtime(),
         protocol_sha256=digest(HERE/"guard_protocol.json"), runner_sha256=digest(Path(__file__)),
         priority=os.getpriority(os.PRIO_PROCESS,0), timing_endpoints=False))
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.model,registered)) as pool:
        jobs = [(c,h) for h in design["horizon_grid"] for c in dev]
        development = run_phase(pool, jobs, args.out/"development.jsonl.gz")
        verified_dev = check_reference(development,reference_rows(args.reference/"development"))
        selection = select_horizon(development,design)
        h = selection["selected_horizon"]
        save(args.out/"selection.json",selection)
        print(f"Development complete. Selected N={h}. Starting validation.",flush=True)
        horizons = sorted({h,12})
        validation = run_phase(pool, [(c,n) for n in horizons for c in test], args.out/"validation.jsonl.gz")
    archived = reference_rows(args.reference/"immediate")
    verified_test = check_reference(validation,archived)
    result = validate_effects(test, [r for r in validation if r["horizon"] == h], archived)
    save(args.out/"result.json", dict(selected_horizon=h, development_archive_matches=verified_dev,
         validation_archive_matches=verified_test, validated_full_paces=len(test), immediate=result,
         development_episodes=len(development), validation_episodes=len(validation),
         elapsed_wall_s=time.monotonic()-start, finished_utc=datetime.now(timezone.utc).isoformat(),
         source_episodes_sha256={s:digest(args.reference/s/"episodes.jsonl.gz") for s in ("development","immediate")},
         checksums={p.name:digest(p) for p in sorted(args.out.iterdir())}))


if __name__ == "__main__":
    main()

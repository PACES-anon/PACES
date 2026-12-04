"""Measure delayed Scout docking and replay both controllers on the official contact plant."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.scout_settle import run as old
from experiments.scout_settle.settling import SampledPlant
from experiments.scout_refine.results import outcome_stats, request_stats
from experiments.scout_turn.results import write_csv

HERE = Path(__file__).resolve().parent
MODES = ("affine", "tail")
BUDGETS = (50, 100, 10)
COHORTS = ("primary", "reverse", "diagnostic")
bench = old.bench
np = old.np
json_file = old.previous.save_json


def starts(cohort):
    table = json.loads((HERE / "starts.json").read_text())
    return table["diagnostic" if cohort == "diagnostic" else "new"]


def schedule(cohort):
    if cohort == "reverse":
        return [row for row in reversed(schedule("primary")) if row[1] == 50]
    result = []
    counts = Counter()
    for p in starts(cohort):
        seed, side = p["seed"], p["family"]
        if (side, p["pose"]) != bench.old.scenario(seed):
            raise ValueError("Prespecified pose differs from the plant generator")
        rank = counts[side]
        counts[side] += 1
        rotation = (rank + 3 * int(side == "right")) % 6
        budget_order = tuple(10 if b == 20 else b for b in old.previous.BUDGET_ORDERS[rotation])
        for budget in (budget_order if cohort == "primary" else (50,)):
            flip = (rank + int(side == "right") + BUDGETS.index(budget)) % 2
            result.extend((seed, budget, mode) for mode in (MODES[::-1] if flip else MODES))
    return result


def sources():
    inherited = old.sources()
    prior = json.loads((old.HERE / "heldout/protocol.json").read_text())
    if prior["sources"] != inherited:
        raise ValueError("Measured reference implementation changed")
    files = [HERE/name for name in ("run.py", "planner.py", "starts.json", "protocol.md")]
    files.extend(sorted(HERE.glob("*.npz")))
    return inherited | {str(p.relative_to(old.prior.ROOT)): bench.file_hash(p) for p in files}


def search(mode, template):
    if mode == "affine":
        return old.make_search("both", template)
    from .planner import TailPrepared
    return TailPrepared(template, bench.scout)


def prepare(template):
    solvers, timing = {}, {}
    for mode in MODES:
        tick = perf_counter_ns()
        solver = search(mode, template)
        setup = (perf_counter_ns() - tick) / 1e6
        recorder = old.prior.Recorder(solver, old.make_guidance("both"))
        warmup = []
        for obs in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            req = bench.measured_request(recorder, template, np.array(obs), "screen", state_fn=recorder.state)
            if "error" in req:
                raise RuntimeError(req["error"])
            warmup.append(req["wall_ns"]/1e6)
        solvers[mode] = solver
        timing[mode] = dict(setup_ms=setup, warmup_ms=warmup)
    return solvers, timing


def measure(model, out):
    import clarabel, mujoco, scipy
    out.mkdir(exist_ok=True, parents=True)
    path = out / bench.RAW
    if path.exists():
        raise FileExistsError(f"Specify a fresh output directory. Found {path}")
    sources_before = sources()
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    template = old.prior.make_template()
    setup = {}
    load_start = old.load_average()
    with gzip.open(path, "xt", compresslevel=6) as fp:
        for cohort in COHORTS:
            solvers, setup[cohort] = prepare(template)
            for seed, budget, mode in schedule(cohort):
                row = old.episode(robot, solvers[mode], template, seed, budget, "both", cohort, tick)
                row["mode"] = mode
                fp.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            fp.flush()
            print(cohort, len(schedule(cohort)), flush=True)
    if sources() != sources_before:
        raise RuntimeError("Source changed during measurement")
    json_file(out/"manifest.json", dict(sources=sources_before, starts={c:starts(c) for c in COHORTS},
        arms=MODES, budgets_ms=BUDGETS, model_manifest=robot.manifest, physics_tick_ns=tick,
        model_key=old.prior.model_key(template), setup=setup, archive_sha256=bench.file_hash(path),
        platform=platform.platform(), python=platform.python_version(), scipy=scipy.__version__,
        numpy=np.__version__, mujoco=mujoco.__version__, clarabel=clarabel.__version__,
        load_average_start=load_start, load_average_end=old.load_average()))


def load(data):
    manifest = json.loads((data/"manifest.json").read_text())
    if (manifest["sources"] != sources() or manifest["archive_sha256"] != bench.file_hash(data/bench.RAW)
            or manifest["model_key"] != old.prior.model_key(old.prior.make_template())
            or manifest["arms"] != list(MODES) or manifest["budgets_ms"] != list(BUDGETS)
            or manifest["starts"] != {c:starts(c) for c in COHORTS}):
        raise ValueError("Measured model, code or archive changed")
    with gzip.open(data/bench.RAW, "rt") as fp:
        rows = [json.loads(line) for line in fp]
    order = [(c,*item) for c in COHORTS for item in schedule(c)]
    actual = [(r["cohort"],r["seed"],r["budget_ms"],r["mode"]) for r in rows]
    if actual != order:
        raise ValueError("Incomplete or reordered schedule")
    return manifest, rows


def report(rows, settling, out):
    summary, phases, pairs = [], [], []
    for cohort in COHORTS:
        for budget in (BUDGETS if cohort == "primary" else (50,)):
            arms = {}
            for mode in MODES:
                group = [r for r in rows if (r["cohort"],r["budget_ms"],r["mode"]) == (cohort,budget,mode)]
                arms[mode] = {r["seed"]:r for r in group}
                key = dict(cohort=cohort, budget_ms=budget, mode=mode)
                times = [settling[cohort,r["seed"],budget,mode] for r in group]
                summary.append(key | outcome_stats(group) | dict(
                    settled_by_6s=sum(t<=6 for t in times), restricted_mean_s=float(np.mean(times))))
                plans = [p for r in group for p in r["plans"]]
                for phase in ("approach","acquire","align"):
                    phases.append(key | dict(phase=phase) | request_stats([p for p in plans if p.get("phase")==phase]))
            for seed in sorted(arms["affine"]):
                baseline, new = (arms[m][seed] for m in MODES)
                t, s = (settling[cohort,seed,budget,m] for m in MODES)
                pairs.append(dict(cohort=cohort,budget_ms=budget,seed=seed,side=new["family"],
                    reference_success=baseline["success"],optimized_success=new["success"],
                    reference_s=t,optimized_s=s,saving_s=round(t-s,1)))
    write_csv(out/"summary.csv",summary)
    write_csv(out/"by_phase.csv",phases)
    write_csv(out/"paired.csv",pairs)


def verify(model, data, out):
    manifest, rows = load(data)
    robot = SampledPlant(bench.make_plant(model))
    if robot.manifest != manifest["model_manifest"] or bench.old.physics_tick(robot) != manifest["physics_tick_ns"]:
        raise ValueError("Physical replay model changed")
    settling, max_error, guidance_checked = {}, 0., 0
    for r in rows:
        guidance_checked += old.audit_guidance(r | {"mode":"both"})
        max_error = max(max_error, bench.verify_episode(robot, r))
        if len(robot.good) != 41 or (robot.good[-1] and all(p["status"]!="error" for p in r["plans"])) != r["success"]:
            raise ValueError("Physical terminal event differs on replay")
        last_failure = max((i for i, ok in enumerate(robot.good) if not ok), default=-1)
        settling[r["cohort"],r["seed"],r["budget_ms"],r["mode"]] = (last_failure+1)*.2 if r["success"] else 8.
    out.mkdir(parents=True,exist_ok=True)
    report(rows,settling,out)
    result = dict(episodes=len(rows),releases=sum(len(r["plans"]) for r in rows),guidance_checked=guidance_checked,
                  physical_samples=41*len(rows),max_replay_error=max_error,archive_sha256=manifest["archive_sha256"])
    json_file(out/"verification.json",result)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure","verify"))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path)
    a = p.parse_args()
    if a.action == "measure":
        measure(a.model,a.out)
    else:
        verify(a.model,a.data or a.out,a.out)

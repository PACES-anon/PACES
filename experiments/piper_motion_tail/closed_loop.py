"""Compare three PiPER planners at interleaved releases on independent simulated arms."""
import argparse
from functools import partial
import gc
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_gate import delayed as gated_audit, interleaved
from experiments.piper_hold_tail.confirm import ArrayController, SOURCES, tails
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.gated import solve as prior_gate
from experiments.piper_transfer import delayed as loop, screening
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json


METHODS = ("full", "gated", "optimized")
ORDERS = tuple(permutations(METHODS))
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261119


class MotionController(ArrayController):
    def __init__(self, method, budget, solver):
        super().__init__(method, budget, solver)
        self.plan_request = solver

    def solve(self, method, inputs, *, fixed_horizon):
        plan, self.details = self.plan_request(inputs)
        return plan, self.details


def schedule(rounds):
    if rounds < 1 or rounds % len(ORDERS):
        raise ValueError("Choose a positive multiple of six rounds for balanced service order")
    return [dict(round=r+1, budget_ms=b, method=m, directory=f"r{r+1:02d}-{b}-{m}")
            for r in range(rounds) for b in (loop.BUDGETS_MS if r%2==0 else loop.BUDGETS_MS[::-1])
            for m in METHODS]


def simulate(round_id, budget, solvers):
    arms = {m:MotionController(m, budget, solvers[m]) for m in METHODS}
    for tick in range(loop.TICKS):
        for arm in arms.values():
            arm.accept_ready(tick)
        if tick % loop.STRIDE == 0:
            slot = tick // loop.STRIDE
            for m in ORDERS[(round_id - 1 + slot) % len(ORDERS)]:
                arms[m].launch(tick)
        for arm in arms.values():
            arm.step(tick)
    return arms


def round_interval(releases, comparator, phase):
    """Paired round-cluster bootstrap of the difference of pooled request P95s."""
    before, after = [releases[m][phase] for m in (comparator, "optimized")]
    if any(len(v) == 0 for v in (*before, *after)):
        return dict(optimized_minus_comparator_us=None, paired_round_percentile_ci95_us=None,
                    paired_round_differences_us=None, rounds_faster=None, reason="No launched requests in a phase and round")
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(before), size=(BOOTSTRAP_DRAWS,len(before)))
    def p95(series, indices):
        return np.percentile(np.concatenate([series[i] for i in indices]), 95) / 1e3
    indices = range(len(before))
    difference = p95(after, indices) - p95(before, indices)
    distribution = [p95(after, ids)-p95(before, ids) for ids in draws]
    rounds = [p95(after,[i])-p95(before,[i]) for i in indices]
    return dict(optimized_minus_comparator_us=difference, paired_round_percentile_ci95_us=np.percentile(distribution,[2.5,97.5]).tolist(),
                paired_round_differences_us=rounds, rounds_faster=sum(bool(x<0) for x in rounds))


def summary(folder, entries):
    groups = []
    comparisons = []
    for budget in loop.BUDGETS_MS:
        clips = {}
        for method in METHODS:
            logged, episodes, by_round = [], [], []
            clips[method] = {"moving":[], "hold":[]}
            for e in entries:
                if (e["budget_ms"],e["method"]) != (budget,method):
                    continue
                path = folder / e["directory"]
                events = loop.load_log(path)
                for phase in clips[method]:
                    values = [r["latency_ns"] for r in events if r["status"]!="busy"
                              and (r["tick"]<gated_audit.MOVE_TICKS)==(phase=="moving")]
                    clips[method][phase].append(np.asarray(values,dtype=np.int64))
                by_round.append(dict(round=e["round"], phases=gated_audit.phases(events), **tails(events)))
                episodes.append(json.loads((path/"summary.json").read_text()))
                logged.extend(events)
            def median(key):
                vals = [e[key] for e in episodes if e[key] is not None]
                return float(np.median(vals)) if vals else None
            groups.append(dict(budget_ms=budget, method=method, episodes=len(episodes),
                               phases=gated_audit.phases(logged), rounds=by_round,
                               successes=sum(e["success"] for e in episodes),
                               confirmed_settle_s_median=median("settle_confirmed_s"),
                               execution_cost_median=median("execution_cost"),
                               final_goal_error_m_median=median("final_goal_error_m"),
                               any_violation_ticks=sum(e["any_violation_ticks"] for e in episodes),
                               violation_ticks={k:sum(e["violation_ticks"][k] for e in episodes) for k in loop.FLAGS}))
        for comparator in ("full","gated"):
            for phase in ("moving","hold"):
                diff = round_interval(clips,comparator,phase)
                comparisons.append(dict(budget_ms=budget, phase=phase, comparator=comparator, **diff))
    return dict(groups=groups, comparisons=comparisons)


def measure(folder, cpu, rounds):
    from . import optimized
    if not gc.isenabled():
        raise RuntimeError("Use the ordinary automatic collector")
    entries = schedule(rounds)
    solvers = dict(full=partial(screening.solve,"full"), gated=prior_gate, optimized=optimized.solve)
    meta = protocol()
    sources = (*SOURCES, "experiments/piper_motion_tail/closed_loop.py", "experiments/piper_motion_tail/optimized.py")
    native_sources = tuple(str(f.relative_to(ROOT)) for f in sorted(Path(__file__).parent.glob("native.*"))
                           if f.suffix in (".c",".py",".h"))
    meta["source_sha256"].update({f:digest(ROOT/f) for f in (*sources, *native_sources)})
    meta.update(protocol_version=6, schedule=entries, rounds=rounds, budgets_ms=loop.BUDGETS_MS,
                environment={**meta["environment"], **resources(cpu)}, method_orders=ORDERS,
                selection="Ascending canonical scan, previous gated PACES, and optimized gated PACES. "
                          "All use the same ascending candidate grid and favor the smallest horizon at exact score ties.",
                delivery="Each arm attempts a planning release every 20 ms. A busy worker skips that release. "
                         "Charge the observation-to-validated-queue-copy wall time to its own simulated plant. "
                         "A valid in-budget queue with a live row installs on the first 2 ms tick at or after completion, "
                         "before episode end. Select the row by elapsed ticks from its original observation. "
                         "Apply the current bias torque when no queue row is available.",
                release_order="At zero-based release j in one-based round r, use method_orders[(r-1+j) % 6].",
                timing="Per-arm observation through validated six-axis queue copy with all scheduling, screening and QP work inside the planner. Each plant incurs only its own wall time. One warm-up per method. Ordinary GC, preallocated physics recorder.",
                population="One nominal unloaded transfer, repeated with separate plants and delayed command queues. Motion releases before 6 s, hold from 6 s.",
                comparison=dict(measure="Optimized minus comparator pooled P95 in microseconds.", clusters="Paired rounds within budget. Percentile 95% interval.",
                                draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED))
    save_json(folder/"protocol.json",meta)
    frozen = loop.freeze_input(loop.Plant(),0,loop.STRIDE)
    for m in METHODS:
        plan,_ = solvers[m](frozen)
        check_queue(plan,frozen)
    for i in range(0,len(entries),len(METHODS)):
        block = entries[i:i+len(METHODS)]
        first = block[0]
        arms = simulate(first["round"],first["budget_ms"],solvers)
        for e in block:
            interleaved.store(folder/e["directory"],arms[e["method"]])
        del arms
        print(f"Finished round {first['round']}, budget {first['budget_ms']} ms",flush=True)
    save_json(folder/"environment_end.json",resources(cpu))
    save_json(folder/"summary.json",summary(folder,entries))
    names = ["protocol.json","summary.json","environment_end.json",*(e["directory"]+"/sha256.json" for e in entries)]
    save_json(folder/"sha256.json",{name:digest(folder/name) for name in names})


def verify(folder):
    loop.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    entries = schedule(meta["rounds"])
    if entries != meta["schedule"] or [list(o) for o in ORDERS] != meta["method_orders"]:
        raise ValueError("Recorded schedule does not match the registered crossover")
    audits = []
    for e in entries:
        with TemporaryDirectory() as t:
            root = Path(t)
            dest = root/e["directory"]
            interleaved.expand(folder/e["directory"],dest)
            loop.verify_episode(dest,e)
            if e["method"] == "optimized":
                a = gated_audit.audit_gated(root,e,require_bitwise=True)
                if a["hold_requests"] != a["hold_matching_solved_and_stop"]:
                    raise ValueError(f"Hold stopping decision diverged in {e['directory']}")
                audits.append(a)
    loop.compare_summary(json.loads((folder/"summary.json").read_text()), summary(folder,entries),"motion campaign")
    sums = ("solved","bitwise","torques","full_candidates","gated_candidates","hold_requests",
            "hold_matching_solved_and_stop","hold_original_paces_candidates","hold_gated_candidates")
    total = {key:sum(a[key] for a in audits) for key in sums}
    for key in ("max_objective_error","max_torque_error_nm"):
        total[key] = max(a[key] for a in audits)
    return dict(manifest_sha256=digest(folder/"sha256.json"), episodes=len(entries), physics_steps=len(entries)*loop.TICKS,
                optimized_audit=total, episode_audits=audits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command",required=True)
    run = cmd.add_parser("run")
    run.add_argument("--cpu",type=int)
    run.add_argument("--rounds",type=int,default=12)
    run.add_argument("--out",type=Path,required=True)
    audit = cmd.add_parser("verify")
    audit.add_argument("--data",type=Path,required=True)
    audit.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.data)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(args.out, report)
        return
    out = args.out.resolve()
    if out.exists():
        parser.error("Use a fresh run directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"benchmark"
        stage.mkdir()
        measure(stage,args.cpu,args.rounds)
        stage.rename(out)


if __name__ == "__main__":
    main()

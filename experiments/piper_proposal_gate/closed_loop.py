"""MuJoCo crossover and prospective P95 equivalence test for pre-proposal fallback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_direct_fallback import closed_loop as direct, frontend, planner as baseline
from experiments.piper_gate import interleaved
from experiments.piper_motion_tail import closed_loop as campaign, confirm_native, second
from experiments.piper_no_gain import closed_loop as matching
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json


DESIGN = Path(__file__).with_name("protocol.json")
ENTRIES = dict(full="experiments.piper_direct_fallback.planner.solve_full",
               gated="experiments.piper_direct_fallback.planner.solve",
               optimized="experiments.piper_proposal_gate.planner.solve")


def classify_interval(interval, margin):
    low, high = interval
    if -margin < low and high < margin:
        return "equivalent"
    if high < -margin:
        return "faster_than_band"
    if low > margin:
        return "slower_than_band"
    return "inconclusive"


def matched_statistics(clusters, design):
    """Resample paired round IDs, retaining zero-observation rounds in the sampling frame."""
    if len(clusters) != design["closed_loop_rounds_per_budget"]:
        raise ValueError("Missing round in the paired sampling frame")
    sizes = [len(r["optimized"]) for r in clusters]
    if any(len(r[m]) != size for r,size in zip(clusters,sizes) for m in campaign.METHODS):
        raise ValueError("Unpaired method observations at a release")
    counts = np.asarray(sizes)
    clocks = {m:[np.asarray(r[m], dtype=np.int64) for r in clusters] for m in campaign.METHODS}
    p95 = {m:float(np.percentile(np.concatenate(v), 95) / 1000) if counts.sum() else None
           for m,v in clocks.items()}
    delta = p95["optimized"] - p95["full"] if counts.sum() else None
    out = dict(matched_requests=int(counts.sum()), nonempty_rounds=int(np.count_nonzero(counts)),
               matched_per_round=sizes, p95_us=p95, optimized_minus_full_us=delta,
               paired_round_percentile_ci95_us=None, equivalence="inconclusive")
    if counts.sum() < design["minimum_matched_live_requests"] or np.count_nonzero(counts) < design["minimum_nonempty_live_rounds"]:
        return dict(out, reason="Insufficient matched releases or nonempty rounds")
    draws = np.random.default_rng(design["bootstrap_seed"]).integers(len(counts),
                    size=(design["bootstrap_draws"],len(counts)))
    if np.any(counts[draws].sum(axis=1) == 0):
        return dict(out, reason="A paired cluster resample contains no observations")
    distribution = []
    for ids in draws:
        before = np.concatenate([clocks["full"][i] for i in ids])
        after = np.concatenate([clocks["optimized"][i] for i in ids])
        distribution.append((np.percentile(after,95) - np.percentile(before,95)) / 1000)
    interval = np.percentile(distribution,[2.5,97.5]).tolist()
    return dict(out, paired_round_percentile_ci95_us=interval,
                equivalence=classify_interval(interval, design["equivalence_margin_us"]))


def subgroups(folder, entries, design):
    labels = matching.classify(folder, entries)
    registered = matching.archived_hashes()
    results = []
    for budget in design["budgets_ms"]:
        by_round = {}
        for e in entries:
            if e["budget_ms"] == budget:
                by_round.setdefault(e["round"], {})[e["method"]] = matching.motion_log(folder/e["directory"])
        clusters, coverage, old_open = [], [], []
        for round_id,logs in sorted(by_round.items()):
            data,counts = matching.conditional_round(logs,labels,registered,campaign.METHODS)
            clusters.append(data[matching.NO_GAIN])
            coverage.append(dict(round=round_id, **counts))
            # An old endpoint admission followed by nine solves is an observable live analogue
            # of the lone frozen case. Only the primary no-gain cohort is tested for equivalence.
            opened = {**logs, "gated":{k:v for k,v in logs["gated"].items()
                        if v["screening"]["gate_open"] and v["candidate_solves"] == matching.HORIZON_COUNT}}
            selected,_ = matching.conditional_round(opened,labels,registered,campaign.METHODS)
            old_open.append(selected[matching.NO_GAIN])
        results.append(dict(budget_ms=budget, coverage=coverage, live_no_gain=matched_statistics(clusters,design),
                            previous_unproductive_open=matched_statistics(old_open,design)))
    return dict(registered_exact_matches=sorted(registered[k] for k in labels if k in registered),
                original_ungated_solves_by_input_sha256=labels, budgets=results)


def sources():
    paths = set(direct.source_hashes())
    paths.update(str(p.relative_to(ROOT)) for p in (Path(direct.__file__), Path(__file__),
                 Path(__file__).with_name("planner.py"), DESIGN))
    return {name:digest(ROOT / name) for name in sorted(paths)}


def run(folder, cpu, rounds):
    from . import planner

    design = json.loads(DESIGN.read_text())
    if rounds != design["closed_loop_rounds_per_budget"] or list(loop.BUDGETS_MS) != design["budgets_ms"]:
        raise ValueError("Run the registered budgets and number of rounds")
    env = resources(cpu)
    cert_build = second.require_native()
    confirm_native.check_build(cert_build)
    meta = protocol()
    meta["source_sha256"].update(sources())
    entries = campaign.schedule(rounds)
    meta.update(protocol_version=8, registration_sha256=digest(DESIGN), rounds=rounds, schedule=entries,
                method_entry_points=ENTRIES, method_orders=campaign.ORDERS,
                environment={**meta["environment"], **env}, certificate_build=cert_build,
                frontend_build=frontend.require_native(), numeric_mode=confirm_native.numeric_mode(),
                selection="All candidates share the canonical QP and tie rule; only validated certificates prune.",
                delivery="Observe every 20 ms, charge each independent plant its measured full service wall time, "
                         "install the validated current row on the next eligible 2 ms tick.",
                registered_inputs_sha256=digest(direct.registered.ARCHIVE), registration=design)
    save_json(folder/"protocol.json", meta)
    solvers = dict(full=baseline.solve_full, gated=baseline.solve, optimized=planner.solve)
    warm = loop.freeze_input(loop.Plant(), 0, loop.STRIDE)
    for solver in solvers.values():
        plan,_ = solver(warm)
        check_queue(plan,warm)
    for i in range(0,len(entries),len(campaign.METHODS)):
        block = entries[i:i+len(campaign.METHODS)]
        first = block[0]
        arms = campaign.simulate(first["round"], first["budget_ms"], solvers)
        for e in block:
            interleaved.store(folder/e["directory"], arms[e["method"]])
        del arms
        print(f"Finished round {first['round']}, budget {first['budget_ms']} ms",flush=True)
    save_json(folder/"environment_end.json", resources(cpu))
    save_json(folder/"summary.json", campaign.summary(folder,entries))
    save_json(folder/"subgroups.json", subgroups(folder,entries,design))
    names = ["protocol.json", "environment_end.json", "summary.json", "subgroups.json",
             *(e["directory"]+"/sha256.json" for e in entries)]
    save_json(folder/"sha256.json", {n:digest(folder/n) for n in names})


def verify_episode(folder, entry):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        episode = root / entry["directory"]
        interleaved.expand(folder/entry["directory"],episode)
        loop.verify_episode(episode,entry)
        if entry["method"] == "optimized":
            result = campaign.gated_audit.audit_gated(root,entry,require_bitwise=True)
            if result["hold_requests"] != result["hold_matching_solved_and_stop"]:
                raise ValueError(f"Hold certificate changed in {entry['directory']}")
            return result
    return None


def verify(folder, workers=1):
    loop.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    design = json.loads(DESIGN.read_text())
    entries = campaign.schedule(design["closed_loop_rounds_per_budget"])
    confirm_native.check_build(meta["certificate_build"])
    if (entries != meta["schedule"] or meta["registration_sha256"] != digest(DESIGN)
            or meta["method_orders"] != [list(order) for order in campaign.ORDERS]
            or meta["registration"] != design or meta["method_entry_points"] != ENTRIES
            or any(digest(ROOT/name) != h for name,h in meta["source_sha256"].items())
            or meta["registered_inputs_sha256"] != digest(direct.registered.ARCHIVE)
            or meta["numeric_mode"] != confirm_native.numeric_mode()
            or meta["frontend_build"] != frontend.require_native()
            or meta["certificate_build"] != second.require_native()):
        raise ValueError("Recorded schedule, implementation, design or producer runtime differs")
    check = partial(verify_episode,folder)
    if workers == 1:
        audits = list(map(check,entries))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            audits = list(pool.map(check,entries))
    audits = [a for a in audits if a is not None]
    loop.compare_summary(json.loads((folder/"summary.json").read_text()),campaign.summary(folder,entries),"closed loop")
    groups = subgroups(folder,entries,design)
    if json.loads((folder/"subgroups.json").read_text()) != groups:
        raise ValueError("Offline classifications or paired equivalence report differs")
    audit = {k:sum(a[k] for a in audits) for k in ("solved","bitwise","torques","full_candidates","gated_candidates",
             "hold_requests","hold_matching_solved_and_stop","hold_original_paces_candidates","hold_gated_candidates")}
    for k in ("max_objective_error","max_torque_error_nm"):
        audit[k] = max(a[k] for a in audits)
    return dict(manifest_sha256=digest(folder/"sha256.json"), episodes=len(entries),
                physics_steps=len(entries)*loop.TICKS, optimized_audit=audit, episode_audits=audits,
                native_optimized=confirm_native.active_calls(folder,"closed_loop"),
                distinct_motion_inputs_classified=len(groups["original_ungated_solves_by_input_sha256"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command",required=True)
    measure = commands.add_parser("run")
    measure.add_argument("--cpu",type=int,required=True)
    measure.add_argument("--rounds",type=int,default=72)
    measure.add_argument("--out",type=Path,required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--data",type=Path,required=True)
    audit.add_argument("--workers",type=int,default=1)
    audit.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.command == "verify":
        if args.workers < 1:
            cli.error("Choose at least one verification worker")
        save_json(args.out,verify(args.data,args.workers))
    else:
        if args.out.exists():
            cli.error("Choose a fresh output directory")
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            folder = Path(tmp)/"campaign"
            folder.mkdir()
            run(folder,args.cpu,args.rounds)
            folder.rename(args.out)

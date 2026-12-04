"""Release-interleaved PiPER comparison against the same-front-end or canonical full scan."""
import argparse
from functools import partial
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.piper_gate import frozen as registered, interleaved
from experiments.piper_hold_tail.confirm import SOURCES as RECORDER_SOURCES
from experiments.piper_motion_tail import closed_loop as campaign, confirm_native, second
from experiments.piper_no_gain import closed_loop as previous, planner as previous_gate
from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_transfer import delayed as loop, screening
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json


OLD_FROZEN = ROOT / "experiments/piper_no_gain/data/frozen"
REFERENCES = {
    "matched": "experiments.piper_direct_fallback.planner.solve_full",
    "canonical": "experiments.piper_transfer.screening.solve('full', inputs)",
}


def entry_points(reference):
    return dict(full=REFERENCES[reference], gated="experiments.piper_no_gain.planner.solve",
                optimized="experiments.piper_direct_fallback.planner.solve")


def registered_direct(registered_hashes):
    path = OLD_FROZEN / "calls.jsonl.gz"
    manifest = json.loads((OLD_FROZEN / "sha256.json").read_text())
    if digest(path) != manifest[path.name]:
        raise ValueError("Previous gate observations changed")
    with gzip.open(path, "rt") as stream:
        previous_returns = {row["release"]:row for row in map(json.loads, stream)
                            if row["sweep"] == 0 and row["method"] == "optimized"}
    direct = {key:i for key,i in registered_hashes.items() if previous_returns[i]["gate_open"] is False}
    if len(direct) != 146 or len(previous_returns) != 400:
        raise ValueError("Previous gate membership differs from the frozen cohort")
    return direct


def previous_direct_log(log):
    """Select on the previous planner's observed branch, independently of the new one."""
    selected = {}
    for tick, row in log.items():
        if row["screening"]["gate_open"] is False:
            if row["candidate_solves"] != previous.HORIZON_COUNT or row["stop_before"] is not None:
                raise ValueError("Previous gate reports a bypass without a complete scan")
            selected[tick] = row
    return selected


def subgroups(folder, entries):
    registered_hashes = previous.archived_hashes()
    direct_hashes = registered_direct(registered_hashes)
    labels = previous.classify(folder, entries)
    result = previous.subgroup_summary(folder, entries, labels, registered_hashes)
    result["registered_146_direct_hash_to_release"] = direct_hashes
    result["matched_registered_146_direct_releases"] = sorted(direct_hashes[k] for k in labels if k in direct_hashes)
    result["direct_definition"] = (
        "At the same round and release require identical observations across all three planners, "
        "all nine candidates in the offline original ungated search, and a recorded direct "
        "full-scan fallback in the previous 0.125 planner. Exact matches to the archived 146 "
        "are tracked separately by frozen-input digest."
    )
    for item in result["budgets"]:
        budget = item["budget_ms"]
        blocks = {}
        for e in entries:
            if e["budget_ms"] == budget:
                data = previous.motion_log(folder/e["directory"])
                blocks.setdefault(e["round"], {})[e["method"]] = (
                    previous_direct_log(data) if e["method"] == "gated" else data)
        matched = previous.matched_timing(sorted(blocks.items()), campaign.METHODS, labels, direct_hashes)
        item["three_way_previous_direct_no_gain"] = matched["groups"][previous.NO_GAIN]
        item["three_way_previous_direct_registered_146"] = matched["groups"][previous.REGISTRY]
    return result


def source_hashes():
    paths = {Path(__file__), Path(previous.__file__), Path(previous_gate.__file__), Path(campaign.__file__),
             Path(confirm_native.__file__), Path(second.__file__), second.SOURCE}
    paths.update(ROOT/name for name in RECORDER_SOURCES)
    paths.update(Path(__file__).with_name(name) for name in ("planner.py", "frontend.py", "frontend.c"))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def measure(folder, cpu, rounds, reference):
    from . import frontend, planner

    env = resources(cpu)
    checker = second.require_native()
    confirm_native.check_build(checker)
    adapter = frontend.require_native()
    mode = confirm_native.numeric_mode()
    full = planner.solve_full if reference == "matched" else partial(screening.solve, "full")
    solvers = dict(full=full, gated=previous_gate.solve, optimized=planner.solve)
    entries = campaign.schedule(rounds)
    meta = protocol()
    meta["source_sha256"].update(source_hashes())
    meta.update(protocol_version=7, schedule=entries, rounds=rounds, budgets_ms=loop.BUDGETS_MS,
                method_orders=campaign.ORDERS, reference=reference, method_entry_points=entry_points(reference),
                environment={**meta["environment"], **env}, numeric_mode=mode,
                previous_native_build=checker, frontend_build=adapter,
                frozen_inputs_sha256=digest(registered.ARCHIVE),
                previous_frozen_manifest_sha256=digest(OLD_FROZEN / "sha256.json"),
                selection="Canonical candidate QPs, ascending grid, smallest horizon on exact ties. "
                          "Only a validated certificate can terminate the optimized search early.",
                delivery="Attempt one launch per 20 ms. A busy planner misses this release. Install a valid "
                         "in-budget queue on the first eligible 2 ms tick and execute its live row.",
                release_order="At zero-based release j in one-based round r use method_orders[(r-1+j) % 6].",
                timing="Independent plants inject their own observed release-to-validated-queue-copy latency. "
                       "Each service timer covers input acquisition, dispatch, QPs, certification, validation "
                       "and copying. Release period 20 ms, delivery ticks 2 ms, ordinary GC, one warm-up "
                       "per planner, preallocated physics recorder.",
                population="Nominal unloaded eight-second transfer. Moving before 6 s, hold thereafter.",
                comparison="Difference of pooled P95s, paired by round, 2,000 bootstrap draws, seed 20261119.")
    save_json(folder/"protocol.json", meta)
    warm = loop.freeze_input(loop.Plant(), 0, loop.STRIDE)
    for solver in solvers.values():
        plan, _ = solver(warm)
        check_queue(plan, warm)
    for i in range(0, len(entries), len(campaign.METHODS)):
        block = entries[i:i+len(campaign.METHODS)]
        first = block[0]
        arms = campaign.simulate(first["round"], first["budget_ms"], solvers)
        for e in block:
            interleaved.store(folder/e["directory"], arms[e["method"]])
        del arms
        print(f"Finished round {first['round']}, budget {first['budget_ms']} ms", flush=True)
    save_json(folder/"environment_end.json", resources(cpu))
    save_json(folder/"summary.json", campaign.summary(folder, entries))
    save_json(folder/"subgroups.json", subgroups(folder, entries))
    names = ["protocol.json", "environment_end.json", "summary.json", "subgroups.json",
             *(e["directory"]+"/sha256.json" for e in entries)]
    save_json(folder/"sha256.json", {name:digest(folder/name) for name in names})


def verify(folder):
    from . import frontend

    loop.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    if (meta["method_entry_points"] != entry_points(meta["reference"])
            or any(digest(ROOT/name) != h for name,h in meta["source_sha256"].items())
            or meta["frozen_inputs_sha256"] != digest(registered.ARCHIVE)
            or meta["previous_frozen_manifest_sha256"] != digest(OLD_FROZEN / "sha256.json")):
        raise ValueError("Planner identities, source hashes or registered inputs changed")
    confirm_native.check_build(meta["previous_native_build"])
    if (meta["numeric_mode"] != confirm_native.numeric_mode()
            or meta["frontend_build"] != frontend.require_native()
            or meta["previous_native_build"]["binary_sha256"] != second.require_native()["binary_sha256"]):
        raise ValueError("Use the recorded numerical platform and the measured native builds")
    result = campaign.verify(folder)
    result["native_optimized"] = confirm_native.active_calls(folder, "closed_loop")
    rebuilt = subgroups(folder, meta["schedule"])
    if rebuilt != json.loads((folder/"subgroups.json").read_text()):
        raise ValueError("Subgroups or paired latency reports differ from the replays")
    result["distinct_motion_inputs_classified"] = len(rebuilt["original_ungated_solves_by_closed_loop_hash"])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--cpu", type=int)
    run.add_argument("--rounds", type=int, default=12)
    run.add_argument("--reference", choices=REFERENCES, default="matched")
    run.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--data", type=Path, required=True)
    audit.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "verify":
        save_json(args.out, verify(args.data))
        return
    if args.out.exists():
        cli.error("Use a fresh output directory")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp)/"campaign"
        folder.mkdir()
        measure(folder, args.cpu, args.rounds, args.reference)
        folder.rename(args.out)


if __name__ == "__main__":
    main()

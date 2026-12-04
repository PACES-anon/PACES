"""Compare the new fallback, previous native PACES and full scan at interleaved releases."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import experiments.piper_motion_tail as previous_package
from experiments.piper_gate import frozen as published, interleaved
from experiments.piper_motion_tail import closed_loop as campaign, confirm_native, second
from experiments.piper_screening.frozen import inputs_from
from experiments.piper_transfer import delayed as loop, screening
from experiments.piper_transfer.run import ROOT, digest, save_json


MOVE_TICKS = campaign.gated_audit.MOVE_TICKS
BUDGETS = loop.BUDGETS_MS
METHODS = campaign.METHODS
HORIZON_COUNT = len(loop.planner.HORIZONS)
REGISTRY = "registered_147_exact_hash"
NO_GAIN = "closed_loop_ungated_paces_solved_grid"
ENTRY_POINTS = dict(full="experiments.piper_transfer.screening.solve('full', inputs)",
                    gated="experiments.piper_motion_tail.second.solve_native",
                    optimized="experiments.piper_no_gain.planner.solve")


def archived_hashes():
    rows, locked = published.registered_inputs()
    return {interleaved.input_hash(inputs_from(rows[i])):i for i in locked}


def motion_log(path):
    return {r["tick"]:r for r in loop.load_log(path) if r["tick"]<MOVE_TICKS and r["status"]!="busy"}


def classify(folder, entries):
    """Offline membership on the *observed* inputs of the optimized controller."""
    labels = {}
    for e in entries:
        if e["method"] != "optimized":
            continue
        path = folder/e["directory"]
        motion = motion_log(path)
        missing = {r["input_sha256"] for r in motion.values()} - labels.keys()
        if not missing:
            continue
        with TemporaryDirectory() as tmp:
            expanded = Path(tmp)/"episode"
            interleaved.expand(path, expanded)
            for tick, row in motion_log(expanded).items():
                key = motion[tick]["input_sha256"]
                if key in labels:
                    continue
                frozen = inputs_from(row)
                if interleaved.input_hash(frozen) != key:
                    raise ValueError("Reconstructed release differs from the measured observation")
                ungated, _ = screening.solve("paces", frozen)
                labels[key] = len(ungated.candidates)
    return labels


def conditional_round(logs, labels, registered, methods):
    """Require each requested worker to have launched the same observation at this slot."""
    data = {group:{m:[] for m in methods} for group in (REGISTRY, NO_GAIN)}
    counts = Counter()
    for tick, new in logs["optimized"].items():
        key = new["input_sha256"]
        is_nine = labels[key] == HORIZON_COUNT
        is_registered = key in registered
        counts["optimized_launched_motion"] += 1
        counts["optimized_nine"] += int(is_nine)
        counts["optimized_registered_exact"] += int(is_registered)
        if not all(tick in logs[m] and logs[m][tick]["input_sha256"] == key for m in methods):
            continue
        counts["same_input_at_same_tick"] += 1
        for selected, group in ((is_nine, NO_GAIN), (is_registered, REGISTRY)):
            if selected:
                for m in methods:
                    data[group][m].append(logs[m][tick]["latency_ns"])
    return data, counts


def matched_timing(blocks, methods, labels, registered):
    clips = {m:{group:[] for group in (REGISTRY,NO_GAIN)} for m in methods}
    coverage = []
    for round_id, logs in blocks:
        data, counts = conditional_round(logs, labels, registered, methods)
        coverage.append(dict(round=round_id, **counts))
        for group in data:
            for m in methods:
                clips[m][group].append(np.asarray(data[group][m], dtype=np.int64))
    groups = {}
    for group in (REGISTRY, NO_GAIN):
        samples = [len(arr) for arr in clips["optimized"][group]]
        p95 = {m:float(np.percentile(np.concatenate(clips[m][group]),95)/1e3) if sum(samples) else None
               for m in methods}
        groups[group] = dict(matched_requests=sum(samples), matched_per_round=samples, p95_us=p95,
            comparisons={m:campaign.round_interval(clips,m,group) for m in methods if m != "optimized"})
    return dict(rounds=coverage,groups=groups)


def subgroup_summary(folder, entries, labels, registered):
    by_budget = []
    for budget in BUDGETS:
        rounds = sorted({e["round"] for e in entries if e["budget_ms"]==budget})
        blocks = [(r,{e["method"]:motion_log(folder/e["directory"]) for e in entries
                      if e["round"]==r and e["budget_ms"]==budget}) for r in rounds]
        timing = matched_timing(blocks,METHODS,labels,registered)
        # Pairwise intersections retain information when only one plant drifted.
        pairs = {m:matched_timing(blocks,(m,"optimized"),labels,registered) for m in ("full","gated")}
        all_new = matched_timing(blocks,("optimized",),labels,registered)
        by_budget.append(dict(budget_ms=budget, three_way=timing, pairwise=pairs, all_optimized=all_new))
    return dict(registered_input_hash_to_release=registered, original_ungated_solves_by_closed_loop_hash=labels,
                matched_registered_releases=sorted(registered[key] for key in labels if key in registered),
                definition="Label each optimized motion input offline using the ungated original prefix solver. "
                           "Within each budget and round keep the slots at which the compared workers launched "
                           "identical full-precision input digests. Report the three-way intersection and each "
                           "pair separately. The optimized-only distribution includes every launched input.",
                uncertainty="Paired round-cluster bootstrap of the difference of pooled P95s, "
                            "2,000 draws, seed 20261119. Empty round yields no interval.",
                budgets=by_budget)


def measure(folder, cpu, rounds):
    from . import planner

    build = second.require_native()
    confirm_native.check_build(build)
    confirm_native.numeric_mode()
    with patch.object(campaign,"prior_gate",second.solve_native), \
         patch.object(previous_package,"optimized",SimpleNamespace(solve=planner.solve),create=True):
        campaign.measure(folder,cpu,rounds)

    protocol_path = folder/"protocol.json"
    protocol = json.loads(protocol_path.read_text())
    src = Path(__file__).resolve().parent
    sources = [Path(second.__file__), second.SOURCE, ROOT/"experiments/piper_motion_tail/confirm_native.py",
               Path(__file__), Path(planner.__file__)]
    sources.extend(f for f in sorted(src.iterdir()) if f.suffix in {".c",".h"})
    protocol["source_sha256"].update({str(f.relative_to(ROOT)):digest(f) for f in sources})
    protocol.update(method_entry_points=ENTRY_POINTS, selection="Complete ascending canonical scan, previous "
        "native gated PACES, and current no-gain fallback. All candidates use the shared canonical QP.",
        previous_native_build=build, numeric_mode=confirm_native.numeric_mode(),
        frozen_subgroup_archive_sha256=digest(published.ARCHIVE))
    save_json(protocol_path,protocol)
    labels = classify(folder,protocol["schedule"])
    save_json(folder/"subgroups.json",subgroup_summary(folder,protocol["schedule"],labels,archived_hashes()))
    manifest_path = folder/"sha256.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update({name:digest(folder/name) for name in ("protocol.json","subgroups.json")})
    save_json(manifest_path,manifest)


def verify(folder):
    result = campaign.verify(folder)
    protocol = json.loads((folder/"protocol.json").read_text())
    if protocol["method_entry_points"] != ENTRY_POINTS or protocol["frozen_subgroup_archive_sha256"] != digest(published.ARCHIVE):
        raise ValueError("Planner identities or registered subgroup input archive changed")
    confirm_native.check_build(protocol["previous_native_build"])
    entries = protocol["schedule"]
    labels = classify(folder,entries)
    rebuilt = subgroup_summary(folder,entries,labels,archived_hashes())
    if rebuilt != json.loads((folder/"subgroups.json").read_text()):
        raise ValueError("Independent closed-loop subgroup classification or latency statistics differ")
    result["distinct_motion_inputs_classified"] = len(labels)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    run = commands.add_parser("run")
    run.add_argument("--cpu",type=int)
    run.add_argument("--rounds",type=int,default=12)
    run.add_argument("--out",type=Path,required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--data",type=Path,required=True)
    audit.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.data)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        save_json(args.out,report)
        return
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp)/"campaign"
        path.mkdir()
        measure(path,args.cpu,args.rounds)
        path.rename(args.out)


if __name__ == "__main__":
    main()

"""Audit matched real-time episodes offline, including the original 12 PACES traces."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

import design

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ORIGINAL = PROJECT / "work/board-loop-results-20261123/orangepi-quad/formal-48/measure"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentiles(samples):
    import numpy as np
    if not samples:
        return dict(n=0, p50=None, p95=None)
    return dict(n=len(samples), p50=float(np.percentile(samples, 50)), p95=float(np.percentile(samples, 95)))


def check_source(root, row, state, registration_hash, plant, audit):
    base = root / "episodes" / row["episode_id"]
    info, _ = audit.checked_episode(root, row, state, registration_hash, plant)
    if not isinstance(info["endpoint_capture"], bool):
        raise ValueError(f"Incomplete or unverifiable trace: {row['episode_id']}")
    with gzip.open(base / "trace.json.gz", "rt") as stream:
        trace = json.load(stream)
    stages = [p for p in trace["plans"] if "history" in p]
    replies = [p for p in stages if "reply_received_ns" in p]
    first = stages[0] if stages and "reply_received_ns" in stages[0] else None
    used = {t["plan_id"] for t in trace["ticks"] if t["plan_id"] is not None}
    if len(used) != info["consumed"] or len(replies) != info["returned"]:
        raise ValueError(f"Inconsistent return or queue-use census for {row['episode_id']}")
    for p in replies:
        horizon = p["record"].get("T")
        if horizon is not None and row.get("arm") == "fixed30" and horizon != 30:
            raise ValueError("Fixed planner returned a different horizon")
    def latency(p):
        return (p["reply_received_ns"] - p["release_ns"]) / 1e6
    return dict(capture=info["endpoint_capture"], domain_exit=info["domain_exit"], submitted=len(stages),
                returned=len(replies), consumed=len(used), queues_with_motor_violation=info["applied_violating_motors"],
                status=info["disposition"], trace_sha256=info["trace_sha256"],
                first_ms=latency(first) if first else None, first_used=(first["id"] in used) if first else False,
                all_ms=[latency(p) for p in replies],
                dispositions=dict(Counter(p["status"] for p in trace["plans"])))


def evaluate(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from experiments.hardware_closed_loop import quad_paired_report as audit
    root, arch = args.measure.resolve(), args.original.resolve()
    reg = design.design(arch / "registration.json")
    if reg != read(root / "registration.json"):
        raise ValueError("Unexpected schedule or archived start")
    original_rows = {r["episode_id"]: r for r in read(arch / "registration.json")["episodes"]}
    states = {s["start_id"]: s["state"] for s in reg["starts"]}
    campaign, completion = read(root / "campaign.json"), read(root / "completion.json")
    reg_sha = sha(root / "registration.json")
    if (campaign["host"].split(".")[0] != "orangepi5max" or campaign["machine"] != "aarch64"
            or [campaign["worker_cpu"], campaign["control_cpu"]] != [4,5]
            or campaign["clock"] != "time.monotonic_ns" or campaign["registration_sha256"] != reg_sha
            or completion["usable"] is not True or completion["registration_sha256"] != reg_sha):
        raise ValueError("Invalid board, timing or incomplete campaign")
    ordered = completion["outcomes"]
    if ([r["episode_id"] for r in ordered] != [r["episode_id"] for r in reg["episodes"]]
            or set(p.name for p in (root / "episodes").iterdir() if p.is_dir()) != {r["episode_id"] for r in ordered}):
        raise ValueError("Missing, unexpected or duplicate episodes")
    plant = audit.model.plant(args.hop)
    data = {s["start_id"]: {} for s in reg["starts"]}
    archived_rows = read(arch / "completion.json")["outcomes"]
    original_hashes = {r["episode_id"]:r["trace_sha256"] for r in archived_rows}
    previous_end = 0
    for row, stub in zip(reg["episodes"], ordered, strict=True):
        sid, arm = row["start_id"], row["arm"]
        base = root / "episodes" / row["episode_id"]
        protocol = read(base / "protocol.json")
        marker = read(base / "completion.json")
        setup = read(base / "setup.json")
        if (protocol["begin_monotonic_ns"] < previous_end or stub["session"] != protocol["session"]
                or read(root / "sessions" / stub["session"] / "setup.json") != setup
                or setup["affinity"] != [4] or (arm == "fixed30" and setup.get("declared_mode") != "fixed_refined")):
            raise ValueError("Invalid interleaving, affinity or worker binding")
        if arm == "fixed30":
            if setup["horizon"] != 30 or set(setup["options"]) != {"30"}:
                raise ValueError("Fixed worker setup mismatch")
        elif setup.get("horizons") != list(range(30,61,5)):
            raise ValueError("PACES horizon search grid changed")
        previous_end = marker["checkpoint_monotonic_ns"]
        current = check_source(root, row, states[sid], reg_sha, plant, audit)
        if current["trace_sha256"] != stub["trace_sha256"] or current["status"] != stub["status"]:
            raise ValueError("Online outcome and archived trace disagree")
        data[sid][arm] = current
        if "original_paces" not in data[sid]:
            old = original_rows[row["original_episode_id"]]
            raw = check_source(arch, old, states[sid], design.ARCHIVE_SHA, plant, audit)
            if raw["trace_sha256"] != original_hashes[old["episode_id"]]:
                raise ValueError("Archived trace differs from original completion manifest")
            data[sid]["original_paces"] = raw
    methods = ("original_paces", *design.ARMS)
    summary = {}
    for m in methods:
        v = [outputs[m] for outputs in data.values()]
        summary[m] = dict(captures=sum(e["capture"] for e in v), n=len(v),
                          used_first=sum(e["first_used"] for e in v), used_any=sum(e["consumed"] > 0 for e in v),
                          submitted=sum(e["submitted"] for e in v), returned=sum(e["returned"] for e in v),
                          consumed=sum(e["consumed"] for e in v), violation_count=sum(e["queues_with_motor_violation"] for e in v),
                          first_ms=percentiles([e["first_ms"] for e in v if e["first_ms"] is not None]),
                          return_ms=percentiles([l for e in v for l in e["all_ms"]]))
    if summary["original_paces"]["captures"] != 4:
        raise ValueError("Historical reference differs from the verified 4/12")
    comparisons = {}
    for other in ("original_paces", "fixed30"):
        comps = [(v[other]["capture"],v["optimized_paces"]["capture"]) for v in data.values()]
        comparisons["optimized_minus_"+other] = audit.paired_result(comps)
    args.out.mkdir(exist_ok=True, parents=True)
    for v in data.values():
        for e in v.values():
            del e["all_ms"]
    output = dict(registration_sha256=reg_sha, original_registration_sha256=design.ARCHIVE_SHA,
                  criteria=reg["analysis"], methods=summary, pairs=comparisons, starts=data)
    (args.out / "paired.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    with (args.out / "starts.csv").open("w") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["start_id","method","four_second_capture","first_return_ms","first_queue_used","queues_used","submitted","trace_sha256"])
        for sid in sorted(data):
            for m in methods:
                e=data[sid][m]
                w.writerow([sid,m,int(e["capture"]),e["first_ms"],int(e["first_used"]),e["consumed"],e["submitted"],e["trace_sha256"]])
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure",type=Path,required=True)
    p.add_argument("--original",type=Path,default=ORIGINAL)
    p.add_argument("--repo",type=Path,default=PROJECT/"outputs/certified-horizon-planning")
    p.add_argument("--hop",type=Path,default=PROJECT/"work/hop")
    p.add_argument("--out",type=Path,required=True)
    evaluate(p.parse_args())

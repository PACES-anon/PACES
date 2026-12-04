"""Audit event logs independently and derive paired closed-loop endpoints."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deadline_docking"))
from verify_and_summarize import audit, paired, summarize, write

# Use the same prespecified order as acquisition, also explicitly check coverage.
from run import CONDITIONS, METHODS, SEEDS, MECHANISMS, MECHANISM_SEEDS, design


def mcnemar_exact(gained, lost):
    discordant = gained + lost
    tail = sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
    return min(1., 2 * tail / 2**discordant)


def seed_metrics(row):
    wall = [p["wall_ms"] for p in row["plans"] if p["status"] != "busy"]
    return dict(success=int(row["success"]), pos_error=row["pos_error"],
                lateral_error=abs(row["states"][-1][1]), yaw_error=row["yaw_error"],
                speed_error=row["speed_error"], cost=row["true_cost"],
                command_cost=row["command_cost"], misses=row["misses"], busy=row["busy_skips"],
                failures=row["failures"], p95_ms=float(np.percentile(wall, 95)))


def audit_batch(data, batch, study="main"):
    mechanisms = study == "mechanisms"
    seeds = MECHANISM_SEEDS if mechanisms else SEEDS
    methods = MECHANISMS if mechanisms else METHODS
    path = data / f"batch{batch}.jsonl.gz"
    meta = json.loads((data / f"batch{batch}.meta.json").read_text())
    assert meta["study"] == study and meta["complete"] and meta["batch"] == batch and meta["cap"] == 160
    assert meta["seed_first"] == seeds.start and meta["n_seeds"] == len(seeds)
    assert meta["episodes"] == (120 if mechanisms else 192) and all(v == "1" for v in meta["threads"].values())
    assert meta["native"]["prepared"] and meta["deadline_ms"] == 50 and meta["releases_per_episode"] == 24
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["sha256_raw"]
    groups = defaultdict(list)
    maximum = Counter()
    dispatch = {m: Counter() for m in methods}
    with gzip.open(path, "rt") as stream:
        for expected in design(batch, study):
            raw = stream.readline()
            assert raw, "incomplete episode log"
            row = json.loads(raw)
            assert (row["seed"], row["condition"], row["method"]) == expected
            assert row["deadline_ms"] == 50 and row["cycles"] == 24 and not row["instant"]
            errors = audit(row, 160)
            for name, error in errors.items():
                maximum[name] = max(maximum[name], error)
            dispatch[row["method"]].update(row["backward_dispatch"])
            groups[row["condition"], row["method"]].append(row)
        assert not stream.readline(), "unexpected extra episodes"
    for m in methods:
        assert dict(dispatch[m]) == meta["backward_dispatch"][m], "backend count mismatch"
    return groups, dict(maximum), meta


def describe_group(rows):
    metrics = [seed_metrics(r) for r in rows]
    result = summarize(rows)
    for key in ("pos_error", "lateral_error", "yaw_error", "speed_error", "command_cost"):
        values = [r[key] for r in metrics]
        result["median_" + key] = float(np.median(values))
        result["p95_" + key] = float(np.percentile(values, 95))
        result["mean_" + key] = float(np.mean(values))
    return result


def describe_pairs(candidate, reference, indices, seeds=SEEDS, names=("v3", "v4")):
    assert [r["seed"] for r in reference] == list(seeds) == [r["seed"] for r in candidate]
    differences = []
    for v4, v3 in zip(candidate, reference):
        assert v3["x0"] == v4["x0"] and v3["slip_trace"] == v4["slip_trace"]
        base, new = seed_metrics(v3), seed_metrics(v4)
        item = {"seed": v3["seed"]}
        for key in base:
            item[names[0] + "_" + key] = base[key]
            item[names[1] + "_" + key] = new[key]
            item["delta_" + key] = new[key] - base[key]
        differences.append(item)
    contrasts = paired(candidate, reference, indices)
    for key in ("pos_error", "lateral_error", "yaw_error", "speed_error", "command_cost", "p95_ms", "misses"):
        delta = np.array([r["delta_" + key] for r in differences])
        lo, hi = np.percentile(np.mean(delta[indices], axis=1), [2.5, 97.5])
        contrasts["mean_delta_" + key] = float(np.mean(delta))
        contrasts["lo_" + key], contrasts["hi_" + key] = float(lo), float(hi)
    gain, loss = contrasts["success_candidate_only"], contrasts["success_reference_only"]
    contrasts["both_success"] = sum(r[names[0] + "_success"] and r[names[1] + "_success"] for r in differences)
    contrasts["both_failure"] = sum(not r[names[0] + "_success"] and not r[names[1] + "_success"] for r in differences)
    contrasts["mcnemar_p_two_sided"] = mcnemar_exact(gain, loss)
    return differences, contrasts


def mechanism_reports(data, out):
    groups, maximum, _ = audit_batch(data, 1, "mechanisms")
    draws = np.random.default_rng(20261110).integers(0, len(MECHANISM_SEEDS), size=(10000, len(MECHANISM_SEEDS)))
    summaries = [dict(method=m, **describe_group(groups["disturbed", m])) for m in MECHANISMS]
    contrasts = (("nominal_analytic", "v3"), ("capture_fd", "v3"), ("v4", "capture_fd"),
                 ("v4", "nominal_analytic"), ("v4", "v3"), ("v4", "fixed30"))
    comparisons, cases = [], []
    for candidate, reference in contrasts:
        diff, contrast = describe_pairs(groups["disturbed", candidate], groups["disturbed", reference],
                                        draws, MECHANISM_SEEDS, ("reference", "candidate"))
        comparisons.append(dict(candidate=candidate, reference=reference, **contrast))
        cases.extend(dict(candidate=candidate, reference=reference, **r) for r in diff)
    write(out / "summary.csv", summaries)
    write(out / "paired.csv", comparisons)
    write(out / "per_seed.csv", cases)
    result = dict(unique_seeds=len(MECHANISM_SEEDS), episodes=120, releases=2880,
                  batches=1, maximum_replay_error=maximum)
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def reports(data, out, study="main"):
    if sys.flags.optimize:
        raise RuntimeError("Replay requires Python assertions enabled.")
    out.mkdir(parents=True, exist_ok=True)
    if study == "mechanisms":
        return mechanism_reports(data, out)
    draws = np.random.default_rng(20261110).integers(0, len(SEEDS), size=(10000, len(SEEDS)))
    summaries, comparisons, cases = [], [], []
    max_err, manifests = [], []
    for batch in (1, 2):
        groups, maximum, meta = audit_batch(data, batch)
        max_err.append(maximum)
        manifests.append(meta["sha256"])
        for condition in CONDITIONS:
            reference, candidate = [groups[condition, name] for name in METHODS]
            for name, rows in zip(METHODS, (reference, candidate)):
                summaries.append(dict(batch=batch, condition=condition, method=name, **describe_group(rows)))
            diff, paired_summary = describe_pairs(candidate, reference, draws)
            comparisons.append(dict(batch=batch, condition=condition, **paired_summary))
            cases.extend(dict(batch=batch, condition=condition, **r) for r in diff)
    assert manifests[0] == manifests[1]
    write(out / "summary.csv", summaries)
    write(out / "paired.csv", comparisons)
    write(out / "per_seed.csv", cases)
    primary = next(c for c in comparisons if c["condition"] == "disturbed" and c["batch"] == 1)
    repeat = next(c for c in comparisons if c["condition"] == "disturbed" and c["batch"] == 2)
    result = dict(unique_seeds=len(SEEDS), episodes=384, releases=384 * 24, batches=2,
                  primary_endpoint="disturbed success, batch 1, exact two-sided McNemar",
                  primary_p=primary["mcnemar_p_two_sided"],
                  primary_difference=float(primary["mean_delta_success"]),
                  meets_prespecified_superiority=bool(primary["mean_delta_success"] > 0 and primary["mcnemar_p_two_sided"] < .05),
                  positive_difference_in_repeat=bool(repeat["mean_delta_success"] > 0),
                  maximum_replay_error={k: float(max(r[k] for r in max_err)) for k in max_err[0]})
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", choices=("main", "mechanisms"), default="main")
    args = parser.parse_args()
    print(json.dumps(reports(args.data, args.out, args.study), indent=2))

"""Paired start-cluster intervals for pooled request quantiles, without new runs."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))
ARMS = ("full", "previous_paces", "paces", "fixed_refined")
LABELS = {"full": "Full", "previous_paces": "PACES", "paces": "PACES + cleanup", "fixed_refined": "Fixed SQP"}
STRATA = {"all": slice(None), "first": slice(0, 1), "subsequent": slice(1, None)}
DRAW_COUNT = 1000
SEED_KEY = "runtime_allocation:gc_lifetime_confirmation:paired_request_quantiles:v1"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original_function(path, name, namespace):
    """Reuse the exact repository function without importing native solver code."""
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    require(len(functions) == 1, "Expected one original bootstrap function: " + name)
    module = ast.Module(body=functions, type_ignores=[])
    scope = dict(namespace)
    exec(compile(module, str(path), "exec"), scope)
    return scope[name]


def start_draws(starts):
    common_path = ROOT / "experiments/fixed_nmpc/report.py"
    stratified_path = ROOT / "experiments/first_tick/report.py"
    common = original_function(common_path, "cluster_draws", {"defaultdict": defaultdict, "hashlib": hashlib, "np": np})
    draws = original_function(stratified_path, "draws", {"common": SimpleNamespace(cluster_draws=common)})
    samples = np.array([[row["index"] for row in sample] for sample in draws(starts, SEED_KEY, DRAW_COUNT)], dtype=int)
    require(samples.shape == (1000, 24), "Wrong start-draw shape")
    original_counts = Counter((s["cohort"], s["quadrant"]) for s in starts)
    require(sorted(original_counts.values()) == [6, 6, 6, 6], "Expected six retained starts per quadrant")
    for sample in samples:
        require(Counter((starts[i]["cohort"], starts[i]["quadrant"]) for i in sample) == original_counts,
                "A draw changed quadrant counts")
    return samples, [common_path, stratified_path]


def load(campaign):
    campaign = Path(campaign).resolve()
    registration_path = campaign / "data/registration.json"
    manifest_path = campaign / "data/measured/manifest.json"
    publication_path = campaign / "report/publication.json"
    plot_path = campaign / "report/plot_data.json"
    registration, manifest, publication, plot = map(read, (registration_path, manifest_path, publication_path, plot_path))
    require(publication["ready"] is True, "Unverified report")
    require(digest(registration_path) == publication["registration_sha256"] == manifest["registration_sha256"], "Registration mismatch")
    require(manifest["episodes"] == manifest["expected_episodes"] == 768 and manifest["run_completed"]
            and manifest["error"] is None and not manifest["close_errors"], "Incomplete measured population")
    for path, expected in registration["sources"].items():
        require(digest(ROOT / path) == expected, "Changed frozen source: " + path)
    for path, expected in publication["files"].items():
        require(digest(campaign / "report" / path) == expected, "Changed report file: " + path)
    bindings = {str(p.relative_to(ROOT)): digest(p) for p in
                (Path(__file__).resolve(), registration_path, manifest_path, publication_path, plot_path)}
    episodes = {}
    metadata = {}
    tasks = registration["schedules"]["measured"]
    position = 0
    for shard in manifest["archives"]:
        path = campaign / "data/measured" / shard["file"]
        require(digest(path) == shard["sha256"], "Changed measured shard")
        bindings[str(path.relative_to(ROOT))] = shard["sha256"]
        count = 0
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                task = tasks[position]
                require(all(episode.get(k) == v for k, v in task.items()), "Episode does not match schedule")
                plans = episode["plans"]
                require([p["cycle"] for p in plans] == list(range(20)), "Missing release")
                require(all(p["delivery_status"] != "busy" and type(p["wall_ns"]) is int and p["wall_ns"] >= 0 for p in plans),
                        "A scheduled release lacks a request latency")
                start = episode["start_id"]
                meta = {"start_id": start, "cohort": episode["cohort"],
                        "quadrant": "".join("+" if v > 0 else "-" for v in episode["x0"][:2]),
                        "x0_sha256": hashlib.sha256(json.dumps(episode["x0"], separators=(",", ":")).encode()).hexdigest()}
                require(start not in metadata or metadata[start] == meta, "Start metadata changed across arms/conditions")
                metadata[start] = meta
                key = episode["phase"], episode["budget_ms"], episode["mode"], start, episode["condition"]
                require(key not in episodes, "Duplicate episode key")
                episodes[key] = {"wall_ms": [p["wall_ns"] * 1e-6 for p in plans],
                                 "history": [p.get("episode_warm_started") for p in plans]}
                position += 1
                count += 1
        require(count == shard["episodes"], "Shard census changed")
    require(position == len(tasks) == len(episodes) == 768 and len(metadata) == 24, "Wrong complete population")
    starts = [metadata[k] | {"index": i} for i, k in enumerate(sorted(metadata))]
    arrays, histories = {}, {}
    for phase, budget in GROUPS:
        group = next(g for g in plot["measured_groups"] if (g["phase"], g["budget_ms"]) == (phase, budget))
        for arm in ARMS:
            selected = [[episodes[(phase, budget, arm, s["start_id"], condition)] for condition in ("nominal", "gust")] for s in starts]
            a = np.asarray([[e["wall_ms"] for e in cases] for cases in selected], dtype=float)
            h = np.asarray([[e["history"] for e in cases] for cases in selected], dtype=object)
            require(a.shape == h.shape == (24, 2, 20), "Missing paired condition/start/request")
            original = group["methods"][arm]["statistics"]
            require(abs(np.percentile(a, 95) - original["requests_p95_ms"]) < 1e-12
                    and abs(np.percentile(a, 50) - original["requests_p50_ms"]) < 1e-12
                    and abs(np.percentile(a[:, :, :1], 95) - original["first_request_p95_ms"]) < 1e-12,
                    "Raw pooled or first quantile differs from report")
            arrays[(phase, budget, arm)], histories[(phase, budget, arm)] = a, h
    return starts, arrays, histories, bindings, len(registration["sources"])


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def difference_tex(rows):
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Order / budget & Requests & $n$ & $\Delta$P50 [95\% CI] & $\Delta$P95 [95\% CI] \\", r"\midrule"]
    for i, r in enumerate(rows):
        if i and i % 3 == 0:
            lines.append(r"\addlinespace[2pt]")
        label = {"all": "All", "first": "First (cold)", "subsequent": "Later (warm)"}[r["stratum"]]
        cell = lambda q: f"{r[q + '_difference_ms']:+.3f} [{r[q + '_difference_low_ms']:+.3f}, {r[q + '_difference_high_ms']:+.3f}]"
        lines.append(f"{r['phase'].title()} / {r['budget_ms']} & {label} & {r['requests_per_arm']} & {cell('p50')} & {cell('p95')} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Milliseconds; cleanup minus PACES. Negative values favor cleanup.",
              "% 1000 paired start-cluster draws within cohort/quadrant; both disturbances and every request remain paired.",
              "% Intervals quantify retained-start sampling variation conditional on these recorded runs, not hardware scheduling."]
    return "\n".join(lines) + "\n"


def arms_tex(rows):
    lines = [r"\begin{tabular}{@{}llrrr@{}}", r"\toprule",
             r"Order / budget & Method & All P50/P95 & First P50/P95 & Later P50/P95 \\",
             r" & & \multicolumn{3}{c}{Complete request latency (ms)} \\", r"\midrule"]
    for i, (phase, budget) in enumerate(GROUPS):
        if i:
            lines.append(r"\addlinespace[2pt]")
        for arm in ARMS:
            rs = {r["stratum"]: r for r in rows if (r["phase"], r["budget_ms"], r["mode"]) == (phase, budget, arm)}
            cells = [f"{rs[s]['p50_ms']:.3f}/{rs[s]['p95_ms']:.3f}" for s in STRATA]
            lines.append(f"{phase.title()} / {budget} & {LABELS[arm]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              "% Per arm/group: all960, first48, later912. First/later is defined by release index for every method.",
              "% Fixed SQP has unknown recorded history state; do not relabel it cold/warm. Full bootstrap CIs are in group_statistics.csv."]
    return "\n".join(lines) + "\n"


def build(campaign, target):
    require(not target.exists(), "Use a fresh bootstrap output directory")
    starts, arrays, histories, bindings, source_count = load(campaign)
    indices, reused = start_draws(starts)
    bindings.update({str(p.relative_to(ROOT)): digest(p) for p in reused})
    stats, differences, samples = [], [], {}
    for phase, budget in GROUPS:
        for arm in ARMS:
            original, history = arrays[(phase, budget, arm)], histories[(phase, budget, arm)]
            for stratum, selection in STRATA.items():
                raw = original[:, :, selection]
                draws = raw[indices].reshape(DRAW_COUNT, -1)
                values = np.percentile(draws, [50, 95], axis=1).T
                samples[(phase, budget, arm, stratum)] = values
                flags = history[:, :, selection].ravel()
                cold = sum(x is False for x in flags)
                warm = sum(x is True for x in flags)
                unknown = len(flags) - cold - warm
                label = "unknown" if unknown == len(flags) else "mixed_or_unknown" if unknown else "cold" if cold == len(flags) else "warm" if warm == len(flags) else "mixed_cold_warm"
                row = {"phase": phase, "budget_ms": budget, "mode": arm, "label": LABELS[arm], "stratum": stratum,
                       "history_label": label, "starts": 24, "episodes": 48, "requests": int(raw.size),
                       "cold_requests": int(cold), "warm_requests": int(warm), "unknown_history_requests": int(unknown),
                       "bootstrap_draws": DRAW_COUNT}
                for j, q in enumerate((50, 95)):
                    lo, hi = interval(values[:, j])
                    row.update({f"p{q}_ms": float(np.percentile(raw, q)), f"p{q}_low_ms": lo, f"p{q}_high_ms": hi,
                                f"p{q}_interval_degenerate": lo == hi})
                stats.append(row)
        for stratum in STRATA:
            left = next(r for r in stats if (r["phase"], r["budget_ms"], r["mode"], r["stratum"]) == (phase, budget, "paces", stratum))
            right = next(r for r in stats if (r["phase"], r["budget_ms"], r["mode"], r["stratum"]) == (phase, budget, "previous_paces", stratum))
            require(left["history_label"] == right["history_label"] == {"all": "mixed_cold_warm", "first": "cold", "subsequent": "warm"}[stratum], "Cannot equate PACES first/later with cold/warm")
            delta = samples[(phase, budget, "paces", stratum)] - samples[(phase, budget, "previous_paces", stratum)]
            row = {"phase": phase, "budget_ms": budget, "stratum": stratum, "history_label": left["history_label"],
                   "candidate": "paces", "comparator": "previous_paces", "starts": 24, "episodes_per_arm": 48,
                   "requests_per_arm": left["requests"], "bootstrap_draws": DRAW_COUNT}
            for j, q in enumerate((50, 95)):
                lo, hi = interval(delta[:, j])
                point = left[f"p{q}_ms"] - right[f"p{q}_ms"]
                row.update({f"p{q}_difference_ms": point, f"p{q}_difference_low_ms": lo, f"p{q}_difference_high_ms": hi,
                            f"p{q}_difference_percent": 100 * point / right[f"p{q}_ms"],
                            f"p{q}_interval_degenerate": lo == hi,
                            f"p{q}_bootstrap_negative_fraction": float(np.mean(delta[:, j] < 0))})
            differences.append(row)
    target.mkdir(parents=True)
    csv_file(target / "group_statistics.csv", stats)
    csv_file(target / "paired_quantile_differences.csv", differences)
    (target / "paired_quantile_table.tex").write_text(difference_tex(differences))
    (target / "four_arm_quantile_table.tex").write_text(arms_tex(stats))
    np.savez_compressed(target / "bootstrap_samples.npz", start_indices=indices,
                        **{"__".join(map(str, key)): value for key, value in samples.items()})
    caption = (
        "Complete request P50 and P95, retaining every attempted request. Each order/budget/method contains 24 starts, "
        "48 episodes and 960 requests: 48 first and 912 subsequent. First/subsequent uses cycle 0/>0 for all methods. "
        "PACES first/subsequent exactly match recorded cold/warm history; Fixed SQP history is unknown and is not relabeled. "
        "Differences are PACES + cleanup minus PACES in milliseconds. Each of 1000 paired bootstrap draws samples six starts "
        "with replacement within each of the four retained cohort/quadrant strata. Both nominal/gust episodes, every request, "
        "all four methods and all four order/budget groups remain together for each sampled start. Quantiles are recomputed "
        "over each draw's pooled individual request latencies before subtracting the paired arm quantiles; neither per-flight "
        "means nor averages of per-flight quantiles are used. Intervals are 2.5/97.5 percentile bounds, conditional on these "
        "recorded runs and retained starts; they do not quantify independent-run hardware-scheduling uncertainty. "
        "No correction for multiple comparisons is applied; bootstrap negative fractions are descriptive, not p-values.\n")
    (target / "caption.txt").write_text(caption)
    report = {"schema": 1, "source_sha256": digest(__file__), "registered_sources_verified": source_count,
              "bindings": bindings, "bootstrap": {"draws": DRAW_COUNT, "seed_key": SEED_KEY,
                "method": "Existing first_tick.report.draws and fixed_nmpc.report.cluster_draws functions reused exactly via AST",
                "interval": "95% pointwise percentile, 2.5 and 97.5 percentiles", "quantile": "NumPy linear interpolation",
                "numpy_version": np.__version__,
                "paired_difference": "quantile(pooled cleanup requests) minus quantile(pooled PACES requests) within each shared draw",
                "starts": starts, "draw_indices_sha256": hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest()},
              "groups": stats, "paired_differences": differences, "caption": caption,
              "files": {p.name: digest(p) for p in sorted(target.iterdir())}}
    (target / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=ROOT / "experiments/gc_lifetime_confirmation/rental")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.campaign, args.out)
    print(json.dumps(result["paired_differences"], indent=2))

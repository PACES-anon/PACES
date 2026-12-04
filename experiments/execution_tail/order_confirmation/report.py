"""Offline supplementary report; no numerical solver imports or new timings.

Run the registered order_confirmation.run verify first. This report checks its
hashed evidence and independently regenerates the schedule and latency
statistics; it does not replace that complete numerical verification.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PASSES = ("primary_1", "reverse_1", "primary_2", "reverse_2", "primary_3", "reverse_3")
MODES = ("full", "paces", "previous_paces")
PERMUTATIONS = tuple(itertools.permutations(MODES))
SEED, DRAWS = 2026111206, 1000
LABELS = {"full": "Full search", "previous_paces": "Previous PACES", "paces": "PACES"}
COLORS = {"full": "#A5BCC8", "previous_paces": "#78889E", "paces": "#303457"}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def statistics(values):
    if not values or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("Every submitted timing must remain finite and present")
    return {"count": len(values), **{key: float(np.percentile(values, q))
            for key, q in (("p50", 50), ("p95", 95), ("p99", 99))},
            "max": max(values), "total": sum(values)}


def compact_result(result):
    for key in ("wall_ns", "thread_cpu_ns", "gc_collection_ns"):
        if not isinstance(result.get(key), int) or result[key] < 0:
            raise ValueError("Missing or invalid request timing")
    for key in ("gc_collections", "gc_generation_ns"):
        values = result.get(key)
        if not isinstance(values, list) or len(values) != 3 or any(not isinstance(v, int) or v < 0 for v in values):
            raise ValueError("Missing explicit GC coverage")
    if sum(result["gc_generation_ns"]) != result["gc_collection_ns"]:
        raise ValueError("GC generation durations do not sum to the request duration")
    return {key: result.get(key) for key in (
        "wall_ns", "thread_cpu_ns", "wall_minus_thread_cpu_ns", "certificate_ns", "gc_collection_ns",
        "gc_collections", "gc_generation_ns", "voluntary_context_switches", "involuntary_context_switches")
    } | {"valid": "error" not in result}


def evidence(data, immediate):
    """Check recorded verification and hashes without loading numerical code."""
    data, immediate = Path(data), Path(immediate)
    manifest = json.loads((data/"manifest.json").read_text())
    summary = json.loads((data/"summary.json").read_text())
    registration = json.loads((data/"registration.json").read_text())
    for flag in ("sources_unchanged", "dependencies_unchanged"):
        if manifest.get(flag) is not True:
            raise ValueError("Unverified source/dependency freeze")
    if not summary.get("verified") or not summary.get("schedule_balance", {}).get("balanced"):
        raise ValueError("A successful complete registered numerical verification is required")
    if summary.get("main_result_replaced") is not False or summary.get("selection_changed") is not False:
        raise ValueError("Supplementary audit cannot replace the primary result or reselect")
    if manifest["archive"] != "pairs.jsonl.gz" or digest(data/"pairs.jsonl.gz") != manifest["archive_sha256"]:
        raise ValueError("Raw archive hash changed")
    if digest(data/"registration.json") != manifest["registration_sha256"]:
        raise ValueError("Registration hash changed")
    if any(manifest.get(key) != value for key, value in registration.items()):
        raise ValueError("Registration differs from the observed manifest")
    source = json.loads((immediate/"manifest.json").read_text())
    replay = json.loads((immediate/"audit/verification.json").read_text())
    if (digest(immediate/"manifest.json") != manifest["source_manifest_sha256"] or
            digest(immediate/"audit/verification.json") != manifest["source_replay_sha256"] or
            not replay.get("verified") or replay["manifest_sha256"] != manifest["source_manifest_sha256"]):
        raise ValueError("Original immediate replay evidence changed")
    if source["sources"] != manifest["main_sources"] or source["config"] != manifest["config"]:
        raise ValueError("Source configuration or numerical registry changed")
    if len(manifest["sources"]) != 119 or len(manifest["main_sources"]) != 117:
        raise ValueError("Unexpected frozen source population")
    for relative, expected in manifest["sources"].items():
        if digest(ROOT/relative) != expected:
            raise ValueError("Frozen source hash changed: "+relative)
    for archive in source["archives"]:
        if digest(immediate/archive["file"]) != archive["sha256"]:
            raise ValueError("Source immediate archive changed")
    if manifest["fixture_registry"] != registration["fixture_registry"]:
        raise ValueError("Fixture registry changed")
    return manifest, summary


def read_rows(data, manifest):
    registry = manifest["fixture_registry"]
    if len(registry) != 144 or registry != sorted(registry):
        raise ValueError("Incomplete canonical fixture registry")
    expected = [(phase, p, i) for p, phase in enumerate(PASSES)
                for i in (range(144) if p % 2 == 0 else reversed(range(144)))]
    scheduled = [[phase, i, list(PERMUTATIONS[(i//3+i%3+p) % 6])] for phase, p, i in expected]
    if value_hash(scheduled) != manifest["schedule_sha256"]:
        raise ValueError("Registered six-pass schedule changed")
    samples, rows = {}, []
    with gzip.open(Path(data)/"pairs.jsonl.gz", "rt") as stream:
        for number, line in enumerate(stream):
            if number >= len(expected):
                raise ValueError("Extra raw confirmation row")
            raw = json.loads(line)
            phase, p, i = expected[number]
            sample = raw["sample"]
            if (raw["timing_order"] != phase or raw["fixture_index"] != i or
                    [sample["case_id"], sample["cycle"]] != registry[i] or
                    raw["solver_execution_order"] != list(PERMUTATIONS[(i//3+i%3+p) % 6])):
                raise ValueError("Raw pass, input or arm order differs from registration")
            if sample["input_sha256"] != value_hash({key: sample[key] for key in
                    ("state", "previous_controls", "elapsed_stages")}):
                raise ValueError("Complete input hash changed")
            if p == 0:
                samples[i] = sample
            elif samples[i] != sample:
                raise ValueError("A repeated input or source observation changed")
            for kind in ("comparison", "source_replay", "old_backend_regression"):
                if not raw[kind].get("matched") or not raw[kind].get("bitwise"):
                    raise ValueError("Recorded numerical verification failed")
            rows.append({"pass": phase, "case_id": sample["case_id"], "cycle": sample["cycle"],
                         "start_id": sample["start_id"], "input_sha256": sample["input_sha256"],
                         **{mode: compact_result(raw[mode]) for mode in MODES}})
    if len(rows) != 864 or value_hash([samples[i] for i in range(144)]) != manifest["samples_sha256"]:
        raise ValueError("Raw confirmation population or complete source fixture changed")
    return rows


def tail_groups(rows):
    output = []
    for phase in PASSES:
        selected = [row for row in rows if row["pass"] == phase]
        for mode in MODES:
            records = [row[mode] for row in selected]
            first = [row[mode] for row in selected if row["cycle"] == 0]
            output.append({"pass": phase, "mode": mode, "requests": len(records),
                "valid_requests": sum(r["valid"] for r in records), "first_requests": len(first),
                "first_requests_above_5_ms": sum(r["wall_ns"] > 5_000_000 for r in first),
                "requests_above_50_ms": sum(r["wall_ns"] > 50_000_000 for r in records),
                "requests_above_100_ms": sum(r["wall_ns"] > 100_000_000 for r in records),
                "wall_ms": statistics([r["wall_ns"]*1e-6 for r in records]),
                "thread_cpu_ms": statistics([r["thread_cpu_ns"]*1e-6 for r in records]),
                "first_wall_ms": statistics([r["wall_ns"]*1e-6 for r in first]),
                "gc_collection_ms": statistics([r["gc_collection_ns"]*1e-6 for r in records]),
                "gc_known_requests": len(records), "requests_with_gc": sum(any(r["gc_collections"]) for r in records),
                "gc_collections_by_generation": [sum(r["gc_collections"][g] for r in records) for g in range(3)],
                "gc_ms_by_generation": [sum(r["gc_generation_ns"][g] for r in records)*1e-6 for g in range(3)],
                "switch_diagnostic_known_requests": sum(r["involuntary_context_switches"] is not None for r in records),
                "involuntary_switch_requests": sum((r["involuntary_context_switches"] or 0) > 0 for r in records)})
    return output


def paired_interval(rows, phase, population="all", component="wall_ns", draws=DRAWS, seed=SEED):
    """Paired start blocks preserve both conditions and every chosen cycle."""
    selected = [row for row in rows if row["pass"] == phase and (population == "all" or row["cycle"] == 0)]
    if population not in ("all", "first") or component not in ("wall_ns", "thread_cpu_ns"):
        raise ValueError("Unknown preregistered report population or timing component")
    starts = sorted({row["start_id"] for row in selected})
    blocks = [[row for row in selected if row["start_id"] == start] for start in starts]
    size = 6 if population == "all" else 2
    for block in blocks:
        signatures = {(row["case_id"], row["cycle"]) for row in block}
        if len(block) != size or len(signatures) != size or len({row["case_id"] for row in block}) != 2:
            raise ValueError("Both conditions and all cycles must remain inside each paired start block")
    if not starts:
        raise ValueError("Empty paired population")
    arrays = {mode: np.array([[row[mode][component]*1e-6 for row in block] for block in blocks])
              for mode in ("previous_paces", "paces")}
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Missing paired timing cannot be dropped")
    if np.min(arrays["previous_paces"]) <= 0:
        raise ValueError("Percentage intervals require positive baseline request durations")
    indices = np.random.default_rng(seed).integers(0, len(starts), (draws, len(starts)))
    observed = {mode: float(np.percentile(values, 95)) for mode, values in arrays.items()}
    sampled = {mode: np.percentile(values[indices].reshape(draws, -1), 95, axis=1) for mode, values in arrays.items()}
    delta = sampled["paces"]-sampled["previous_paces"]
    percent = 100*(sampled["paces"]/sampled["previous_paces"]-1)
    lo, hi = np.percentile(delta, (2.5, 97.5))
    plo, phi = np.percentile(percent, (2.5, 97.5))
    old, new = observed["previous_paces"], observed["paces"]
    return {"pass": phase, "population": population, "component": component, "starts": len(starts),
        "observations": len(selected), "observations_per_start": size, "draws": draws, "seed": seed,
        "previous_paces_p95_ms": old, "paces_p95_ms": new, "paces_minus_previous_p95_ms": new-old,
        "p95_change_percent": 100*(new/old-1), "delta_ci_low_ms": float(lo), "delta_ci_high_ms": float(hi),
        "change_ci_low_percent": float(plo), "change_ci_high_percent": float(phi),
        "point_improves": new < old, "interval_below_zero": bool(hi < 0)}


def assert_close(actual, expected):
    if isinstance(actual, dict):
        if any(key not in expected for key in actual):
            raise ValueError("Reported timing field is absent from verified summary")
        for key in actual: assert_close(actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        if len(actual) != len(expected): raise ValueError("Verified timing population changed")
        for a, b in zip(actual, expected): assert_close(a, b)
    elif isinstance(actual, float):
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Raw timing statistic differs from verified summary")
    elif actual != expected:
        raise ValueError("Raw request counts differ from verified summary")


def extract(data, immediate):
    manifest, verified = evidence(data, immediate)
    rows = read_rows(data, manifest)
    groups = tail_groups(rows)
    for group in groups:
        original = next(item for item in verified["timing_by_order"] if item["order"] == group["pass"] and item["mode"] == group["mode"])
        assert_close({key: value for key, value in group.items() if key not in ("pass", "gc_ms_by_generation")}, original)
    intervals = [paired_interval(rows, phase, population, component) for phase in PASSES
                 for population in ("all", "first") for component in ("wall_ns", "thread_cpu_ns")]
    all_wall = [row for row in intervals if row["population"] == "all" and row["component"] == "wall_ns"]
    counts = []
    for mode in MODES:
        selected = [group for group in groups if group["mode"] == mode]
        counts.append({"mode": mode, **{key: sum(group[key] for group in selected) for key in (
            "requests", "valid_requests", "first_requests", "first_requests_above_5_ms",
            "requests_above_50_ms", "requests_above_100_ms", "gc_known_requests", "requests_with_gc")},
            "maximum_wall_ms": max(group["wall_ms"]["max"] for group in selected),
            "gc_collections_by_generation": [sum(group["gc_collections_by_generation"][g] for group in selected) for g in range(3)]})
    return {"schema": 1, "role": "Supplementary six-pass ordering confirmation; original four-pass primary results remain separate",
        "main_result_replaced": False, "selection_changed": False,
        "pairs": len(rows), "timed_requests": 3*len(rows),
        "archived_observations": 144, "unique_starts": len({row["start_id"] for row in rows}),
        "unique_input_hashes": len({row["input_sha256"] for row in rows}),
        "correctness": {key: verified[key] for key in ("verified", "bitwise_matches", "source_replay_bitwise_matches",
            "old_backend_regression_bitwise_matches", "excluded_candidate_checks", "excluded_candidate_failures")},
        "tails": groups, "paired_intervals": intervals, "counts_across_all_passes": counts,
        "new_vs_previous_all_wall": {
            "point_improves_passes": sum(row["point_improves"] for row in all_wall),
            "interval_below_zero_passes": sum(row["interval_below_zero"] for row in all_wall),
            "passes": 6, "p95_change_percent_span": [min(row["p95_change_percent"] for row in all_wall),
                                                       max(row["p95_change_percent"] for row in all_wall)]},
        "uncertainty": {"draws": DRAWS, "seed": SEED, "interval": "95% percentile interval; linear quantiles",
            "cluster": "Paired start block; two conditions and all retained cycles travel together; same resampling indices across all passes/components",
            "scope": "Input heterogeneity within each measured pass, not a confidence interval for machine-scheduling variation",
            "population": "Every submitted request, including errors, tails and GC; first-cycle subset remains separately labeled"},
        "provenance": {"manifest_sha256": digest(Path(data)/"manifest.json"),
            "registration_sha256": digest(Path(data)/"registration.json"), "archive_sha256": manifest["archive_sha256"],
            "registered_summary_sha256": digest(Path(data)/"summary.json"),
            "immediate_manifest_sha256": manifest["source_manifest_sha256"],
            "immediate_replay_sha256": manifest["source_replay_sha256"],
            "dependency_manifest_sha256": manifest["dependency_manifest_sha256"],
            "report_source_sha256": digest(__file__), "frozen_numerical_sources": manifest["sources"],
            "verification_scope": "Registered numerical run.verify completed separately; this no-solver report rechecks hashes, schedule and all displayed raw timing statistics"}}


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flatten(row):
    result = {}
    for key, value in row.items():
        if isinstance(value, dict): result.update({key+"_"+subkey: item for subkey, item in value.items()})
        else: result[key] = json.dumps(value) if isinstance(value, list) else value
    return result


def label(phase):
    return ("P" if phase.startswith("primary") else "R")+phase.rsplit("_", 1)[-1]


def figure(result, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6}):
        fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.45))
        fig.subplots_adjust(left=.075, right=.985, bottom=.25, top=.76, wspace=.34)
        for mode, marker in (("full", "s"), ("previous_paces", "^"), ("paces", "o")):
            values = [next(row["wall_ms"]["p95"] for row in result["tails"] if row["pass"] == phase and row["mode"] == mode) for phase in PASSES]
            axes[0].plot(range(6), values, marker=marker, color=COLORS[mode], lw=1,
                         markersize=3.8, markerfacecolor=COLORS[mode] if mode == "paces" else "white")
        intervals = [next(row for row in result["paired_intervals"] if row["pass"] == phase and
                     row["population"] == "all" and row["component"] == "wall_ns") for phase in PASSES]
        # Draw intervals independently of the point; percentile intervals need
        # not contain the observed estimator in a small clustered sample.
        for index, row in enumerate(intervals):
            axes[1].plot([index, index], [row["delta_ci_low_ms"], row["delta_ci_high_ms"]], color=COLORS["paces"], lw=1.1)
            axes[1].plot([index-.07, index+.07], [row["delta_ci_low_ms"]]*2, color=COLORS["paces"], lw=.8)
            axes[1].plot([index-.07, index+.07], [row["delta_ci_high_ms"]]*2, color=COLORS["paces"], lw=.8)
            axes[1].plot(index, row["paces_minus_previous_p95_ms"], "o", color=COLORS["paces"], markersize=3.8)
        axes[1].axhline(0, color="#8B929B", ls=(0, (3, 3)), lw=.65)
        axes[0].set_ylabel("End-to-end P95 (ms)")
        axes[1].set_ylabel("PACES − previous P95 (ms)")
        axes[0].set_title("(a) All requests, six registered passes", loc="left", fontsize=7.4, pad=7)
        axes[1].set_title("(b) Paired start-cluster intervals", loc="left", fontsize=7.4, pad=7)
        for ax in axes:
            ax.set_xticks(range(6), [label(phase) for phase in PASSES])
            ax.set_xlim(-.3, 5.3); ax.set_xlabel("Timing pass")
            ax.grid(axis="y", color="#E7EAED", lw=.45); ax.set_axisbelow(True)
            ax.tick_params(length=2.5, width=.6, pad=3)
        handles = [Line2D([], [], color=COLORS[mode], marker=marker, lw=1, markersize=3.8,
                          markerfacecolor=COLORS[mode] if mode == "paces" else "white", label=LABELS[mode])
                   for mode, marker in (("full", "s"), ("previous_paces", "^"), ("paces", "o"))]
        fig.legend(handles=handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.01),
                   columnspacing=1.8, handlelength=2, fontsize=7)
        fig.text(.5, .035, "95% intervals: 1,000 paired start-block resamples; input heterogeneity, not scheduling uncertainty.",
                 ha="center", fontsize=6.5, color="#59616A")
        for extension in ("pdf", "svg"):
            fig.savefig(out/("order_confirmation."+extension))
        fig.savefig(out/"order_confirmation.png", dpi=350)
        plt.close(fig)


def report(data, immediate, out, figure_dir=None):
    result = extract(data, immediate)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    write_csv(out/"tails.csv", [flatten(row) for row in result["tails"]])
    write_csv(out/"paired_p95.csv", result["paired_intervals"])
    write_csv(out/"all_pass_counts.csv", [flatten(row) for row in result["counts_across_all_passes"]])
    lines = ["# Supplementary ordering confirmation", "", result["role"]+".", "",
             f"{result['pairs']} Full/PACES pairs and {result['pairs']} previous/new PACES pairs; "
             f"{result['timed_requests']} timed requests; {result['unique_input_hashes']} unique complete-input hashes from 24 starts.", "",
             "All six registered passes remain included. Differences below are PACES minus previous PACES; negative values favor PACES.", "",
             "| Pass | Previous P95 (ms) | PACES P95 (ms) | Change | Paired ΔP95 95% interval (ms) |",
             "|---|---:|---:|---:|---:|"]
    for row in result["paired_intervals"]:
        if row["population"] == "all" and row["component"] == "wall_ns":
            lines.append(f"| {label(row['pass'])} | {row['previous_paces_p95_ms']:.4f} | {row['paces_p95_ms']:.4f} | "
                         f"{row['p95_change_percent']:+.2f}% | [{row['delta_ci_low_ms']:+.4f}, {row['delta_ci_high_ms']:+.4f}] |")
    lines += ["", "The intervals use 1,000 paired start-block resamples with fixed seed 2026111206. Both conditions and all selected cycles remain together. "
              "They characterize input heterogeneity within each measured pass, not uncertainty from workstation scheduling.", "",
              "| Method | First requests >5 ms | Maximum (ms) | Requests >50 / >100 ms | GC collections (gen. 0/1/2) |",
              "|---|---:|---:|---:|---:|"]
    for row in result["counts_across_all_passes"]:
        lines.append(f"| {LABELS[row['mode']]} | {row['first_requests_above_5_ms']}/{row['first_requests']} | "
                     f"{row['maximum_wall_ms']:.4f} | {row['requests_above_50_ms']} / {row['requests_above_100_ms']} | "
                     + "/".join(map(str,row['gc_collections_by_generation']))+" |")
    lines += ["", "Counts above aggregate all six repeated passes; they are not additional independent starts. A lower P95 does not establish fewer first-tick misses.", "",
              "`tails.csv` retains every method and pass: P50/P95/P99/maximum, strict >50/>100 ms counts, first-cycle >5 ms and first-cycle quantiles, CPU and GC. "
              "`paired_p95.csv` also includes separately labeled first-cycle and CPU comparisons. No GC observation or tail was removed.", ""]
    (out/"report.md").write_text("\n".join(lines))
    if figure_dir is not None: figure(result, figure_dir)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--immediate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    args = parser.parse_args()
    result = report(args.data, args.immediate, args.out, args.figure_dir)
    print(json.dumps(result["new_vs_previous_all_wall"], indent=2))

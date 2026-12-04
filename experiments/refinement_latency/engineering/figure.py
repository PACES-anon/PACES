"""Plot the verified refinement-latency study without recomputing its statistics.

Run after ``make refinement-latency-check``. The three panels use the measured-delay
report, not offline replay latency. The raw same-input summary is checked
against the report's embedded verification before any artifact is written.
No solver, quantile, bootstrap, observation selection or timing runs here.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))
MODES = ("fixed_refined", "previous_paces", "full", "paces")
LABELS = {"fixed_refined": "Fixed SQP", "previous_paces": "Previous PACES",
          "full": "Full scan", "paces": "PACES"}
POINT = "paired_sum_cost_change_percent"
LOW, HIGH = POINT + "_low", POINT + "_high"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def key(row):
    return row["phase"], int(row["budget_ms"]), row["mode"]


def indexed(rows):
    expected = {(phase, budget, mode) for phase, budget in GROUPS for mode in MODES}
    table = {key(row): row for row in rows}
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError("Require all four methods in every primary/reverse 50/100 ms group")
    return table


def check_csv(table, path):
    """Confirm the export is exactly the same report view, including counts."""
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if row["phase"] != "pooled"]
    exported = indexed(rows)
    for identity, row in table.items():
        for name, expected in row.items():
            value = exported[identity][name]
            if isinstance(expected, dict):
                value = json.loads(value)
            elif isinstance(expected, bool):
                if value not in ("True", "False"):
                    raise ValueError("Malformed Boolean in report CSV: " + name)
                value = value == "True"
            elif isinstance(expected, int):
                value = int(value)
            elif isinstance(expected, float):
                value = float(value)
            elif expected is None:
                value = None if value == "" else value
            if value != expected:
                raise ValueError("CSV differs from the JSON report: " + name)


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("Missing/nonfinite archived statistic: " + label)
    return value


def validate_rows(first_rows, cost_rows):
    """Keep actual denominators and incomplete-cost exclusions explicit."""
    first = indexed(first_rows)
    cost = indexed([row for row in cost_rows if row["phase"] != "pooled"])
    points = []
    for phase, budget in GROUPS:
        for mode in MODES:
            row, pair = first[phase, budget, mode], cost[phase, budget, mode]
            n = row["first_requests"]
            if type(n) is not int or n <= 0 or row["episodes"] != n:
                raise ValueError("Invalid first-request population")
            if row["cohort"] != "retained" or row["condition"] != "all":
                raise ValueError("Require complete retained nominal/gust groups")
            if row["first_request_known_count"] != n or row["first_request_unknown_count"] != 0:
                raise ValueError("Missing first requests cannot be omitted from a publication figure")
            p95 = finite(row["first_request_p95_ms"], "first-request P95")
            if p95 < 0:
                raise ValueError("Negative first-request latency")
            for name in ("first_requests_above_5_ms", "first_valid_requests", "first_on_time_requests",
                         "first_installed_requests", "first_scheduled_requests"):
                if type(row[name]) is not int or not 0 <= row[name] <= n:
                    raise ValueError("Invalid first-request count: " + name)
            ticks = row["first_install_delay_ticks"]
            if (not isinstance(ticks, dict) or any(not str(tick).isdigit() or int(tick) < 1
                    or str(int(tick)) != str(tick) or type(count) is not int or count < 0
                    for tick, count in ticks.items())
                    or sum(ticks.values()) != row["first_installed_requests"]):
                raise ValueError("Actual installation histogram differs from its count")
            if pair["condition"] != "all" or pair["comparator"] != "fixed_refined" or pair["pairs"] != n:
                raise ValueError("Cost contrast has a different population/comparator")
            complete, excluded = pair["paired_complete_cost_cases"], pair["incomplete_cost_exclusions"]
            if (type(complete) is not int or type(excluded) is not int
                    or complete <= 0 or excluded < 0 or complete + excluded != n):
                raise ValueError("Incomplete cost-pair accounting")
            value, low, high = (finite(pair[field], field) for field in (POINT, LOW, HIGH))
            if low > high or pair["cost_bootstrap_valid_draws"] <= 0:
                raise ValueError("Invalid archived paired cost interval")
            if mode == "fixed_refined" and (value != 0 or low != 0 or high != 0):
                raise ValueError("Fixed SQP self-contrast must be the explicit zero reference")
            installed = ticks.get("1", 0)  # An absent bin in a complete histogram is exactly zero.
            points.append({"phase": phase, "budget_ms": budget, "mode": mode,
                           "label": LABELS[mode], "first_requests": n,
                           "first_request_p95_ms": p95,
                           "first_requests_above_5_ms": row["first_requests_above_5_ms"],
                           "first_valid_requests": row["first_valid_requests"],
                           "first_on_time_requests": row["first_on_time_requests"],
                           "first_installed_requests": row["first_installed_requests"],
                           "actual_first_tick_count": installed,
                           "actual_first_tick_percent": 100.0 * installed / n,
                           "paired_complete_cost_cases": complete,
                           "incomplete_cost_exclusions": excluded,
                           "cost_change_percent_vs_fixed": value,
                           "cost_change_percent_vs_fixed_low": low,
                           "cost_change_percent_vs_fixed_high": high,
                           "cost_bootstrap_valid_draws": pair["cost_bootstrap_valid_draws"],
                           "cost_bootstrap_empty_draws": pair["cost_bootstrap_empty_draws"]})
    return points, first, cost


def check_publication(publication, points, hashes):
    """Require the separately archived publication view of the same reports."""
    provenance = publication["provenance"]
    for name, relative in (("measured_report", "measured/report/all.json"),
                           ("measured_manifest", "measured/manifest.json"),
                           ("measured_replay", "measured/audit/verification.json"),
                           ("same_input_summary", "same_input/summary.json"),
                           ("same_input_manifest", "same_input/manifest.json")):
        if provenance["files"][relative] != hashes[name]:
            raise ValueError("Publication metrics refer to a different report/archive: " + relative)
    for name, path in (("extractor_source_sha256", HERE / "engineering/publication_metrics.py"),
                       ("inherited_extractor_source_sha256", ROOT / "experiments/first_tick/engineering/publication_metrics.py"),
                       ("report_source_sha256", HERE / "report.py"),
                       ("inherited_reporting_source_sha256", ROOT / "experiments/first_tick/report.py"),
                       ("shared_reporting_source_sha256", ROOT / "experiments/fixed_nmpc/report.py")):
        if provenance[name] != digest(path):
            raise ValueError("Publication reporting source changed: " + name)
    groups = {(row["phase"], row["budget_ms"]): row for row in publication["measured_groups"]}
    if len(groups) != len(publication["measured_groups"]) or set(groups) != set(GROUPS):
        raise ValueError("Publication metrics omit or repeat an order/budget group")
    for row in points:
        group = groups[row["phase"], row["budget_ms"]]
        method = group["methods"][row["mode"]]
        mapping = {"first_requests": "first_requests", "first_request_p95_ms": "first_request_p95_ms",
                   "first_requests_above_5_ms": "first_requests_above_5_ms",
                   "first_valid_requests": "first_valid_requests", "first_on_time_requests": "first_on_time_requests",
                   "first_installed_requests": "first_installed_requests",
                   "actual_first_tick_count": "actual_first_tick1_count",
                   "actual_first_tick_percent": "actual_first_tick1_percent"}
        if any(row[field] != method[archived] for field, archived in mapping.items()):
            raise ValueError("Figure first-request statistics differ from publication metrics")
        if row["mode"] == "paces":
            pair = group["contrasts"]["fixed_refined"]["executed_cost"]
            mapping = {"cost_change_percent_vs_fixed": POINT, "cost_change_percent_vs_fixed_low": LOW,
                       "cost_change_percent_vs_fixed_high": HIGH,
                       "paired_complete_cost_cases": "paired_complete_cost_cases",
                       "incomplete_cost_exclusions": "incomplete_cost_exclusions"}
            if any(row[field] != pair[archived] for field, archived in mapping.items()):
                raise ValueError("Figure executed-cost statistics differ from publication metrics")


def load_verified(data):
    data = Path(data).resolve()
    paths = {"measured_report": data / "measured/report/all.json",
             "first_request_csv": data / "measured/report/first_request_stats.csv",
             "relative_cost_csv": data / "measured/report/relative_cost.csv",
             "measured_manifest": data / "measured/manifest.json",
             "measured_replay": data / "measured/audit/verification.json",
             "same_input_summary": data / "same_input/summary.json",
             "same_input_manifest": data / "same_input/manifest.json",
             "same_input_archive": data / "same_input/pairs.jsonl.gz",
             "publication_metrics": data / "publication_metrics.json"}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError("Formal evidence is not complete; no figure written: " + str(path))
    report, manifest, replay = (read(paths[name]) for name in
                                ("measured_report", "measured_manifest", "measured_replay"))
    summary, audit = (read(paths[name]) for name in ("same_input_summary", "same_input_manifest"))
    hashes = {name: digest(path) for name, path in paths.items()}
    if (manifest["kind"] != "measured" or report["kind"] != "measured"
            or manifest["episodes"] != manifest["expected_episodes"]
            or report["episodes"] != manifest["episodes"] or set(manifest["modes"]) != set(MODES)):
        raise ValueError("Require the complete four-method measured-delay campaign")
    if not all(manifest[name] for name in
               ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Formal source/input/dependency freeze changed")
    if (report["input_manifest_sha256"] != hashes["measured_manifest"] or not replay["verified"]
            or replay["manifest_sha256"] != hashes["measured_manifest"]):
        raise ValueError("Measured report/replay does not match its manifest")
    if (report["identity_audit"]["summary"] != summary
            or report["identity_audit"]["manifest_sha256"] != hashes["same_input_manifest"]
            or audit["archive"] != paths["same_input_archive"].name
            or audit["archive_sha256"] != hashes["same_input_archive"]
            or audit["sources"] != manifest["sources"] or audit["config"] != manifest["config"]
            or audit["inputs_sha256"] != manifest["inputs_sha256"]
            or not audit["sources_unchanged"] or not audit["dependencies_unchanged"]):
        raise ValueError("Raw same-input audit differs from the measured report/configuration")
    if (not summary["verified"] or summary["pairs"] != summary["expected_pairs"]
            or summary["unresolved"] or summary["excluded_candidate_failures"]
            or any(summary[name] != summary["pairs"] for name in
                   ("bitwise_matches", "source_replay_bitwise_matches", "old_backend_regression_bitwise_matches"))):
        raise ValueError("Complete same-input numerical verification must precede this figure")
    for relative, expected in manifest["sources"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Frozen numerical source changed: " + relative)
    if (digest(HERE / "report.py") != report["report_source_sha256"]
            or digest(ROOT / "experiments/first_tick/report.py") != report["inherited_reporting_source_sha256"]
            or digest(ROOT / "experiments/fixed_nmpc/report.py") != report["shared_reporting_source_sha256"]):
        raise ValueError("Rebuild the verified report after reporting-source changes")
    points, first, cost = validate_rows(report["first_request_stats"], report["relative_cost"])
    if sum(row["first_requests"] for row in points) != report["episodes"]:
        raise ValueError("Plotted groups do not cover the complete measured campaign")
    check_csv(first, paths["first_request_csv"])
    check_csv(cost, paths["relative_cost_csv"])
    check_publication(read(paths["publication_metrics"]), points, hashes)
    return points, {
        "input_files": {name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()},
        "numerical_source_hashes": manifest["sources"],
        "same_input_verification": {name: summary[name] for name in
                                    ("verified", "pairs", "timed_requests", "bitwise_matches",
                                     "source_replay_bitwise_matches", "old_backend_regression_bitwise_matches",
                                     "unresolved", "excluded_candidate_checks", "excluded_candidate_failures")},
        "selection": "All four registered measured order/budget groups and all four methods; no observation filtering",
        "statistics": "Archived P95 and paired sum-cost ratio/95% start-cluster CI copied without recomputation",
        "tick1_statistic": "100 times actual cycle-0 tick-1 installations divided by every first request, including failure/noninstallation",
        "cost_statistic": "100*(sum complete paired controller costs / sum complete paired fixed SQP costs - 1); exclusions exported",
        "scope": "All three panels are actual-delay closed-loop measurements; separate same-input audit only verifies identity",
        "normal_gc": True, "exclusive_timing_proven": False,
        "report_metric_scope": report["metric_scope"],
        "figure_source_sha256": digest(__file__),
    }


def draw(points, provenance, data, out, *, svg=False, paper=False):
    out, data = Path(out).resolve(), Path(data).resolve()
    if out.is_relative_to(data):
        raise ValueError("Write figures outside the formal data/report archive")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type

    theme = PALETTES["mist"]
    colors = {"fixed_refined": theme["metal_dark"], "previous_paces": theme["flight"],
              "full": theme["primary"], "paces": theme["full"]}
    markers = {"fixed_refined": "s", "previous_paces": "o", "full": "^", "paces": "D"}
    styles = {"fixed_refined": (0, (2, 2)), "previous_paces": (0, (4, 2)),
              "full": (0, (1, 1.5)), "paces": "-"}
    table = indexed(points)
    set_type()
    with plt.rc_context({"text.color": theme["ink"], "axes.labelcolor": theme["ink"],
                         "axes.unicode_minus": False, "svg.fonttype": "path"}):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.85))
        fig.subplots_adjust(left=.069, right=.99, bottom=.255, top=.77, wspace=.42)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(theme["guide"])
                ax.spines[side].set_linewidth(.55)
            ax.tick_params(length=2.4, width=.55, colors=theme["text2"], labelsize=7)
            ax.grid(axis="y", color=theme["grid"], linewidth=.4)
            ax.set_axisbelow(True)
            ax.axvline(1.5, color=theme["grid"], linewidth=.55, zorder=0)
            ax.set_xlim(-.36, 3.36)
            ax.set_xticks(range(4), ["P50", "P100", "R50", "R100"])
        axes[0].axhline(5, color=theme["guide"], linewidth=.65, linestyle=(0, (3, 2)), zorder=1)
        axes[2].axhline(0, color=theme["guide"], linewidth=.65, zorder=1)
        for index, mode in enumerate(MODES):
            xs = [position + (index - 1.5) * .065 for position in range(4)]
            rows = [table[phase, budget, mode] for phase, budget in GROUPS]
            style = dict(color=colors[mode], marker=markers[mode], markersize=3.2,
                         linewidth=.8, linestyle=styles[mode], markeredgewidth=.65,
                         markerfacecolor="white" if mode in ("fixed_refined", "full") else colors[mode], zorder=3)
            axes[0].plot(xs, [row["first_request_p95_ms"] for row in rows], label=LABELS[mode], **style)
            axes[1].plot(xs, [row["actual_first_tick_percent"] for row in rows], **style)
            # CIs need not contain their observed point; draw them directly,
            # without clipping endpoints or inventing nonnegative error sizes.
            cost_x = [position + (index - 1.5) * .13 for position in range(4)]
            axes[2].vlines(cost_x, [row["cost_change_percent_vs_fixed_low"] for row in rows],
                           [row["cost_change_percent_vs_fixed_high"] for row in rows],
                           colors=colors[mode], linewidth=.85, zorder=2)
            for x, row in zip(cost_x, rows, strict=True):
                axes[2].hlines((row["cost_change_percent_vs_fixed_low"], row["cost_change_percent_vs_fixed_high"]),
                               x - .025, x + .025, colors=colors[mode], linewidth=.7, zorder=2)
            axes[2].plot(cost_x, [row["cost_change_percent_vs_fixed"] for row in rows],
                         **(style | {"linestyle": "none"}))
        axes[0].set_title("(a) First-request latency", loc="left", pad=8, fontsize=8)
        axes[0].set_ylabel("P95 (ms)", labelpad=4)
        axes[0].set_ylim(0, max(5.9, max(row["first_request_p95_ms"] for row in points) * 1.14))
        axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
        tick_label = axes[0].text(.985, 5, "5 ms", transform=axes[0].get_yaxis_transform(), ha="right", va="bottom",
                                  fontsize=6.3, color=theme["text2"],
                                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axes[1].set_title("(b) First-tick installation", loc="left", pad=8, fontsize=8)
        axes[1].set_ylabel("Actually installed at tick 1 (%)", labelpad=4)
        axes[1].set_ylim(-3, 104)
        axes[1].set_yticks((0, 25, 50, 75, 100))
        axes[2].set_title("(c) Complete executed cost", loc="left", pad=8, fontsize=8)
        axes[2].set_ylabel("Difference from fixed SQP (%)", labelpad=4)
        low = min(0., min(row["cost_change_percent_vs_fixed_low"] for row in points))
        high = max(0., max(row["cost_change_percent_vs_fixed_high"] for row in points))
        span = max(high - low, .01)
        axes[2].set_ylim(low - .12 * span, high + .16 * span)
        axes[2].yaxis.set_major_locator(MaxNLocator(nbins=5))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .995), frameon=False,
                   ncol=4, handlelength=2, columnspacing=1.8, fontsize=7.3)
        counts = sorted({row["first_requests"] for row in points})
        count_note = (f"All first requests retained: n = {counts[0]} per method/group." if len(counts) == 1
                      else f"All first requests retained: n = {counts[0]}–{counts[-1]}; counts in the companion CSV.")
        footers = [fig.text(.5, .135, "P/R: primary/reverse order; 50/100: planning budget (ms). " + count_note,
                            ha="center", va="center", fontsize=6.5, color=theme["text2"])]
        exclusions = sum(row["incomplete_cost_exclusions"] for row in points)
        cost_note = "Cost uses complete paired 4 s episodes; bars show 95% start-cluster intervals."
        if exclusions:
            cost_note += f" Incomplete pairs excluded: {exclusions} across contrasts (see CSV)."
        footers.append(fig.text(.5, .063, cost_note, ha="center", va="center", fontsize=6.5, color=theme["text2"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for extension in ("pdf", "png") + (("svg",) if svg else ()):
            path = out.with_suffix("." + extension)
            metadata = {"Creator": "PACES refinement-latency report figure"} if extension == "pdf" else None
            fig.savefig(path, dpi=450, facecolor="white", metadata=metadata)
            files.append(path)
        if paper:
            # Reuse the exact same plotted artists, points and intervals. Only
            # the layout changes; one CSV and caption serve both variants.
            fig.set_size_inches(7.1, 2.05)
            fig.subplots_adjust(bottom=.16, top=.72)
            for footer in footers:
                footer.remove()
            for ax in axes:
                ax.set_title(ax.get_title(loc="left"), loc="left", pad=6, fontsize=8)
            axes[1].set_ylabel("Tick-1 installation (%)", labelpad=4)
            axes[2].set_ylabel("Cost vs fixed SQP (%)", labelpad=4)
            tick_label.set_fontsize(7)
            for extension in ("pdf", "png") + (("svg",) if svg else ()):
                path = out.with_name(out.name + "_paper").with_suffix("." + extension)
                metadata = {"Creator": "PACES refinement-latency paper figure"} if extension == "pdf" else None
                fig.savefig(path, dpi=450, facecolor="white", metadata=metadata)
                files.append(path)
        plt.close(fig)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    files.append(csv_path)
    caption_path = out.with_suffix(".caption.txt")
    caption_path.write_text(
        "First-request execution under measured planning delay. (a) Cycle-0 request P95, with the 5 ms physical "
        "execution tick marked. (b) Actual cycle-0 command installation at tick 1, divided by all first requests, "
        "including failed or noninstalled returns. (c) Complete four-second executed-cost contrast against "
        "shared-backend fixed SQP: 100 times (the ratio of paired cost sums minus one), with the archived 95% "
        "start-cluster interval. Incomplete pairs are excluded only from the cost statistic and counted in the CSV. "
        "P/R denote primary/reverse execution order; 50/100 denote the planning budget in milliseconds. "
        + count_note + " " + cost_note + " "
        "Full, fixed SQP and PACES share native-target generated-C compilation; Previous PACES retains baseline C compilation. "
        "This is an implementation ablation with unchanged numerical problems and precision. "
        "All four arms and all groups are shown; normal GC is included. These closed-loop panels do not "
        "replace the separate same-input identity and six-pass timing audit.\n")
    files.append(caption_path)
    provenance = provenance | {"rendering": {"matplotlib": matplotlib.__version__, "palette": "mist",
                                            "font": "Heros Figure", "figure_inches": [7.1, 2.85],
                                            "paper_figure_inches": [7.1, 2.05] if paper else None,
                                            "paper_notes": "Bottom notes moved to the shared caption; 7–8 pt lettering",
                                            "shared_csv": csv_path.name},
                               "style_sources": {str(path.relative_to(ROOT)): digest(path) for path in
                                                 (ROOT / "figure_source/publication/palette.py",
                                                  ROOT / "figure_source/publication/type_style.py",
                                                  ROOT / "figure_source/publication/fonts/herosfigure-regular.ttf",
                                                  ROOT / "figure_source/publication/fonts/herosfigure-bold.ttf")},
                               "artifacts": {path.name: digest(path) for path in files}}
    provenance_path = out.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return files + [provenance_path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data", help="Completed refinement-latency pipeline output")
    parser.add_argument("--out", type=Path, default=ROOT / "presentation/supplementary/refinement_latency",
                        help="Artifact prefix outside the formal data directory")
    parser.add_argument("--svg", action="store_true", help="Also write an SVG")
    parser.add_argument("--paper", action="store_true",
                        help="Also write a compact 7.1 x 2.05 inch paper figure; same CSV/caption")
    parser.add_argument("--check-only", action="store_true", help="Validate mapping/provenance without rendering")
    args = parser.parse_args()
    points, provenance = load_verified(args.data)
    if args.check_only:
        print(json.dumps({"verified": True, "plotted_groups": len(points),
                          "first_request_counts": sorted({row["first_requests"] for row in points})}))
    else:
        for path in draw(points, provenance, args.data, args.out, svg=args.svg, paper=args.paper):
            print(path)


if __name__ == "__main__":
    main()

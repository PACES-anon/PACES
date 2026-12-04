"""Plot verified first-request statistics without recomputing or selecting them.

From the repository root, after the formal pipeline and checks complete:
  python -m experiments.execution_tail.engineering.plot_execution_ticks

The two-panel supplement uses every measured order/budget group. It reads the
publication metrics and checks them against the hashed first-request CSV. No
solver, raw-observation filtering or quantile calculation occurs here.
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
MODES = ("fixed_refined", "previous_paces", "paces")
ALL_MODES = MODES + ("full",)
LABELS = {"fixed_refined": "Fixed SQP", "previous_paces": "Preceding PACES", "paces": "PACES"}
DENOMINATOR = 48


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def key(row):
    return row["phase"], int(row["budget_ms"]), row["mode"]


def indexed(rows):
    expected = {(phase, budget, mode) for phase, budget in GROUPS for mode in ALL_MODES}
    table = {key(row): row for row in rows}
    if len(table) != len(rows) or set(table) != expected:
        raise ValueError("Expected all four methods in every measured order/budget group")
    return table


def check_csv_row(saved, actual):
    for name, expected in actual.items():
        value = saved[name]
        if isinstance(expected, dict):
            value = json.loads(value)
        elif isinstance(expected, int):
            value = int(value)
        elif isinstance(expected, float):
            value = float(value)
        elif expected is None:
            value = None if value == "" else value
        if value != expected:
            raise ValueError("First-request CSV differs from publication metrics: " + name)


def validate_rows(rows):
    """Reject partial evidence rather than silently change the n=48 population."""
    table = indexed(rows)
    for row in table.values():
        if row["cohort"] != "retained" or row["condition"] != "all":
            raise ValueError("Plot the complete retained nominal/gust groups")
        if (row["episodes"] != DENOMINATOR or row["first_requests"] != DENOMINATOR
                or row["first_request_known_count"] != DENOMINATOR
                or row["first_request_unknown_count"] != 0):
            raise ValueError("The figure requires all 48 first requests; missing values cannot be omitted")
        p95 = row["first_request_p95_ms"]
        if not isinstance(p95, (int, float)) or not math.isfinite(p95) or p95 < 0:
            raise ValueError("Every group needs its archived finite first-request P95")
        for name in ("first_requests_above_5_ms", "first_valid_requests", "first_on_time_requests",
                     "first_installed_requests"):
            count = row[name]
            if type(count) is not int or not 0 <= count <= DENOMINATOR:
                raise ValueError("Invalid archived first-request count: " + name)
        ticks = row["first_install_delay_ticks"]
        if (not isinstance(ticks, dict) or any(not str(tick).isdigit() or int(tick) < 1
                or type(count) is not int or count < 0 for tick, count in ticks.items())
                or sum(ticks.values()) != row["first_installed_requests"]):
            raise ValueError("Actual installation histogram disagrees with its recorded count")
    return table


def load_verified(data):
    data = Path(data).resolve()
    metrics_path = data / "publication_metrics.json"
    metrics = read(metrics_path)
    if metrics["closed_loop_episodes"] != 1728:
        raise ValueError("The complete formal campaign must precede this figure")
    proof = metrics["same_input_counts"]
    if not proof["verified"] or any(proof[name] != 576 for name in (
            "pairs", "bitwise_matches", "source_replay_bitwise_matches", "old_backend_regression_bitwise_matches")):
        raise ValueError("Complete same-input numerical checks must pass before plotting")
    if proof["unresolved"] or proof["excluded_candidate_failures"]:
        raise ValueError("Unresolved or failed certificate checks cannot be hidden by the figure")
    for relative, expected in metrics["numerical_source_hashes"].items():
        if digest(ROOT / relative) != expected:
            raise ValueError("Numerical source differs from the verified archive: " + relative)
    csv_path = data / "measured/report/first_request_stats.csv"
    report_path = data / "measured/report/all.json"
    provenance = metrics["provenance"]
    if digest(csv_path) != provenance["first_request_csv_sha256"]["measured"]:
        raise ValueError("First-request CSV changed after publication verification")
    if digest(report_path) != provenance["measured_report_sha256"]:
        raise ValueError("Measured report changed after publication verification")
    rows = metrics["first_request_statistics"]["measured"]
    if read(report_path)["first_request_stats"] != rows:
        raise ValueError("Measured report and publication metrics disagree")
    table = validate_rows(rows)
    with csv_path.open(newline="") as stream:
        csv_table = indexed(list(csv.DictReader(stream)))
    for identity, row in table.items():
        check_csv_row(csv_table[identity], row)
    return table, {
        "publication_metrics_sha256": digest(metrics_path),
        "first_request_csv_sha256": digest(csv_path),
        "measured_report_sha256": digest(report_path),
        "numerical_source_hashes": metrics["numerical_source_hashes"],
        "figure_source_sha256": digest(__file__),
        "population": "All 48 first requests per method and order/budget: 24 starts times two conditions",
        "selection": "Fixed registered group order; no quantile calculation or observation filtering",
        "normal_gc": True,
        "exclusive_timing_proven": False,
    }


def point_rows(table):
    return [{"phase": phase, "budget_ms": budget, "mode": mode,
             "first_requests": DENOMINATOR,
             "first_request_p95_ms": table[phase, budget, mode]["first_request_p95_ms"],
             "first_requests_above_5_ms": table[phase, budget, mode]["first_requests_above_5_ms"],
             "actual_first_tick_count": table[phase, budget, mode]["first_install_delay_ticks"].get("1", 0),
             "first_valid_requests": table[phase, budget, mode]["first_valid_requests"],
             "first_on_time_requests": table[phase, budget, mode]["first_on_time_requests"],
             "first_installed_requests": table[phase, budget, mode]["first_installed_requests"]}
            for phase, budget in GROUPS for mode in MODES]


def draw(table, provenance, data, out, *, right_metric="above5", svg=False):
    out, data = Path(out).resolve(), Path(data).resolve()
    if out.is_relative_to(data):
        raise ValueError("Write supplementary figures outside the formal data/report archive")
    if right_metric not in ("above5", "tick1"):
        raise ValueError("Unknown right-panel metric")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type

    theme = PALETTES["mist"]
    colors = {"fixed_refined": theme["metal_dark"], "previous_paces": theme["flight"], "paces": theme["full"]}
    markers = {"fixed_refined": "s", "previous_paces": "o", "paces": "D"}
    dashes = {"fixed_refined": (0, (2.5, 2)), "previous_paces": (0, (4, 2)), "paces": "-"}
    points = point_rows(table)
    set_type()
    with plt.rc_context({"text.color": theme["ink"], "axes.labelcolor": theme["ink"],
                         "axes.unicode_minus": False, "svg.fonttype": "path"}):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.95))
        fig.subplots_adjust(left=.085, right=.985, bottom=.29, top=.76, wspace=.36)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(theme["guide"])
                ax.spines[side].set_linewidth(.55)
            ax.tick_params(length=2.6, width=.55, colors=theme["text2"])
            ax.grid(axis="y", color=theme["grid"], linewidth=.45)
            ax.set_axisbelow(True)
            ax.axvline(1.5, color=theme["grid"], linewidth=.6, zorder=0)
            ax.set_xlim(-.33, 3.33)
            ax.set_xticks(range(4), [f"{budget} ms\n{phase.title()}" for phase, budget in GROUPS])
        axes[0].axhline(5, color="#C0C6CF", linewidth=.8, linestyle=(0, (3, 2)), zorder=1)
        for index, mode in enumerate(MODES):
            # Small fixed marker offsets keep coincident method values visible.
            xs = [position + (index - 1) * .045 for position in range(4)]
            rows = [table[phase, budget, mode] for phase, budget in GROUPS]
            style = dict(color=colors[mode], marker=markers[mode], markersize=3.7,
                         linewidth=.95, linestyle=dashes[mode], markeredgewidth=.6,
                         markerfacecolor="white" if mode == "fixed_refined" else colors[mode], zorder=3)
            axes[0].plot(xs, [row["first_request_p95_ms"] for row in rows], label=LABELS[mode], **style)
            values = ([row["first_requests_above_5_ms"] for row in rows] if right_metric == "above5"
                      else [100 * row["first_install_delay_ticks"].get("1", 0) / DENOMINATOR for row in rows])
            axes[1].plot(xs, values, **style)
        peak = max(point["first_request_p95_ms"] for point in points)
        axes[0].set_ylim(0, max(6.25, peak * 1.18))
        axes[0].set_title("(a) First-request latency", loc="left", pad=10)
        axes[0].set_ylabel("P95 latency (ms)", labelpad=5)
        axes[0].text(.99, 5, "5 ms tick", transform=axes[0].get_yaxis_transform(),
                     ha="right", va="bottom", color=theme["text2"], fontsize=6.7,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        if right_metric == "above5":
            axes[1].set_title("(b) First-tick crossings", loc="left", pad=10)
            axes[1].set_ylabel("First requests >5 ms (count / 48)", labelpad=5)
            largest = max(point["first_requests_above_5_ms"] for point in points)
            axes[1].set_ylim(-.35, max(5, largest * 1.18))
            axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, min_n_ticks=3))
        else:
            axes[1].set_title("(b) Actual first-tick installation", loc="left", pad=10)
            axes[1].set_ylabel("Installed at tick 1 (%)", labelpad=5)
            axes[1].set_ylim(-2, 105)
            axes[1].set_yticks((0, 25, 50, 75, 100))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .995),
                   frameon=False, ncol=3, handlelength=2.2, columnspacing=2.1)
        fig.text(.5, .09, "Each method/group: 24 starts × 2 conditions (n = 48). Actual planning delay; normal GC.",
                 ha="center", va="center", fontsize=7.0, color=theme["text2"])
        fig.text(.5, .035, "5 ms is the execution tick; 50/100 ms are planning budgets.",
                 ha="center", va="center", fontsize=7.0, color=theme["text2"])
        out.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for extension in ("pdf", "png") + (("svg",) if svg else ()):
            path = out.with_suffix("." + extension)
            fig.savefig(path, dpi=450, facecolor="white", metadata={"Creator": Path(__file__).name})
            files.append(path)
        plt.close(fig)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    caption = ("First-request latency and its physical execution boundary. Each point uses all 48 cycle-0 requests "
               "from 24 retained starts under nominal and gust conditions, separately for each budget and execution order. "
               "Left: archived first-request P95; the gray line marks the 5 ms physical tick. "
               + ("Right: archived count of first requests strictly exceeding 5 ms, out of the same 48 requests. "
                  if right_metric == "above5" else
                  "Right: actual first-command installations at tick 1 divided by all 48 requests, including noninstalled requests in the denominator. ")
               + "This boundary is distinct from the 50/100 ms planning deadlines. All planning work and normal GC are timed. "
               "The four groups are reported without pooling or filtering; affinity does not establish exclusive timing.\n")
    out.with_suffix(".caption.txt").write_text(caption)
    provenance = provenance | {"right_metric": right_metric, "plotted_rows": points,
        "palette": "mist", "palette_source_sha256": digest(ROOT / "figure_source/publication/palette.py"),
        "font_source_sha256": digest(ROOT / "figure_source/publication/type_style.py"),
        "artifact_sha256": {path.name: digest(path) for path in files + [csv_path]}}
    out.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "presentation/supplementary/execution_ticks",
                        help="Output prefix outside the formal data archive")
    parser.add_argument("--right-metric", choices=("above5", "tick1"), default="above5")
    parser.add_argument("--svg", action="store_true")
    args = parser.parse_args()
    table, provenance = load_verified(args.data)
    for path in draw(table, provenance, args.data, args.out, right_metric=args.right_metric, svg=args.svg):
        print(path)


if __name__ == "__main__":
    main()

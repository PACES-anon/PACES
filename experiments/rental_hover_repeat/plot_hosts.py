"""Plot complete hover request latency and closed-loop recovery on matched starts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

if __package__:
    from .settling_trace import load_curves
else:
    from settling_trace import load_curves


HERE = Path(__file__).resolve().parent
# Fig. 2 uses pastel fills with darker strokes for the printed chart.
FULL, FULL_FILL = "#126380", "#c3dce9"
PACES, PACES_FILL = "#623e7d", "#d4bee5"
FIXED = "#f5cbaa"
FIXED_STROKE = [patheffects.withStroke(linewidth=1.95, foreground="#55483f")]
INK = "#242124"
GRID = "#e6e0db"
METHODS = ("full", "paces")
STRATA = {"first": 48, "later": 912}
PHASE = "primary"
BUDGET = 50


def latency(path, chip):
    """Read the release-stratified complete request clocks bound to publication."""
    resources = path / "resources_before_closed_loop.json"
    timing = path / "report/timing_components.json"
    publication = json.loads((path / "report/publication.json").read_text())
    launch = json.loads((path / "launch_status.json").read_text())
    if launch["exit_code"] != 0 or not publication["ready"]:
        raise ValueError(f"Unfinished campaign in {path}")
    for source, expected in (
        (resources, launch["evidence_sha256"][resources.name]),
        (timing, publication["files"][timing.name]),
    ):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source digest mismatch for {source}")
    if chip not in json.loads(resources.read_text())["cpu_model"].split():
        raise ValueError(f"Expected CPU model {chip} in {path}")

    values = {}
    for row in json.loads(timing.read_text())["rows"]:
        if (row["kind"], row["phase"], row["budget_ms"], row["component"]) != (
            "measured", PHASE, BUDGET, "complete_request"
        ):
            continue
        key = (row["cohort"], row["mode"])
        if row["cohort"] in STRATA and row["mode"] in METHODS:
            counts = (row["available"], row["requests"])
            expected = STRATA[row["cohort"]]
            if key in values or counts != (expected, expected):
                raise ValueError(f"Incomplete or duplicate {chip} timings for {key}")
            values[key] = row["p95_ms"]
    if len(values) != len(STRATA) * len(METHODS):
        raise ValueError(f"Missing {chip} complete-request timings")
    return values


def latency_panel(ax, cohorts):
    # Share one scale across CPUs, with headroom for end labels even on slower hosts.
    longest = max(max(values.values()) for _, values in cohorts)
    xmax = max(23.4, 1.14 * longest)
    groups = ((5.65, 4.7), (3.35, 2.4), (1.05, .10))[-len(cohorts):]
    label_size = 7.5 if len(cohorts) == 2 else 7.0
    host_size = 8.3 if len(cohorts) == 2 else 7.6
    for (host, values), positions in zip(cohorts, groups, strict=True):
        ax.text(-.40, np.mean(positions), host, transform=ax.get_yaxis_transform(),
                va="center", fontsize=host_size, fontweight="bold", color=INK, linespacing=1.04)
        for stratum, y in zip(STRATA, positions):
            for name, offset, color, fill in (("full", .183, FULL, FULL_FILL),
                                              ("paces", -.183, PACES, PACES_FILL)):
                value = values[stratum, name]
                ax.barh(y + offset, value, height=.237, facecolor=fill, edgecolor=color, linewidth=.65, zorder=3)
                ax.text(value+.46*xmax/23.4, y+offset, f"{value:.2f}", ha="left", va="center", fontsize=label_size,
                        color=color, fontweight="bold" if name == "paces" else "normal")
    ax.set_xlim(0, xmax)
    ax.set_ylim(-.41, groups[0][0] + .50)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True))
    ax.set_yticks([y for positions in groups for y in positions], ["First", "Later"] * len(groups))
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Complete request P95 (ms)", labelpad=2)
    ax.grid(axis="x", color=GRID, linewidth=.46)
    for (_, upper_last), (lower_first, _) in zip(groups, groups[1:]):
        ax.axhline((upper_last + lower_first) / 2, color=GRID, lw=.55, clip_on=False, xmin=-.40)
    ax.spines["left"].set_visible(False)


def recovery_panel(ax, curves):
    styles = (("full", FULL, (0, (3.4, 1.5)), 1.35),
              ("paces", PACES, "-", 1.8),
              ("fixed_refined", FIXED, (0, (1, 1.6)), 1.2))
    event_times = np.unique(np.r_[0., curves["full"], curves["paces"], 4.])
    ax.fill_between(event_times, np.searchsorted(curves["full"], event_times, side="right"),
                    np.searchsorted(curves["paces"], event_times, side="right"), step="post",
                    color="#e6dbee", lw=0, zorder=1)
    for mode, color, style, width in styles:
        times = curves[mode]
        x = np.r_[0., times, 4.]
        y = np.r_[0, np.arange(1, len(times)+1), len(times)]
        line, = ax.step(x, y, where="post", color=color, ls=style, lw=width, zorder=3)
        if mode == "fixed_refined":
            line.set_path_effects(FIXED_STROKE)
    first_event = min((t for times in curves.values() for t in times), default=0.)
    start = max(0., np.floor((first_event - .1) * 2) / 2)
    ax.set(xlim=(start, 4.02), ylim=(-1, 51), xticks=np.arange(start, 4.01, .5),
           yticks=[0, 12, 24, 36, 48])
    ax.set_xlabel("Flight time (s)", labelpad=2)
    ax.set_ylabel("Flights settled", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=.46)
    final = {}
    for mode, *_ in styles:
        final.setdefault(len(curves[mode]), []).append(mode)
    for number, modes in final.items():
        color = PACES if "paces" in modes else FULL if "full" in modes else INK
        ax.annotate(f"{number}/48", (4.02, number), xytext=(3.4, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=8.3, fontweight="bold", color=color, annotation_clip=False)


def draw(first, second, out, workstation=None):
    cohorts = [("Gold\n6430", latency(Path(first), "6430")),
               ("Platinum\n8358", latency(Path(second), "8358"))]
    if workstation is not None:
        cohorts.append(("Threadripper\nPRO 7965WX", latency(Path(workstation), "7965WX")))
    curves = load_curves(Path(first), phase=PHASE, budget_ms=BUDGET)
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8.2,
                         "pdf.fonttype": 42, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.3,
                         "ytick.major.size": 2.3, "xtick.major.pad": 2.4,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .65, "axes.edgecolor": INK})
    fig = plt.figure(figsize=(7.12, 1.79))
    # Keep the same printed figure size; the three-host legend moves into the title row.
    left_height = .56 if workstation is None else .66
    left = fig.add_axes([.144, .205, .349, left_height])
    right = fig.add_axes([.591, .205, .348, .56])
    left.set_facecolor("#f4f3f3")
    right.set_facecolor("#fff9ef")
    latency_panel(left, cohorts)
    recovery_panel(right, curves)
    fig.text(.005, .925, "(a)  Planning latency", size=10.8, fontweight="bold")
    recovery_title = "(b)  Hover recovery" if workstation is None else "(b)  Hover recovery on Gold 6430"
    fig.text(.54, .925, recovery_title, size=10.8, fontweight="bold")
    legend_position = (-.412, 1.147) if workstation is None else (.20, 1.11)
    left.legend(handles=[Patch(fc=FULL_FILL, ec=FULL, lw=.65, label="Full scan"),
                         Patch(fc=PACES_FILL, ec=PACES, lw=.65, label="PACES")],
                loc="center left", bbox_to_anchor=legend_position, ncol=2, fontsize=8,
                frameon=False, handlelength=1.12, handletextpad=.38, columnspacing=1.3)
    handles = [Line2D([],[],color=FULL, ls=(0,(3.4,1.5)), lw=1.4, label="Full scan"),
               Line2D([],[],color=PACES, lw=1.8, label="PACES"),
               Line2D([],[],color=FIXED, ls=(0,(1,1.6)), lw=1.2,
                      path_effects=FIXED_STROKE, label="Fixed SQP")]
    right.legend(handles=handles, loc="center left", bbox_to_anchor=(-.165, 1.147),
                 ncol=3, fontsize=8, frameon=False, handlelength=1.5, handletextpad=.34,
                 columnspacing=.8)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "rental_hosts.pdf", metadata={"Title": "Planning latency and hover recovery",
                                                     "CreationDate": None, "ModDate": None})
    fig.savefig(out / "rental_hosts.png", dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=HERE.parent / "gc_lifetime_confirmation/rental")
    parser.add_argument("--repeat", type=Path, default=HERE / "rental")
    released_workstation = HERE / "workstation/campaign"
    host_group = parser.add_mutually_exclusive_group()
    host_group.add_argument("--workstation", type=Path, help="Completed soar 7965WX campaign directory")
    host_group.add_argument("--xeons-only", dest="workstation", action="store_const", const=None,
                            help="Plot only the two Xeon campaigns")
    parser.set_defaults(workstation=released_workstation if released_workstation.is_dir() else None)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    draw(args.original, args.repeat, args.out, args.workstation)

"""Plot timing and execution endpoints from one verified hover-repeat report."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))
# Open and filled shapes keep the arms identifiable in monochrome reproduction.
METHODS = (
    ("full", "Full", "x", "#474e54", "none"),
    ("previous_paces", "PACES", "s", "#637887", "white"),
    ("paces", "PACES + cleanup", "o", "#263e50", "#263e50"),
    ("fixed_refined", "Fixed SQP", "D", "#4b535b", "white"),
)


def draw(summary, out):
    """Write a journal-width vector PDF and 300 dpi PNG to the supplied directory."""
    rows = {(r["phase"], r["budget_ms"], r["mode"]): r for r in summary["groups"]}
    expected = {(*g, method[0]) for g in GROUPS for method in METHODS}
    if rows.keys() != expected or len(summary["groups"]) != len(expected):
        raise ValueError("Expected exactly one row for every method, order and budget")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {
        "font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
        "axes.linewidth": .65, "axes.edgecolor": "#8d959a",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.color": "#364047",
        "ytick.color": "#364047", "text.color": "#24323a",
    }
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.10))
        fig.subplots_adjust(left=.044, right=.989, bottom=.28, top=.69, wspace=.42)
        titles = ("(a)  First request P95", "(b)  Later request P95",
                  "(c)  First queue by 5 ms", "(d)  Cost vs. fixed SQP")
        units = ("ms", "ms", "% of flights", "% change (95% CI)")
        legend = []
        for i, (mode, label, shape, color, face) in enumerate(METHODS):
            marker = dict(marker=shape, color=color, markerfacecolor=face,
                          markersize=3.55, markeredgewidth=.8, linestyle="none")
            legend.append(Line2D([], [], label=label, **marker))
            for j, group in enumerate(GROUPS):
                row = rows[group + (mode,)]
                x = j + (i - 1.5) * .18
                rate = 100 * row["first_by_5ms"] / row["episodes"]
                for ax, value in zip(axes[:3], (row["first_p95_ms"], row["later_p95_ms"], rate)):
                    ax.plot(x, value, **marker)
                if mode == "paces" and row["cost_vs_fixed_percent"] is not None:
                    lo, hi = row["cost_ci_low_percent"], row["cost_ci_high_percent"]
                    if lo is not None and hi is not None:
                        axes[3].vlines(j, lo, hi, color=color, linewidth=.9)
                        axes[3].hlines((lo, hi), j-.085, j+.085, color=color, linewidth=.9)
                    axes[3].plot(j, row["cost_vs_fixed_percent"], **marker)
        for ax, title, unit in zip(axes, titles, units):
            ax.text(0., 1.23, title, transform=ax.transAxes, fontsize=7.3,
                    ha="left", va="center", fontweight="medium")
            ax.text(0., 1.07, unit, transform=ax.transAxes, fontsize=6.8,
                    ha="left", va="center", color="#56646d")
            ax.set_xlim(-.52, 3.52)
            ax.set_xticks(range(4), ("50", "100", "50", "100"), fontsize=7)
            ax.grid(axis="y", linewidth=.5, color="#e1e4e6")
            ax.set_axisbelow(True)
            for j, order in ((.5, "Primary"), (2.5, "Reverse")):
                ax.text(j, -.31, order, transform=ax.get_xaxis_transform(),
                        fontsize=6.8, ha="center", va="center", color="#56646d")
        maximum = max(max(r["first_p95_ms"], r["later_p95_ms"]) for r in rows.values())
        for ax in axes[:2]:
            ax.set_ylim(0, max(maximum * 1.10, 1.))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        axes[2].set_ylim(-6, 106)
        axes[2].set_yticks((0, 50, 100))
        axes[3].axhline(0., color="#aab3b9", linewidth=.65, zorder=0)
        axes[3].margins(y=.12)
        axes[3].yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        fig.legend(handles=legend, loc="upper center", frameon=False, ncol=4,
                   handlelength=.85, handletextpad=.4, columnspacing=1.8,
                   bbox_to_anchor=(.5, 1.005), fontsize=7.4)
        fig.text(.5, .026, "Planning budget (ms) within each execution order",
                 ha="center", va="bottom", fontsize=7)
        fig.savefig(out / "hover_repeat.pdf", metadata={"Title": "Delayed hover on " + summary["platform"]["cpu_model"]})
        fig.savefig(out / "hover_repeat.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text()), args.out)

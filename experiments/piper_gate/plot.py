"""Plot the published frozen-input PiPER gate measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = (("moving", "Motion"), ("prior_nine_moving", "Nine-solve motion subset"), ("hold", "Hold"))
METHODS = ("full", "paces", "gated")
LABELS = ("Full", "PACES", "Gated PACES")
INK, MUTED, RULE, ACCENT = "#213344", "#516574", "#d9e1e5", "#086b75"


def plot(summary, output):
    data = summary["groups"]
    fig = plt.figure(figsize=(10.2, 4.33), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=(2.2, 1.0), left=0.136, right=0.988,
                            top=0.775, bottom=0.063, hspace=0.03, wspace=0.12)
    x = np.arange(len(METHODS))
    ymax = max(max(data[c][m]["round_p95_ms"] + [data[c][m]["p95_ms"]]) for c, _ in COHORTS for m in METHODS)
    for col, (cohort, title) in enumerate(COHORTS):
        rows = [data[cohort][m] for m in METHODS]
        inputs = rows[0]["inputs"]
        ax = fig.add_subplot(grid[0, col])
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=RULE, lw=0.65)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
        ax.set(xlim=(-0.34, 2.4), ylim=(0, ymax * 1.08), xticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=7, labelcolor=MUTED, labelleft=col == 0)
        if col == 0:
            ax.set_ylabel("Request P95  (ms)", color=INK)
        rounds = np.array([r["round_p95_ms"] for r in rows]).T
        for series in rounds:
            ax.plot(x, series, color="#98a8b2", linewidth=0.9, alpha=0.74, marker="o",
                    markerfacecolor="white", markeredgewidth=0.7, markersize=3.3)
        ax.scatter(x, [r["p95_ms"] for r in rows], marker="D", color=ACCENT,
                   s=40, edgecolor="white", linewidth=0.9, zorder=4)
        ax.text(0, 1.12, title, transform=ax.transAxes, ha="left", color=INK,
                size=12, weight="semibold")
        nlabel = (f"{inputs} of {data['moving']['full']['inputs']} motion releases" if cohort == "prior_nine_moving"
                  else f"{inputs} releases")
        ax.text(0, 1.025, nlabel, transform=ax.transAxes, ha="left", color=MUTED, size=9.5)
        table = fig.add_subplot(grid[1, col], xlim=ax.get_xlim(), ylim=(0, 4.2))
        table.set_axis_off()
        table.hlines(3.21, -0.34, 2.4, color=RULE, linewidth=0.75)
        stats = ([f"{r['p95_ms']:.3f}" for r in rows],
                 [f"{r['candidates_per_sweep']:,}" for r in rows])
        for at, label, p95, solves in zip(x, LABELS, *stats):
            table.text(at, 3.78, label, ha="center", va="center", size=9.3, color=INK)
            table.text(at, 2.55, p95, ha="center", va="center", size=10.2, color=INK)
            table.text(at, 1.54, solves, ha="center", va="center", size=10.2, color=INK)
        if col == 0:
            for y, label in ((2.55, "Pooled P95 (ms)"), (1.54, "QP solves / sweep")):
                table.annotate(label, (-0.34, y), xytext=(-6, 0), textcoords="offset points",
                               ha="right", va="center", size=9.1, color=MUTED, annotation_clip=False)
        gated = rows[-1]
        table.text(1, 0.28, f"Bypassed {inputs - gated['gate_open_per_sweep']}/{inputs}  ·  gate P95 {gated['gate_p95_us']:.1f} µs",
                   ha="center", va="center", size=9.0, color=ACCENT)
    legend = (Line2D([0], [0], color="#98a8b2", lw=1.0, marker="o", markersize=4, markerfacecolor="white"),
              Line2D([0], [0], color=ACCENT, linestyle="none", marker="D", markersize=6))
    fig.legend(legend, (f"Each of {summary['rounds']} paired sweeps", "All requests pooled"), loc="upper center",
               bbox_to_anchor=(0.55, 0.994), ncol=2, handletextpad=0.5, columnspacing=1.8,
               frameon=False, labelcolor=MUTED, fontsize=9.6)
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "data/frozen/summary.json")
    parser.add_argument("--out", type=Path, default=HERE / "frozen_gate.png")
    args = parser.parse_args()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.unicode_minus": False}):
        plot(json.loads(args.summary.read_text()), args.out)


if __name__ == "__main__":
    main()

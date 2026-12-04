"""Plot warm planning latency, paired savings and implementation overhead."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np


GROUPS = ("flight", "dock", "moving")
METHODS = (
    ("full", "Full scan", "#78858D"),
    ("paces", "PACES", "#597B91"),
    ("always", "Always-on reach", "#99745B"),
    ("adaptive", "Adaptive reach", "#373D60"),
)
INK, MUTED, RULE = "#293341", "#53626E", "#D0D7DD"
INDIGO, MIST = METHODS[-1][2], "#9CABB6"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def observation_pairs(rows, group):
    """Keep both settings at one start or one sample of a moving route together."""
    pairs = defaultdict(dict)
    for row in rows:
        observation, sep, suffix = row["case"].rpartition("_w" if group == "flight" else "-a")
        if not sep or suffix in pairs[observation]:
            raise ValueError(f"Missing or duplicate setting at {row['case']}")
        pairs[observation][suffix] = row
    if not pairs or any(len(settings) != 2 for settings in pairs.values()):
        raise ValueError(f"Expected both settings at each {group} observation")
    return [[settings[key] for key in sorted(settings, key=float)]
            for _, settings in sorted(pairs.items())]


def setup_style():
    font_dir = Path(__file__).resolve().parents[2] / "figure_source/publication/fonts"
    for weight in ("regular", "bold"):
        font_manager.fontManager.addfont(font_dir / f"herosfigure-{weight}.ttf")
    plt.rcParams.update({
        "font.family": "Heros Figure", "font.size": 8, "axes.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def overhead_text(figure, groups, cold):
    first = [float(row["cache_build_ms"]) for row in cold if row["state"] == "first"]
    if not first:
        raise ValueError("cold.csv contains no first request")
    series = [("Cold cache build", first, "ms")]
    for group, title in zip(GROUPS, ("Flight gate", "Docking gate", "Moving gate")):
        series.append((title, [1000 * float(r["adaptive_gate_ms"]) for r in groups[group]], "µs"))
    figure.add_artist(Line2D([.025, .985], [.185, .185], transform=figure.transFigure,
                             color=RULE, lw=.65))
    figure.text(.025, .138, "Overhead", fontsize=8.5, weight="bold")
    figure.text(.025, .076, "P50 [P10–P90]", color=MUTED, fontsize=7.5)
    for x, (label, values, unit) in zip((.207, .408, .609, .810), series):
        lo, mid, hi = np.percentile(values, (10, 50, 90))
        figure.text(x, .138, label, fontsize=8.2)
        figure.text(x, .076, f"{mid:.2f} [{lo:.2f}–{hi:.2f}] {unit}", color=MUTED, fontsize=7.4)


def render(data, out):
    rows = read_csv(data / "paired.csv")
    cold = read_csv(data / "cold.csv")
    groups = {g: [r for r in rows if r["group"] == g] for g in GROUPS}
    pairs = {g: observation_pairs(batch, g) for g, batch in groups.items()}
    if sum(map(len, groups.values())) != len(rows):
        raise ValueError("Unrecognized group in paired.csv")
    setup_style()
    fig, (latency, gains) = plt.subplots(1, 2, figsize=(7.16, 3.52), sharey=True)
    fig.subplots_adjust(left=.178, right=.98, wspace=.30, bottom=.325, top=.79)
    route_names = {r["case"].rsplit("-a", 1)[0].rsplit("-", 1)[0] for r in groups["moving"]}
    labels = (f"Quadrotor\n{len(pairs['flight'])} starts", f"Scout docking\n{len(pairs['dock'])} starts",
              f"Scout moving\n{len(route_names)} circuits")
    centers = [2, 1, 0]

    for ax in (latency, gains):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set(color=RULE, linewidth=.7)
        ax.tick_params(axis="x", length=3, width=.6, pad=3, color=RULE)
        ax.tick_params(axis="y", length=0, pad=8)
        ax.grid(axis="x", color="#E8ECEF", linewidth=.55)
        ax.set_axisbelow(True)
        for y in (.5, 1.5):
            ax.axhline(y, color="#E8ECEF", lw=.55)
    latency.set_yticks(centers, labels)
    latency.set_ylim(-.48, 2.48)
    latency.set_xscale("log")
    latency.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    latency.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    latency.xaxis.set_minor_locator(NullLocator())
    latency.set_xlabel("Warm latency (ms, log scale)")
    gains.set_xscale("symlog", linthresh=1, linscale=.72)
    gains.axvline(0, color="#65727D", lw=.85)
    gains.set_xlabel("PACES − adaptive reach (ms, symmetric log scale)")

    for center, group in zip(centers, GROUPS):
        for offset, (method, _, color) in zip((.27, .09, -.09, -.27), METHODS):
            values = [float(row[f"{method}_latency_ms"]) for row in groups[group]]
            median, p95 = np.percentile(values, (50, 95))
            if not 0 < median <= p95:
                raise ValueError(f"Invalid latency for {group}, {method}")
            y = center + offset
            latency.plot([median, p95], [y, y], color=color, lw=1.65, solid_capstyle="butt")
            latency.plot(median, y, "o", ms=4.3, color=color)
            latency.plot(p95, y, "|", ms=5.0, color=color, mew=1)

        settings = pairs[group]
        delta = np.array([[float(row["paces_latency_ms"]) - float(row["adaptive_latency_ms"])
                           for row in pair] for pair in settings])
        # Each segment retains both settings of a single observation. Sorting is
        # only a vertical layout choice, not a statistical aggregation.
        delta = delta[np.argsort(delta.mean(axis=1), kind="stable")]
        y = center + np.linspace(-.32, .32, len(settings))
        gains.hlines(y, delta[:, 0], delta[:, 1], color=MIST, linewidth=.65, zorder=2)
        gains.scatter(delta[:, 0], y, s=9.5, facecolors="white", edgecolors=MUTED,
                      linewidths=.6, zorder=3)
        gains.scatter(delta[:, 1], y, s=8, color=INDIGO, linewidths=0, zorder=4)

    gains.margins(x=.06)
    xmin, xmax = gains.get_xlim()
    max_power = max(0, int(np.ceil(np.log10(max(abs(xmin), abs(xmax), 1)))))
    positive = [scale * 10. ** i for i in range(max_power + 1) for scale in (1, 3)]
    ticks = sorted([-x for x in positive] + [0.] + positive)
    gains.set_xticks([x for x in ticks if xmin <= x <= xmax])
    gains.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−")))
    gains.xaxis.set_minor_locator(NullLocator())

    fig.text(.025, .949, "(a)  Warm request latency", fontsize=10, weight="bold")
    fig.text(.625, .949, "(b)  Paired latency saving", fontsize=10, weight="bold")
    keys = [Line2D([], [], color=color, lw=2.4, label=name) for _, name, color in METHODS]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(.019, .928), frameon=False,
               handlelength=1, handletextpad=.35, columnspacing=.75, fontsize=7.5, ncol=4)
    fig.text(.027, .825, "P50 (dot) and P95 (tick) of per-input medians.", fontsize=7.6, color=MUTED)
    markers = [Line2D([], [], marker="o", ls="", ms=4, mfc=c, mec=e, mew=.7, label=label)
               for c, e, label in (("white", MUTED, "Lower setting"), (INDIGO, INDIGO, "Higher setting"))]
    fig.legend(handles=markers, loc="upper left", bbox_to_anchor=(.618, .928), frameon=False,
               handlelength=.7, handletextpad=.35, columnspacing=1, fontsize=7.5, ncol=2)
    fig.text(.625, .825, "Each line pairs prices (flight) or limits (Scout).", fontsize=7.6, color=MUTED)
    overhead_text(fig, groups, cold)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "adaptive_reach.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "adaptive_reach.png", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing paired.csv and cold.csv")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for PDF and PNG")
    args = parser.parse_args()
    render(args.data, args.out)

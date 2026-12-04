"""Plot paired stage and latency savings from the recorded planning requests."""

import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


GROUPS = ("flight", "dock", "moving")
TITLES = ("Quadrotor", "Scout Mini docking", "Scout Mini moving")
SETTING_VALUES = {"flight": (0.05, 0.2), "dock": (0.4, 1.), "moving": (0.4, 1.)}
INK, MIST, INDIGO = "#283344", "#547389", "#353857"
LIGHT, LINK, RULE = "#C6D9E1", "#9CAAB4", "#CDD4D9"


def input_pair(group, name):
    """Recover the physical start and its two parameter settings from the run identifier."""
    if group == "flight":
        match = re.fullmatch(r"flight_(mild|demanding)_(ref|[0-9]+)_w([\d.]+)", name)
        if match:
            family, idx, setting = match.groups()
            ordinal = 0 if idx == "ref" else int(idx)
            return (family == "demanding", ordinal), family[0].upper() + idx, float(setting)
    else:
        match = re.fullmatch(r"scout-(dock-|route-)([\d.]+)(s?)-a([\d.]+)", name)
        if match:
            prefix, number, unit, setting = match.groups()
            if (group, prefix, unit) in (("dock", "dock-", ""), ("moving", "route-", "s")):
                return float(number), f"{float(number):g}", float(setting)
    raise ValueError(f"Unrecognized {group} input {name}")


def read_pairs(path):
    measurements = {group: {} for group in GROUPS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["group"]
            ordinal, label, setting = input_pair(group, row["case"])
            points = measurements[group].setdefault((ordinal, label), {})
            if setting in points or setting not in SETTING_VALUES[group]:
                raise ValueError(f"Duplicate or unexpected setting in {row['case']}")
            values = [int(row["extra_stages_saved"]), float(row["paired_ms_saved"])]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Nonfinite measurement in {row['case']}")
            points[setting] = values
    ordered = {}
    for group, inputs in measurements.items():
        if not inputs:
            raise ValueError(f"No recorded inputs for {group}")
        labels, values = [], []
        for (_, label), points in sorted(inputs.items()):
            if set(points) != set(SETTING_VALUES[group]):
                raise ValueError(f"Incomplete measurement pair for {group} {label}")
            labels.append(label)
            values.append([points[setting] for setting in SETTING_VALUES[group]])
        ordered[group] = (labels, np.asarray(values))
    return ordered


def setting_marker(index):
    if index == 0:
        return dict(marker="o", markerfacecolor=LIGHT, markeredgecolor=MIST,
                    markeredgewidth=.7, markersize=4.1)
    return dict(marker="D", markerfacecolor=INDIGO, markeredgecolor="white",
                markeredgewidth=.3, markersize=3.8)


def ticks_for(group, labels):
    if group == "flight":
        indices = list(range(len(labels)))
        return indices, ["D*" if labels[i] == "Dref" else labels[i] for i in indices]
    if group == "dock":
        indices = [i for i, label in enumerate(labels) if int(label) % 5 == 0]
    else:
        indices = [i for i, label in enumerate(labels) if label in ("5", "15", "25.2", "35", "45")]
    if not indices:
        indices = [0]
    return indices, [labels[i] for i in indices]


def render(data_path, output_path):
    observations = read_pairs(data_path / "paired.csv")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.55),
                             gridspec_kw={"width_ratios": [1.32, 2.12, 1.35]})
    fig.subplots_adjust(left=.087, right=.985, bottom=.21, top=.87, hspace=.4, wspace=.35)
    stage_high = max(values[:, :, 0].max() for _, values in observations.values())
    stage_low = min(values[:, :, 0].min() for _, values in observations.values())

    for column, group in enumerate(GROUPS):
        labels, values = observations[group]
        count = len(labels)
        centers = np.arange(count)
        ticks, ticklabels = ticks_for(group, labels)
        for metric in range(2):
            ax = axes[metric, column]
            y = values[:, :, metric]
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set(color=RULE, linewidth=.65)
            ax.tick_params(length=2.5, width=.55, color=RULE, pad=2, labelsize=6.6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E7EBEE", linewidth=.45)
            ax.axhline(0, color="#707F8D", linewidth=.8, zorder=2)
            xpos = np.stack((centers - .17, centers + .17))
            ax.plot(xpos, y.T, color=LINK, linewidth=.85, zorder=3)
            for j in range(2):
                ax.plot(xpos[j], y[:, j], linestyle="none", zorder=4, **setting_marker(j))
            ax.set_xlim(-.55, count - .45)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=(metric == 0), min_n_ticks=2))
            if metric == 0:
                lo, hi = min(stage_low, 0), max(stage_high, 1)
                ax.set_ylim(lo - .07 * (hi-lo), hi + .12 * (hi-lo))
                ax.set_xticks([])
                ax.set_title(TITLES[column], loc="left", fontsize=8.4, weight="medium", pad=8)
            else:
                lo, hi = min(0., y.min()), max(0., y.max())
                span = max(hi - lo, .1)
                ax.set_ylim(lo - .1 * span, hi + .12 * span)
                ax.set_xticks(ticks, ticklabels)
                ax.set_xlabel(("Hover-transfer start", "Episode seed", "Release time (s)")[column],
                              labelpad=3, fontsize=7)
        axes[0, column].text(.98, 1.05, f"n = {count}", transform=axes[0, column].transAxes,
                             ha="right", va="bottom", fontsize=6.4, color=MIST)

    axes[0, 0].set_ylabel("Stages saved", labelpad=2)
    axes[1, 0].set_ylabel("Latency saved (ms)", labelpad=2)
    for row, letter in enumerate(("(a)", "(b)")):
        fig.text(.008, axes[row, 0].get_position().y1, letter, fontsize=8, weight="bold", va="top")
    legend_items = [Line2D([], [], linestyle="none", **setting_marker(i)) for i in range(2)]
    fig.legend(legend_items, [r"$w=0.05$", r"$w=0.20$"], loc="upper left",
               bbox_to_anchor=(.079, .97), ncol=2, frameon=False, borderpad=0,
               columnspacing=.9, handletextpad=.25, handlelength=1, fontsize=7)
    fig.legend(legend_items, [r"$a_{\max}=0.4$ m/s²", r"$a_{\max}=1.0$ m/s²"],
               loc="upper left", bbox_to_anchor=(.37, .97), ncol=2, frameon=False,
               borderpad=0, columnspacing=1.1, handletextpad=.3, handlelength=1, fontsize=7)
    fig.text(.088, .075, "Savings = PACES minus multistep reach. Each line joins two settings at one initial state.",
             fontsize=7)
    fig.text(.088, .035, "M and D denote mild and demanding flight starts. D* is the reference transfer.",
             fontsize=6.5, color=MIST)
    output_path.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output_path / f"multistep_reach.{extension}", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.data, args.out)

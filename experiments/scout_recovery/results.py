"""Generate the paired Scout recovery table and endpoint-error plot from closed-loop logs."""

import argparse
import csv
from math import isfinite
from pathlib import Path


METHODS = {
    "legacy_adaptive": ("Original adaptive", "o", "#597B91"),
    "recovery_full": ("Recovery full", "s", "#99745B"),
    "recovery_adaptive": ("Recovery adaptive", "^", "#373D60"),
}
COHORTS = {"diagnostic": range(9700, 9708), "fresh": range(9900, 9908)}
NAMES = {"diagnostic": "Diagnostic", "fresh": "Fresh"}
BUDGETS = (50, 100)


def read_csv(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def read_groups(data):
    groups = {}
    for row in read_csv(data/"per_episode.csv"):
        key = row["cohort"], int(row["budget_ms"]), row["mode"]
        seed = int(row["seed"])
        eps = groups.setdefault(key, {})
        if seed in eps or row["success"] not in ("True", "False"):
            raise ValueError(f"Invalid or duplicate episode {key}, {seed}")
        if not isfinite(float(row["position_m"])) or float(row["position_m"]) < 0:
            raise ValueError(f"Invalid endpoint at {key}, {seed}")
        eps[seed] = row
    summary = read_csv(data/"summary.csv")
    keys = {(c,b,m) for c in COHORTS for b in BUDGETS for m in METHODS}
    records = {(r["cohort"],int(r["budget_ms"]),r["mode"]):r for r in summary}
    if len(summary) != len(keys) or groups.keys() != keys or records.keys() != keys:
        raise ValueError("Expected both eight-start cohorts, deadlines and all three methods")
    for key, row in records.items():
        eps = groups[key]
        if set(eps) != set(COHORTS[key[0]]) or len(eps) != int(row["episodes"]):
            raise ValueError(f"Unexpected starts in {key}")
        if (sum(e["success"] == "True" for e in eps.values()) != int(row["success"])
                or sum(int(e["error"]) for e in eps.values()) != int(row["error"])
                or sum(int(e["releases"]) for e in eps.values()) != int(row["releases"])
                or int(row["releases"]) != 320):
            raise ValueError(f"Raw and summary counts disagree in {key}")
    return groups, records


def write_table(records, path):
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Scout recovery in delayed docking. Entries give strict successes per eight "
        r"starts / planning errors per 320 releases. Strict success requires all four terminal "
        r"tolerances and zero planning errors.}",
        r"\label{tab:scout-recovery}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Starts & Budget & Original & \multicolumn{2}{c}{Recovery}\\",
        r"\cmidrule(l){4-5}",
        r"& (ms) & adaptive & full & adaptive\\\midrule",
    ]
    for cohort in COHORTS:
        for budget in BUDGETS:
            cells = [NAMES[cohort] if budget == BUDGETS[0] else "", str(budget)]
            for method in METHODS:
                row = records[cohort,budget,method]
                cells.append(f"{row['success']} / {row['error']}")
            lines.append(" & ".join(cells) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines)+"\n")


def write_figure(groups, directory):
    from experiments.adaptive_reach.figure import INK, MUTED, RULE, setup_style
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullLocator, ScalarFormatter
    import numpy as np

    setup_style()
    figure, axes = plt.subplots(2, 2, figsize=(7.16, 5.8), sharex=True)
    figure.subplots_adjust(left=.10, right=.985, top=.825, bottom=.145, wspace=.13, hspace=.29)
    maximum = max(100*float(row["position_m"]) for eps in groups.values() for row in eps.values())
    right = max(150, 1.2*maximum)
    for i, (cohort, seeds) in enumerate(COHORTS.items()):
        for j, budget in enumerate(BUDGETS):
            ax = axes[i,j]
            ax.set_axisbelow(True)
            ax.set_xscale("symlog", linthresh=1, linscale=.8)
            ax.set_xlim(-.04,right)
            ax.set_xticks([x for x in (0, 1, 3, 12, 50, 200) if x < right])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="x", length=3, pad=3, width=.55, color=RULE)
            ax.tick_params(axis="y", length=0, pad=4, labelcolor=MUTED)
            ax.spines[["left","right","top"]].set_visible(False)
            ax.spines["bottom"].set(color=RULE, linewidth=.65)
            ax.set_yticks(range(len(seeds)), [str(s) if j == 0 else "" for s in seeds])
            ax.set_ylim(7.6,-.6)
            ax.set_title(f"{NAMES[cohort]} starts, {budget} ms", loc="left", fontsize=9.3,
                         weight="bold", color=INK, pad=7)
            ax.grid(axis="y", color="#ECF0F2", lw=.55)
            ax.axvline(12, ls=(0,(3,3)), color="#73818C", lw=.8, zorder=1)
            for k, seed in enumerate(seeds):
                episodes = [groups[cohort,budget,m][seed] for m in METHODS]
                errors = [100*float(e["position_m"]) for e in episodes]
                offsets = np.array([-.22, 0., .22]) + k
                ax.plot(errors, offsets, color="#C8CFD4", lw=.65, zorder=2)
                for (label,marker,color), row, x, y in zip(METHODS.values(), episodes, errors, offsets):
                    ax.plot(x, y, ls="", marker=marker, markersize=4.15, mec=color, mew=.82,
                            mfc=color if row["success"]=="True" else "white", zorder=3)
    method_handles = [Line2D([], [], ls="", marker=marker, ms=5.3, mec=color, mfc=color, label=name)
                      for name, marker, color in METHODS.values()]
    figure.legend(handles=method_handles, loc="upper center", bbox_to_anchor=(.52,.978),
                  ncol=3, frameon=False, handletextpad=.25, columnspacing=1.8, fontsize=8.5)
    status_handles = [Line2D([], [], ls="", marker="o", ms=4.7, mec=MUTED, mfc=fill, label=label)
                      for fill,label in [(MUTED,"Strict success"),("white","Unsuccessful")]]
    status_handles.append(Line2D([],[],ls=(0,(3,3)),lw=.85,color="#73818C",label="12 cm tolerance"))
    figure.legend(handles=status_handles, loc="upper center", bbox_to_anchor=(.51,.923),
                  ncol=3, frameon=False, handletextpad=.4, columnspacing=1.8, fontsize=8)
    figure.text(.024,.49,"Paired start (seed)", ha="center", va="center", rotation=90, fontsize=8)
    figure.text(.54,.07,"Final planar error (cm)", ha="center", fontsize=9)
    figure.text(.54,.024,"The scale is linear below 1 cm and logarithmic above.", ha="center",
                fontsize=7.2, color=MUTED)
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory/"scout_recovery.pdf", metadata={"CreationDate":None,"ModDate":None})
    figure.savefig(directory/"scout_recovery.png", dpi=320)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Write PDF and PNG panels to this directory")
    args = parser.parse_args()
    groups, records = read_groups(args.data)
    write_table(records, args.table)
    if args.figure is not None:
        write_figure(groups, args.figure)

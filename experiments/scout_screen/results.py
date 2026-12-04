"""Render first-release and docking outcomes for the prespecified Scout comparison."""

import argparse
import csv
from pathlib import Path


METHODS = ("recovery_full", "recovery_adaptive", "screen")
LABELS = ("Full scan", "Adaptive PACES", "Screened search")
COLORS = ("#71828D", "#658BA3", "#363960")
MARKERS = ("s", "o", "^")
COHORTS = {"diagnostic": tuple(range(9900, 9908)), "fresh": tuple(range(10100, 10116))}
BUDGETS = (50, 100)


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def records(data):
    rows = read(data/"per_episode.csv")
    summaries = read(data/"summary.csv")
    episodes = {(r["cohort"], int(r["seed"]), int(r["budget_ms"]), r["mode"]): r for r in rows}
    groups = {(r["cohort"], int(r["budget_ms"]), r["mode"]): r for r in summaries}
    if len(episodes) != 144 or len(rows) != 144 or len(groups) != 12 or len(summaries) != 12:
        raise ValueError("Expected two fixed cohorts, three methods and both deadlines")
    for c, seeds in COHORTS.items():
        for budget in BUDGETS:
            for mode in METHODS:
                selected = [episodes[c, seed, budget, mode] for seed in seeds]
                stats = groups[c, budget, mode]
                if (len(selected) != int(stats["episodes"])
                        or sum(r["first_release_on_time"]=="True" for r in selected) != int(stats["first_release_on_time"])
                        or sum(r["success"]=="True" for r in selected) != int(stats["success"])
                        or sum(int(r["on_time"]) for r in selected) != int(stats["on_time"])):
                    raise ValueError("Episode and summary counts disagree")
    return episodes, groups


def write_table(groups, out):
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{Scout docking under measured delay. Entries give starts with on-time installation at the first release / strictly successful dockings. Each diagnostic row has eight starts and each fresh row has 16.}",
        r"\label{tab:scout-screen}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Starts & Budget (ms) & Full & Adaptive & Screened\\\midrule",
    ]
    for cohort in COHORTS:
        for b in BUDGETS:
            pairs = [f"{groups[cohort,b,m]['first_release_on_time']} / {groups[cohort,b,m]['success']}" for m in METHODS]
            label = cohort.title() if b==50 else ""
            lines.append(" & ".join([label, str(b), *pairs]) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines)+"\n")


def draw(episodes, out):
    from experiments.adaptive_reach.figure import setup_style
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    setup_style()
    seeds = COHORTS["fresh"]
    ys = np.arange(len(seeds))
    latency = np.array([[float(episodes["fresh",s,50,m]["first_release_ms"]) for m in METHODS] for s in seeds])
    delivered = np.array([[int(episodes["fresh",s,50,m]["on_time"]) for m in METHODS] for s in seeds])
    fig, axes = plt.subplots(1,2,figsize=(7.16,4.15),sharey=True)
    fig.subplots_adjust(left=.149,right=.973,bottom=.139,top=.798,wspace=.21)
    for ax, matrix, title, axis in zip(axes,(latency,delivered),
                                        ("(a)  First request","(b)  On-time deliveries"),
                                        ("Planning latency (ms)","Releases per episode (of 40)")):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=9,pad=11)
        ax.set_xlabel(axis,labelpad=5)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBD4DA")
        ax.tick_params(axis="both",color="#CBD4DA",length=3)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.grid(axis="y",color="#E9EEF1",linewidth=.5,zorder=0)
        for y,points in zip(ys,matrix):
            ax.hlines(y, min(points),max(points),lw=.75,color="#B1BDC5",zorder=1)
        for j,(marker,color) in enumerate(zip(MARKERS,COLORS)):
            ax.scatter(matrix[:,j],ys+(j-1)*.13,s=18,marker=marker,linewidths=.9,
                       edgecolors=color,facecolors=color if j==2 else "white",zorder=3)
    axes[0].axvline(50,color="#596269",lw=.9,linestyle=(0,(3,3)),zorder=0)
    axes[0].set_xlim(-1,max(55,1.04*latency.max()))
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    axes[1].set_xlim(-1,41)
    axes[1].set_xticks([0,10,20,30,40])
    axes[0].set_yticks(ys,[str(s) for s in seeds])
    axes[0].set_ylabel("Held-out start (seed)")
    axes[0].set_ylim(len(seeds)-.45,-.55)
    handles = [Line2D([],[],marker=m,markeredgecolor=c,markerfacecolor=c if j==2 else "white",
                      markersize=5,ls="none",label=label) for j,(m,c,label) in enumerate(zip(MARKERS,COLORS,LABELS))]
    handles.append(Line2D([],[],color="#596269",lw=.9,ls=(0,(3,3)),label="50-ms deadline"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.985),frameon=False,
               ncol=4,handletextpad=.35,columnspacing=1.35,fontsize=8)
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/"scout_screen.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(out/"scout_screen.png",dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--table",type=Path,required=True)
    parser.add_argument("--figure",type=Path)
    args=parser.parse_args()
    episodes,groups=records(args.data)
    write_table(groups,args.table)
    if args.figure is not None:
        draw(episodes,args.figure)

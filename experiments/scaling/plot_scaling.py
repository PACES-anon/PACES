"""Render the stage-count heatmaps directly from the frozen design CSV."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root / "data" / "design.csv")
    parser.add_argument("--output", type=Path, default=root / "scaling.pdf")
    args = parser.parse_args()
    with args.data.open() as f:
        rows = list(csv.DictReader(f))
    caps = sorted({int(r["cap"]) for r in rows})
    prices = sorted({float(r["w"]) for r in rows})
    families = ("damped", "weak_unstable")
    methods = ("time", "prefix")
    plt.rcParams.update({"font.size":8.2, "font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.linewidth":0.5,"xtick.major.size":2,"ytick.major.size":2})
    fig, axes = plt.subplots(1, 4, figsize=(7.08, 1.99), sharey=True)
    fig.subplots_adjust(left=.093, right=.991, bottom=.285, top=.73, wspace=.11)
    cmap = LinearSegmentedColormap.from_list("fraction", ["#f1f3f1", "#95c6be", "#00716e", "#0f3c4b"])
    for f_index, family in enumerate(families):
        for m_index, method in enumerate(methods):
            ax = axes[2*f_index + m_index]
            arr = np.empty((len(prices), len(caps)))
            for i, w in enumerate(prices):
                for j, cap in enumerate(caps):
                    cells = [r for r in rows if r["family"]==family and int(r["cap"])==cap and float(r["w"])==w]
                    assert len(cells) == 36
                    arr[i,j] = np.median([100*(1-int(r["K_"+method])/cap) for r in cells])
            ax.imshow(arr, cmap=cmap, origin="lower", aspect="auto", vmin=0, vmax=100)
            for (i,j), v in np.ndenumerate(arr):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                        color="white" if v>62 else "#162c39", fontsize=8.4)
            ax.set_xticks(range(len(caps)), caps, fontsize=7)
            ax.set_yticks(range(len(prices)), [f"{p:g}" for p in prices], fontsize=7)
            ax.set_title("Time only" if method == "time" else "Prefix", fontsize=8.5, pad=4)
            ax.set_xticks(np.arange(-.5, len(caps), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(prices), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=.8)
            ax.tick_params(which="minor", size=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(left=m_index==0 and f_index==0)
    for ix,title in enumerate(("Damped, fully actuated","Weak, partially actuated with an unstable mode")):
        centers=[(axes[2*ix+j].get_position().x0 + axes[2*ix+j].get_position().x1)/2 for j in range(2)]
        fig.text(sum(centers)/2,.95,title,ha="center",va="center",fontsize=8.1,fontweight="bold",color="#16384d")
    axes[0].set_ylabel("Time charge $w$",labelpad=2)
    fig.text(.54,.105,"Horizon cap $N$",ha="center",fontsize=8.3)
    fig.text(.54,.017,"Median fraction of model stages skipped (%)",ha="center",fontsize=8.1,color="#164749")
    fig.savefig(args.output, metadata={"Creator":"Matplotlib", "Title":"LTV horizon-search scaling"})
    fig.savefig(args.output.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Draw paired docking outcomes, request latency and yaw convergence."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODES = ("capture", "guidance", "search", "both")
BUDGETS = (50, 100, 20)
COLOR = {"capture": "#677781", "guidance": "#31797C", "search": "#738DB1", "both": "#393E68"}
MARKER = {"capture": "o", "guidance": "s", "search": "^", "both": "D"}
INK, GRID, DOCKED, MISSED = "#2C3742", "#E0E6EA", "#E3EBEF", "#A2553C"


def draw(out, rows):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from .results import LABELS

    starts = json.loads(Path(__file__).with_name("starts.json").read_text())["heldout"]
    starts = sorted(starts, key=lambda s: (s["family"], s["seed"]))
    index = {(r["seed"], r["budget_ms"], r["mode"]): r for r in rows}
    expected = {(s["seed"], b, m) for s in starts for b in BUDGETS for m in MODES}
    if len(rows) != len(index) or set(index) != expected or any(r["cohort"] != "heldout" for r in rows):
        raise ValueError("The figure needs the complete paired held-out cohort")
    for s in starts:
        for b in BUDGETS:
            for m in MODES:
                r = index[s["seed"], b, m]
                if [s["family"], s["pose"]] != [r["family"], r["start"]] or len(r["plans"]) != 40:
                    raise ValueError("Recorded start or release count differs from the experiment")
    groups = {(b, m): [index[s["seed"], b, m] for s in starts] for b in BUDGETS for m in MODES}
    settings = {"font.family":"DejaVu Sans", "font.size":8, "text.color":INK,
                "axes.labelcolor":INK, "axes.edgecolor":"#97A2AB", "axes.linewidth":.65,
                "xtick.color":INK, "ytick.color":INK, "pdf.fonttype":42}
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(8.15, 5.85), facecolor="white")
        grid = fig.add_gridspec(2, 2, height_ratios=[1.2,1.], left=.172, right=.967,
                                bottom=.15, top=.89, wspace=.34, hspace=.52)
        matrix = fig.add_subplot(grid[0,:])
        latency = fig.add_subplot(grid[1,0])
        heading = fig.add_subplot(grid[1,1])
        matrix.set_title("(a)   Strict docking at 8 s", loc="left", fontweight="semibold", pad=18, fontsize=10)
        outcome_legend = [Patch(color=c,label=t) for c,t in ((DOCKED,"Docked"),(MISSED,"Missed"))]
        matrix.legend(handles=outcome_legend, loc="lower right", bbox_to_anchor=(.80,1.09),
                      ncol=2, handlelength=1., handleheight=.65, fontsize=7.5, frameon=False)
        pairs = [(b,m) for b in BUDGETS for m in MODES]
        cells = np.array([[r["success"] for r in groups[b,m]] for b,m in pairs], dtype=int)
        matrix.imshow(cells, vmin=0, vmax=1, cmap=ListedColormap([MISSED,DOCKED]), interpolation="none",
                      aspect="auto", extent=(0,32,12,0))
        for i in range(1,12):
            matrix.hlines(i, 0, 32, color="white", lw=2.7 if i%4 == 0 else .75)
        for i in range(1,32):
            matrix.vlines(i, 0, 12, color="white", lw=2.5 if i == 16 else .55)
        matrix.set_xlim(0,38.)
        matrix.set_xticks([8,24], ["Left turns · 16 starts", "Right turns · 16 starts"])
        matrix.set_yticks(np.arange(.5,12), [LABELS[m] for _,m in pairs], fontsize=7)
        for i, ((_,m), label) in enumerate(zip(pairs, matrix.get_yticklabels(), strict=True)):
            label.set_color(COLOR[m])
            matrix.text(33.5,i+.5,str(int(cells[i].sum())),ha="center",va="center",fontsize=7.3)
            delivered = sum(p["status"] == "on_time" for r in groups[pairs[i]] for p in r["plans"])
            matrix.text(36.5,i+.5,str(delivered),ha="center",va="center",fontsize=7.3)
        for i, b in enumerate(BUDGETS):
            matrix.text(-.133,4*i+2, f"{b} ms", transform=matrix.get_yaxis_transform(),
                        ha="right", va="center", color=INK, fontsize=7.7)
        matrix.text(33.5,-.35,"Docked\n/32",ha="center",va="bottom",fontsize=7.1)
        matrix.text(36.5,-.35,"On time\n/1280",ha="center",va="bottom",fontsize=7.1)
        matrix.spines[:].set_visible(False)
        matrix.tick_params(length=0, pad=3.5)

        for ax,title in ((latency,"(b)   End-to-end planning latency"), (heading,"(c)   Heading convergence at 50 ms")):
            ax.set_title(title, loc="left", fontweight="semibold", fontsize=9.6, pad=8)
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y", color=GRID, lw=.55)
            ax.set_axisbelow(True)
        for i,m in enumerate(MODES):
            x = np.arange(3) + (i-1.5)*.13
            y = [np.percentile([p["wall_ns"]/1e6 for r in groups[b,m] for p in r["plans"]
                                if p["status"] != "busy"],95) for b in BUDGETS]
            latency.scatter(x,y,s=27,marker=MARKER[m],color=COLOR[m],zorder=3)
        latency.hlines(20, 1.7, 2.30, ls=":", color=MISSED, lw=1)
        latency.set(xticks=range(3), xticklabels=["50 ms","100 ms","20 ms\nstress"],
                    xlim=(-.42,2.42), ylabel="P95 request time (ms)")
        latency.set_ylim(bottom=0.,top=max(latency.get_ylim()[1],24.5))
        latency.text(2.30, 20, "Deadline", ha="right", va="bottom", fontsize=6.7, color=MISSED)
        time = np.arange(41)/5
        for m in ("capture","guidance"):
            # Angles come directly from all physical rollouts, including failures.
            degrees = np.array([[abs(math.degrees(math.remainder(p["observation"][2],2*math.pi)))
                                 for p in r["plans"]] + [math.degrees(r["ending"]["heading_rad"])]
                                for r in groups[50,m]])
            low,med,high = np.percentile(degrees,[25,50,75],axis=0)
            color=COLOR[m]
            heading.fill_between(time, low, high, color=color, alpha=.15, linewidth=0.)
            heading.plot(time,med,color=color,lw=1.8,ls="--" if m == "capture" else "-")
        heading.axhline(math.degrees(.15),lw=1.,ls=":",color=MISSED)
        heading.annotate("8.59° tolerance", (.03,math.degrees(.15)), xycoords=("axes fraction","data"),
                         xytext=(0,-1.3),textcoords="offset points",ha="left",va="top",color=MISSED,fontsize=6.7)
        heading.set(xlim=(0,8),ylim=(0,None),xticks=[0,2,4,6,8],xlabel="Elapsed time (s)",
                    ylabel="Absolute dock heading error (deg)")
        styles = {"capture":"--","guidance":"-","search":"none","both":"none"}
        handles = [Line2D([],[],marker=MARKER[m],ms=5.,linestyle=styles[m],lw=1.2,color=COLOR[m],label=LABELS[m])
                   for m in MODES]
        fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,
                   bbox_to_anchor=(.518,.004),fontsize=7.7,handletextpad=.28,columnspacing=2.)
        heading.text(.02,.98,"Median and interquartile range",transform=heading.transAxes,fontsize=7,
                     ha="left",va="top",bbox=dict(facecolor="white",edgecolor="none",pad=1.5,alpha=.88))
        out=Path(out)
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",required=True,type=Path)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    raw=args.data/"episodes.jsonl.gz"
    manifest=json.loads((args.data/"protocol.json").read_text())
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=manifest["archive_sha256"]:
        raise ValueError("Raw episode digest does not match the measured archive")
    with gzip.open(raw,"rt") as archive:
        draw(args.out,list(map(json.loads,archive)))

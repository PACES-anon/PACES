"""Draw the ablation outcomes, timing and physical transition on the primary cohort."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MODES = ("reference", "control", "search", "both")
BUDGETS = (50, 100, 20)
COLORS = ("#687782", "#31797C", "#7191AC", "#393E68")
MARKERS = ("o", "s", "^", "D")
INK, GRID = "#2C3742", "#DDE5E9"


def axes_style(ax, title):
    ax.set_title(title, loc="left", fontweight="semibold", fontsize=9.5, pad=9)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID,lw=.55)


def group_rows(rows):
    poses = json.loads(Path(__file__).with_name("starts.json").read_text())["heldout"]
    index = {(r["seed"],r["budget_ms"],r["mode"]):r for r in rows}
    expected = {(s["seed"],b,m) for s in poses for b in BUDGETS for m in MODES}
    if len(rows) != len(index) or set(index) != expected or any(r["cohort"] != "heldout" for r in rows):
        raise ValueError("The figure requires the complete paired primary archive")
    groups = {(b,m):[index[s["seed"],b,m] for s in poses] for b in BUDGETS for m in MODES}
    for runs in groups.values():
        for s,r in zip(poses,runs,strict=True):
            if (r["start"] != s["pose"] or r["family"] != s["family"]
                    or [p["cycle"] for p in r["plans"]] != list(range(40))):
                raise ValueError("Unexpected starting pose or release order")
    return groups


def first_align(r):
    p = next((p for p in r["plans"] if p.get("phase") == "align"),None)
    if p is None:
        return None
    return .2*p["cycle"],abs(math.degrees(p["observation"][2]))


def draw(path, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from .results import LABELS

    groups = group_rows(rows)
    settings = {"font.family":"DejaVu Sans", "font.size":8, "text.color":INK,
                "axes.labelcolor":INK, "axes.edgecolor":"#99AAB4", "axes.linewidth":.7,
                "xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42}
    with plt.rc_context(settings):
        fig, panels = plt.subplots(2,2,figsize=(8.2,5.8))
        (success,time),(align,screen) = panels
        for ax,title in ((success,"(a)   Strict docking at 8 s"),(time,"(b)   End-to-end planning latency"),
                         (align,"(c)   First alignment at 50 ms"),(screen,"(d)   Screening cost at 50 ms")):
            axes_style(ax,title)
        for j,b in enumerate(BUDGETS):
            for i,m in enumerate(MODES):
                sample = groups[b,m]
                y = (2-j)+(.3-.20*i)
                count = sum(r["success"] for r in sample)
                success.scatter(count,y,s=29,marker=MARKERS[i],color=COLORS[i],zorder=3)
                wall = [p["wall_ns"]/1e6 for r in sample for p in r["plans"] if p["status"]!="busy"]
                median,p95 = np.percentile(wall,[50,95])
                time.hlines(y,median,p95,color=COLORS[i],lw=1.4)
                time.vlines(median,y-.04,y+.04,color=COLORS[i],lw=1.)
                time.scatter(p95,y,s=29,marker=MARKERS[i],color=COLORS[i],zorder=3)
        for ax in (success,time):
            ax.set_yticks((2,1,0),("50 ms","100 ms","20 ms"))
            ax.set_ylim(-.65,2.64)
            ax.yaxis.grid(False)
            ax.tick_params(axis="y",length=0)
            for y in (.5,1.5):
                ax.axhline(y,color=GRID,lw=.65,zorder=0)
        success.set_xlabel("Docked starts out of 64")
        worst=min(sum(r["success"] for r in group) for group in groups.values())
        success.set_xlim(min(61,worst)-.8,64.8)
        success.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
        time.set_xlabel("Request time (ms) · median to P95")
        time.set_xlim(left=0)

        pairs=[]
        for a,b in zip(groups[50,"reference"],groups[50,"control"],strict=True):
            base,control=first_align(a),first_align(b)
            if base is not None and control is not None:
                pairs.append(np.subtract(control,base))
        if pairs:
            points=np.array(pairs)
            align.axhline(0,color="#95A3AA",lw=.8)
            align.axvline(0,color="#95A3AA",lw=.8)
            align.scatter(points[:,0],points[:,1],s=20,color=COLORS[1],alpha=.5,linewidths=0)
            center=np.median(points,axis=0)
            align.scatter(*center,s=39,marker="D",color=INK,edgecolors="white",lw=.6,zorder=3)
            handle=Line2D([],[],marker="D",ls="",ms=4.3,color=INK,label=f"Paired median · {len(pairs)} starts")
            align.legend(handles=[handle],frameon=False,loc="best",fontsize=7,handletextpad=.2)
        align.set_xlabel("Change in alignment entry time (s)")
        align.set_ylabel("Change in absolute yaw (deg)")

        for m,c,ls in (("reference",COLORS[0],"--"),("search",COLORS[2],"-")):
            curves=[]
            for cycle in range(40):
                measured=[r["plans"][cycle]["bound_ms"] for r in groups[50,m] if "bound_ms" in r["plans"][cycle]]
                curves.append(np.percentile(measured,[25,50,75]) if measured else [np.nan]*3)
            lower,median,upper=np.array(curves).T
            t=np.arange(40)*.2
            screen.fill_between(t,lower,upper,color=c,alpha=.16,lw=0)
            screen.plot(t,median,color=c,ls=ls,lw=1.8)
        screen.set(xlim=(0,8),ylim=(0,None),xticks=[0,2,4,6,8],
                   xlabel="Time since start (s)",ylabel="Bound evaluation (ms)")
        fig.subplots_adjust(left=.105,right=.985,bottom=.19,top=.94,wspace=.33,hspace=.60)
        handles=[Line2D([],[],ls="--" if m=="reference" else "-" if m=="search" else "",
                        marker=mark,ms=5,lw=1.3,color=c,label=name)
                 for m,name,c,mark in zip(MODES,[LABELS[m] for m in MODES],COLORS,MARKERS,strict=True)]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.015),ncol=4,
                   frameon=False,fontsize=8,handletextpad=.4,columnspacing=2.)
        fig.text(.105,.092,"(c) Turn allocation minus previous controller.    (d) Median and interquartile range.",
                 fontsize=7.1)
        path=Path(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        fig.savefig(path,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args=parser.parse_args()
    raw=args.data/"episodes.jsonl.gz"
    digest=json.loads((args.data/"protocol.json").read_text())["archive_sha256"]
    if hashlib.sha256(raw.read_bytes()).hexdigest()!=digest:
        parser.error("Raw episode archive differs from the measurement manifest")
    with gzip.open(raw,"rt") as stream:
        draw(args.out,list(map(json.loads,stream)))

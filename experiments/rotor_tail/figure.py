"""Draw the historical certificate gap and measured work/latency on new hard rotor inputs."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from experiments.persson_ldl import bench as prior
from . import cohort

HERE = Path(__file__).resolve().parent
BLUE = "#536f87"
INDIGO = "#413d65"
SLATE = "#77838b"
LIGHT = "#c7d4dd"
INK = "#293743"
GRID = "#e3e8eb"
LABEL = {"full":"Full scan","previous":"Previous suffix","tightened":"New suffix",
         "restart_full":"Full + restart","window_old":"Head + old cuts","window":"Head + new cuts"}


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def measure(data):
    manifest = json.loads((data/"manifest.json").read_text())
    if prior.file_digest(data/"requests.jsonl.gz")!=manifest["archive_sha256"]:
        raise ValueError("Figure input digest mismatch")
    summary = {r["mode"]:r for r in csv_rows(data/"summary.csv") if r["price"]=="all"}
    elapsed, dispatch, work = defaultdict(list),defaultdict(list),defaultdict(list)
    with gzip.open(data/"requests.jsonl.gz","rt") as fp:
        for r in map(json.loads,fp):
            key = r["index"],r["mode"]
            elapsed[key].append(r["wall_ns"]*1e-6)
            dispatch[key].append(r["dispatch_total_ns"]*1e-6)
            work[key].append(r["qps"])
    values = {}
    for mode in cohort.METHODS:
        keys = [(i,mode) for i in range(2*cohort.STARTS)]
        if any(len(elapsed[k])!=4 or len(set(work[k]))!=1 for k in keys):
            raise ValueError("Missing or inconsistent repeated query")
        candidate_count = sum(work[k][0] for k in keys)
        p95 = np.percentile([np.median(elapsed[k]) for k in keys],95)
        p95_dispatch = np.percentile([np.median(dispatch[k]) for k in keys],95)
        r = summary[mode]
        if (int(r["qps"])!=candidate_count or not np.isclose(float(r["p95_ms"]),p95)
                or not np.isclose(float(r["p95_dispatch_ms"]),p95_dispatch)):
            raise ValueError("Figure differs from archived summaries")
        values[mode] = (candidate_count/len(keys),p95,p95_dispatch)
    return values


def draw(data, out, development=HERE/"development"):
    old = csv_rows(development/"diagnosis.csv")
    curves = csv_rows(development/"suffix_diagnosis.csv")
    if len(old)!=24:
        raise ValueError("Expected original 24 hard inputs")
    stats = measure(data)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
        "axes.titlesize":10,"axes.titleweight":"semibold","text.color":INK,"axes.labelcolor":INK,
        "xtick.color":INK,"ytick.color":INK,"axes.edgecolor":"#9eacb5","axes.linewidth":.65,
        "pdf.fonttype":42,"ps.fonttype":42,"savefig.facecolor":"white"})
    fig, axes = plt.subplots(2,2,figsize=(8,5.45))
    fig.subplots_adjust(left=.155,right=.96,bottom=.11,top=.92,hspace=.59,wspace=.44)
    gap,work,counts,latency = axes.ravel()
    gap.set_title("(a)   Unseen cost after the winner",loc="left",pad=10)
    for field,color,label in (("strengthened_suffix_floor",BLUE,"Previous lower bound"),
                              ("exhaustive_suffix_min",INDIGO,"Full scan, unseen minimum")):
        levels = []
        for offset in range(7):
            values = [100*(float(r[field])/float(r["incumbent"])-1) for r in curves
                      if int(r["at_t"])==int(r["winner"])+offset]
            if len(values)!=24:
                raise ValueError("Gap panel should contain 24 old state/price pairs per point")
            levels.append(np.percentile(values,[25,50,75]))
        lo,med,hi = np.array(levels).T
        gap.fill_between(range(7),lo,hi,color=color,alpha=.16,lw=0)
        gap.plot(range(7),med,color=color,lw=1.8,label=label)
    gap.axhline(0,color=SLATE,lw=.7,zorder=0)
    gap.set_xlabel("Scanned steps after the winning horizon")
    gap.set_ylabel("Cost relative to winner (%)")
    gap.set_xticks([0,2,4,6])
    gap.set_ylim(min(gap.get_ylim()[0],-3.2),.85)
    gap.legend(loc="center",bbox_to_anchor=(.49,.55),frameon=False,fontsize=7)
    work.set_title("(b)   Removable historical work",loc="left",pad=10)
    totals = [24*55,sum(int(r["total_iterations"]) for r in old)]
    values = []
    for qp,it in (("maximum_suffix_qps","maximum_suffix_iterations"),
                  ("individual_rejections","iterations_on_individually_rejected")):
        values.append([100*sum(int(r[k]) for r in old)/den for k,den in zip((qp,it),totals)])
    for x,values_at in enumerate(values):
        for shift,height,color,description in ((-.16,values_at[0],LIGHT,"Candidate solves"),(.16,values_at[1],INDIGO,"ADMM iterations")):
            work.bar(x+shift,height,.27,color=color,label=description if x==0 else None)
            work.text(x+shift,height+2,f"{height:.0f}%",ha="center",va="bottom",fontsize=7)
    work.set_xticks(range(2),("Ideal suffix stop","Feasible trial + cuts"))
    work.set_ylabel("Share of original work")
    work.yaxis.set_major_formatter(PercentFormatter())
    work.set_yticks([0,25,50,75,100])
    work.set_ylim(0,105)
    work.legend(loc="upper left",frameon=False,fontsize=7)
    counts.set_title("(c)   Candidate solves on new starts",loc="left",pad=10)
    latency.set_title("(d)   Measured planning P95",loc="left",pad=10)
    modes = list(cohort.METHODS)
    ys = np.arange(len(modes))[::-1]
    largest = max(m[2] for m in stats.values())
    for y,mode in zip(ys,modes):
        count,t,canonical = stats[mode]
        color = INDIGO if mode=="window" else (SLATE if mode=="full" else BLUE)
        counts.barh(y,count,.45,color=color)
        counts.text(count+.85,y,f"{count:.1f}",va="center",fontsize=7)
        latency.plot([t,canonical],[y,y],color=BLUE,lw=1.1)
        latency.plot(t,y,marker="o",ms=4.3,color=BLUE)
        latency.plot(canonical,y,marker="D",ms=4.2,markeredgecolor=INDIGO,markerfacecolor="white")
        latency.annotate(f"{canonical:.0f}",(max(t,canonical),y),xytext=(5,0),
                         textcoords="offset points",va="center",fontsize=7,color=INK)
    counts.set_xlim(0,max(x[0] for x in stats.values())*1.14)
    counts.set_xlabel("Mean QPs per input")
    latency.set_xlim(0,largest*1.22)
    latency.set_xlabel("Latency (ms)")
    latency.xaxis.set_major_locator(MaxNLocator(4))
    latency.plot([],[],marker="o",ls="",ms=4.3,color=BLUE,label="Search + recovery")
    latency.plot([],[],marker="D",ls="",ms=4.2,markeredgecolor=INDIGO,markerfacecolor="white",
                 label="+ original winner solve")
    latency.legend(loc="upper center",bbox_to_anchor=(.45,-.30),ncol=2,frameon=False,fontsize=7,
                   columnspacing=.8,handletextpad=.25)
    for ax in (counts,latency):
        ax.set_ylim(-.65,len(modes)-.35)
        ax.set_yticks(ys,[LABEL[m] for m in modes] if ax is counts else [])
        ax.grid(axis="x",color=GRID,lw=.65)
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=2.4,width=.55,pad=3)
    for ax in (gap,work):
        ax.grid(axis="y",color=GRID,lw=.65)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,bbox_inches="tight",pad_inches=.13)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    draw(args.data,args.out)

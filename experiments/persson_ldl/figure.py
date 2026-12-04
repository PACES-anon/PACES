"""Plot candidate work and actual response times using the verified recursive-LDL archive."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np


MODES = ("full","paces","strengthened")
LABELS = ("Full scan", "PACES prefix", "PACES strengthened")
COLORS = ("#697a86","#7899ad","#334b6c")
INK = "#253746"
GRID = "#dbe4e8"


def read_metrics(data):
    with (data/"summary.csv").open(newline="") as fp:
        summary = {(r["platform"],r["mode"]):r for r in csv.DictReader(fp) if r["family"]=="all"}
    times = defaultdict(list)
    counts = defaultdict(list)
    with gzip.open(data/"requests.jsonl.gz","rt") as fp:
        for line in fp:
            r = json.loads(line)
            key = (r["platform"],r["mode"],r["index"])
            times[key].append(r["wall_ns"] * 1e-6)
            counts[key].append(r["qps"])
    result = {}
    for platform in ("rotor","scout"):
        for mode in MODES:
            entry = summary[platform,mode]
            keys = sorted(k for k in times if k[:2] == (platform,mode))
            if len(keys) != int(entry["inputs"]) or any(len(times[k])!=4 for k in keys):
                raise ValueError("Missing input or repeat")
            medians = np.array([np.median(times[k]) for k in keys])
            # Four repeats retain all requests. Work is counted once per input.
            values = np.array([counts[k][0] for k in keys])
            p50,p95 = np.percentile(medians,[50,95])
            if (int(values.sum()) != int(entry["qps"]) or
                    not np.allclose([p50,p95],[float(entry["p50_ms"]),float(entry["p95_ms"])],rtol=1e-9,atol=1e-9)):
                raise ValueError("Raw traces disagree with verified summary")
            result[platform,mode] = (values,medians)
    return result


def draw(data, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    results = read_metrics(data)
    sty = {"font.family":"DejaVu Sans", "font.size":8, "axes.labelcolor":INK,
           "text.color":INK, "xtick.color":INK, "ytick.color":INK,
           "axes.edgecolor":"#9aaab4", "axes.linewidth":.6, "pdf.fonttype":42}
    with plt.rc_context(sty):
        fig, panels = plt.subplots(2,2,figsize=(7.55,4.15))
        fig.subplots_adjust(left=.16,right=.96,bottom=.13,top=.88,wspace=.18,hspace=.51)
        for col, (platform, name) in enumerate((("rotor","Quadrotor"),("scout","Scout Mini"))):
            work,latency = panels[:,col]
            n=len(results[platform,"full"][0])
            work.set_title(f"({chr(97+col)})   {name}  ·  {n} inputs",loc="left",
                           fontweight="semibold",fontsize=9.3,pad=11)
            for ax in (work,latency):
                ax.spines[["top","right","left"]].set_visible(False)
                ax.grid(axis="x",color=GRID,lw=.6)
                ax.set_axisbelow(True)
                ax.set_yticks([2,1,0],LABELS if col==0 else [""]*3)
                ax.tick_params(axis="y",length=0,pad=5)
                ax.tick_params(axis="x",length=2.5,width=.55)
                ax.set_ylim(-.48,2.58)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            for row,mode in enumerate(MODES):
                qs,ms = results[platform,mode]
                y = 2-row
                color = COLORS[row]
                mean = np.mean(qs)
                bar = work.barh(y, mean, height=.26, color=color, edgecolor="none")
                work.bar_label(bar, labels=[f"{mean:.1f}"], padding=4, fontsize=7.8, color=color)
                p50,p95 = np.percentile(ms,[50,95])
                latency.plot([p50,p95],[y,y],lw=1.65,color=color)
                latency.plot(p50,y,marker="o",ms=4.7,color=color)
                latency.plot(p95,y,marker="|",ms=8.8,mew=1.4,color=color)
                latency.annotate(f"{p95:.1f}", (p95,y), xytext=(4,0),textcoords="offset points",
                                 ha="left",va="center",fontsize=7.6,color=color)
            upper = max(float(np.percentile(results[platform,m][1],95)) for m in MODES)
            latency.set_xlim(0,upper*1.25)
            work.set_xlim(0,67)
            work.set_xlabel("Mean candidate QPs per input")
            latency.set_xlabel("Planning latency (ms)  ·  median to P95")
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,bbox_inches="tight",pad_inches=.08,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    draw(args.data,args.out)

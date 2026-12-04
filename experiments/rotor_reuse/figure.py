"""Render the paired rotor planning latency and per-input speedup figure."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from . import cohort

BACKENDS = {
    "fresh": ("Fresh solver", "#667684", "o"),
    "reused": ("Persistent solver", "#367E83", "s"),
    "condensed": ("Partial condensing", "#424872", "D"),
    "canonical": ("Canonical dispatch", "#AA724B", "^"),
}
INK = "#273445"
GRID = "#DCE4E9"


def requests(data):
    source = data/"requests.jsonl.gz"
    meta = json.loads((data/"protocol.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=meta["archive_sha256"]:
        raise ValueError("Raw timing archive does not match the manifest")
    with gzip.open(source,"rt") as fp:
        rows=list(map(json.loads,fp))
    if [(r["start"],cohort.PRICES.index(r["price"]),r["mode"]) for r in rows]!=cohort.schedule():
        raise ValueError("Unexpected study order")
    pairs=defaultdict(dict)
    for r in rows:
        key=(r["start"],r["price"])
        pairs[r["mode"]].setdefault(key,[]).append(r["wall_ns"]*1e-6)
    return {arm:{k:np.mean(v) for k,v in times.items()} for arm,times in pairs.items()}


def draw(data,out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    times=requests(data)
    settings={"font.family":"DejaVu Sans","font.size":8,"text.color":INK,"axes.labelcolor":INK,
              "axes.edgecolor":"#98A9B5","axes.linewidth":.6,"xtick.color":INK,"ytick.color":INK,
              "pdf.fonttype":42,"ps.fonttype":42}
    with plt.rc_context(settings):
        fig,(latency,speed)=plt.subplots(1,2,figsize=(8.4,3.4),
                                        gridspec_kw={"width_ratios":[1.12,1.]})
        for ax,title in ((latency,"(a)   Online planning latency"),(speed,"(b)   Paired speedup")):
            ax.set_title(title,loc="left",fontweight="semibold",fontsize=9.3,pad=10)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(length=2.5,width=.55)
            ax.grid(axis="x",color=GRID,lw=.55)
            ax.set_axisbelow(True)
        groups=[("Full scan",["full"]),("Actuator",["actuator_"+k for k in ("fresh","reused","condensed")]),
                ("Actuator + affine",["combined_"+k for k in BACKENDS])]
        for y,(_,arms) in enumerate(groups):
            offsets=(np.arange(len(arms))-(len(arms)-1)/2)*.16
            for delta,arm in zip(offsets,arms):
                _,color,marker=BACKENDS["fresh" if arm=="full" else arm.split("_")[1]]
                lo,hi=np.percentile(list(times[arm].values()),[50,95])
                pos=y+delta
                latency.plot([lo,hi],[pos,pos],color=color,lw=1.65)
                latency.plot(hi,pos,marker="|",color=color,ms=5,mew=1.1)
                latency.plot(lo,pos,marker=marker,color=color,ms=4.5)
        latency.set(yticks=range(3),yticklabels=[g[0] for g in groups],
                    ylim=(2.52,-.42),xlabel="Request time (ms) · median to P95")
        latency.set_xlim(left=0)
        latency.xaxis.set_major_locator(MaxNLocator(nbins=5))
        for y in (.5,1.5):
            latency.axhline(y,color=GRID,lw=.5,zorder=0)
        base=times["combined_fresh"]
        for kind in ("reused","condensed","canonical"):
            _,color,marker=BACKENDS[kind]
            values=np.sort([v/times["combined_"+kind][key] for key,v in base.items()])
            cumulative=np.arange(1,len(values)+1)/len(values)*100
            speed.step(values,cumulative,where="post",color=color,lw=1.45)
            speed.plot(values[::8],cumulative[::8],ls="none",marker=marker,color=color,ms=3.2)
        speed.axvline(1.,color=INK,lw=.8,ls="--",alpha=.7)
        speed.set(ylim=(0,103),yticks=[0,25,50,75,100],ylabel="Cumulative share of 48 inputs (%)",
                  xlabel="Fresh / optimized time · combined screen")
        low, high = speed.get_xlim()
        ticks = np.arange(np.ceil(low*4), np.floor(high*4)+1)/4
        speed.set_xticks(ticks)
        handles=[Line2D([],[],ls="none",marker=m,color=c,markersize=5,label=label)
                 for label,c,m in BACKENDS.values()]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.025),ncol=4,
                   frameon=False,handlelength=1.1,columnspacing=1.55,fontsize=7.8)
        fig.subplots_adjust(left=.143,right=.985,bottom=.27,top=.88,wspace=.34)
        out.parent.mkdir(exist_ok=True,parents=True)
        fig.savefig(out,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    draw(args.data,args.out)

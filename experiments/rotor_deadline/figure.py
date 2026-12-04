"""Verified fixed-input rotor latency, native work and run-order comparisons."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

MODES = ("full","window","ordering","fast")
LABELS = ("Complete scan","Previous window","Ordering only","Face transfer")
COLORS = ("#687886","#718d9d","#aa7e58","#353b62")


def read(data):
    def read_csv(name):
        with (data/name).open(newline="") as f:
            return list(csv.DictReader(f))

    manifest=json.loads((data/"manifest.json").read_text())
    audit=json.loads((data/"audit.json").read_text())
    path=data/"requests.jsonl.gz"
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=manifest["archive_sha256"] or audit["archive_sha256"]!=digest:
        raise ValueError("Archive or audit does not match the plotted observations")
    with gzip.open(path,"rt") as f:
        raw=[json.loads(line) for line in f]
    metrics={}
    orders={(r["mode"],int(r["order"])):float(r["p95_ms"]) for r in read_csv("by_order.csv")}
    for row in read_csv("summary.csv"):
        mode=row["mode"]
        n,nrep=int(row["inputs"]),int(row["repeats"])
        values=np.full((n,nrep),np.nan)
        solves=[]
        for request in raw:
            if request["mode"]!=mode:
                continue
            i,j=request["index"],request["repeat"]-1
            if np.isfinite(values[i,j]):
                raise ValueError("Repeated timing identity")
            values[i,j]=request["wall_ns"]*1e-6
            if j==0:
                solves.append(request["qps"])
        if not np.isfinite(values).all() or len(solves)!=n:
            raise ValueError("Incomplete fixed-input times")
        med=np.median(values,axis=1)
        if (not np.isclose(np.percentile(med,95),float(row["p95_ms"])) or
                int(row["dispatch_qps"])!=sum(solves) or
                not np.allclose(np.percentile(values,95,axis=0),[orders[mode,j] for j in range(1,nrep+1)])):
            raise ValueError("Raw data and reported metrics differ")
        metrics[mode]=(med,np.percentile(values,95,axis=0),float(np.mean(solves)))
    return metrics


def draw(data,repeat,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    primary,second=read(data),read(repeat)
    if set(primary)!=set(MODES) or set(second)!={"window","fast"}:
        raise ValueError("Expected complete four-arm study and separate two-arm replication")
    ink="#233649"
    grid="#dbe3e8"
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.labelcolor":ink,
                         "text.color":ink,"xtick.color":ink,"ytick.color":ink,
                         "axes.titleweight":"semibold","pdf.fonttype":42,"axes.linewidth":.7}):
        fig,axes=plt.subplots(2,2,figsize=(7.35,4.9))
        latency,paired,work,stability=axes.ravel()
        for ax in axes.ravel():
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#9eacb5")
            ax.tick_params(length=2.4,width=.65)
            ax.set_axisbelow(True)
        latency.set_title("(a)   Validated motor dispatch",loc="left",pad=8)
        work.set_title("(c)   Native solves per input",loc="left",pad=8)
        for i,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS,strict=True)):
            observations,_,nq=primary[mode]
            p50,p95=np.percentile(observations,[50,95])
            y=3-i
            latency.plot([p50,p95],[y,y],color=color,lw=1.5)
            latency.plot(p50,y,"o",color=color,ms=3.6)
            latency.plot(p95,y,"|",color=color,ms=7.2)
            latency.annotate(f"{p95:.1f}",(p95,y),xytext=(3,0),textcoords="offset points",
                             ha="left",va="center",fontsize=7.2,color=color)
            work.barh(y,nq,height=.37,color=color)
            work.annotate(f"{nq:.1f}",(nq,y),xytext=(4,0),textcoords="offset points",
                          va="center",fontsize=7.2,color=color)
        for ax in (latency,work):
            ax.set(yticks=list(range(3,-1,-1)),yticklabels=LABELS,ylim=(-.6,3.65))
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y",length=0)
            ax.grid(axis="x",color=grid,lw=.55)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        latency.set_xlim(0,max(60.,max(np.percentile(primary[m][0],95) for m in MODES)*1.2))
        latency.axvline(50,color="#8d6848",lw=.8,ls=(0,(3,2)))
        latency.set_xlabel("Request latency (ms) · median to P95")
        work.set_xlim(0,max(primary[m][2] for m in MODES)*1.18)
        work.set_xlabel("Native QPs including final dispatch")
        paired.set_title("(b)   Paired input latency",loc="left",pad=8)
        old,new=primary["window"][0],primary["fast"][0]
        for i,(price,marker,color) in enumerate((("0.05","o",COLORS[1]),("0.20","D",COLORS[3]))):
            paired.scatter(old[i::2],new[i::2],s=15,marker=marker,alpha=.78,
                           color=color,linewidths=0,label=f"Time price {price}")
        paired.set(xlabel="Previous window latency (ms)",ylabel="Face transfer latency (ms)")
        paired.legend(loc="upper left",fontsize=6.9,frameon=False,handlelength=1)
        paired.set_ylim(0,max(new)*1.35)
        paired.xaxis.set_major_locator(MaxNLocator(5))
        paired.yaxis.set_major_locator(MaxNLocator(4))
        paired.grid(color=grid,lw=.55)
        stability.set_title("(d)   P95 by timing order",loc="left",pad=8)
        for mode,label,color,marker in (("window","Previous",COLORS[1],"o"),("fast","Transfer",COLORS[3],"D")):
            stability.plot(np.arange(4)+1,primary[mode][1],color=color,lw=1.15,marker=marker,ms=4,label=label)
            stability.plot(np.arange(2)+5,second[mode][1],color=color,lw=1.15,marker=marker,ms=4)
        stability.axhline(50,color="#8d6848",lw=.8,ls=(0,(3,2)),label="50 ms")
        stability.axvline(4.5,color="#a8b6bf",ls=":",lw=.75)
        stability.set(xticks=range(1,7),xticklabels=["1","2","3","4","1","2"],
                      xlabel="Primary orders            Fresh build",ylabel="P95 latency (ms)")
        peak=max(50.,*(float(max(m[k][1])) for m in (primary,second) for k in ("window","fast")))
        stability.set_ylim(0,peak*1.24)
        stability.grid(axis="y",color=grid,lw=.55)
        stability.legend(loc="upper left",ncol=3,frameon=False,fontsize=6.5,
                         handlelength=1.3,columnspacing=.9)
        fig.subplots_adjust(left=.146,right=.988,bottom=.115,top=.934,hspace=.61,wspace=.35)
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","repeat","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    draw(args.data,args.repeat,args.out)

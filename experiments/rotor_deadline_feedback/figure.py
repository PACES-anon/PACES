"""Plot delivery, hover and ground events from verified nonlinear trajectories."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MODES=("full","window","fast")
LABELS=("Full scan","Previous window","New search")
COLORS=("#697a86","#7397ac","#383d63")
MARKERS=("o","s","D")
ROWS=(("primary",50),("primary",100),("reverse",50))


def read(data):
    with (data/"summary.csv").open() as fp:
        stats={(r["cohort"],r["phase"],int(r["budget_ms"]),r["mode"]):r
               for r in csv.DictReader(fp) if r["family"]=="all"}
    with (data/"per_episode.csv").open() as fp:
        episodes=list(csv.DictReader(fp))
    for key,row in stats.items():
        recs=[r for r in episodes if (r["cohort"],r["phase"],int(r["budget_ms"]),r["mode"])==key]
        if len(recs)!=12 or len(recs)!=int(row["starts"]):
            raise ValueError("Expected twelve matched starts")
        for name in ("ground","success","on_time","releases"):
            def value(r):
                if name in ("ground","success"):
                    return int(r[name]=="True")
                return int(r[name])
            if sum(map(value,recs))!=int(row[name]):
                raise ValueError(f"Summary {name} differs from episode counts")
    if len(stats)!=18:
        raise ValueError("Incomplete figure input")
    return stats


def draw(data,out):
    stats=read(data)
    columns=(("on_time","(a)  On-time delivery","Share of observed releases (%)"),
             ("success","(b)  Strict hover at 4 s","Successful starts out of 12"),
             ("ground","(c)  Ground crossings","Exits out of 12"))
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8.1,"axes.linewidth":.55,
                         "pdf.fonttype":42,"svg.fonttype":"none","text.color":"#293644",
                         "axes.labelcolor":"#293644","xtick.color":"#425060","ytick.color":"#425060"}):
        fig,axes=plt.subplots(2,3,figsize=(8.2,4.25),sharex="col")
        for i,(cohort,label) in enumerate((("historical","Historical starts"),("heldout","New difficult starts"))):
            for j,(field,title,xlabel) in enumerate(columns):
                ax=axes[i,j]
                for k,mode in enumerate(MODES):
                    values=[]
                    for phase,budget in ROWS:
                        r=stats[cohort,phase,budget,mode]
                        values.append(100*int(r[field])/int(r["releases"]) if field=="on_time" else int(r[field]))
                    ax.plot(values,np.arange(3)+(k-1)*.20,linestyle="none",color=COLORS[k],marker=MARKERS[k],
                            ms=4.6,markeredgewidth=0,clip_on=False)
                ax.set_yticks(range(3),["50 ms","100 ms","50 ms repeat"] if j==0 else [])
                ax.set_ylim(2.45,-.45)
                ax.set_xlim((-.8,100.8) if j==0 else (-.15,12.15))
                ax.set_xticks([0,25,50,75,100] if j==0 else [0,3,6,9,12])
                ax.tick_params(length=0,pad=4)
                ax.spines[["top","right","left"]].set_visible(False)
                ax.spines["bottom"].set_color("#a8b6c2")
                ax.grid(axis="x",color="#dbe4e8",lw=.6)
                ax.set_axisbelow(True)
                if i==0:
                    ax.set_title(title,loc="left",fontsize=9.0,pad=13,fontweight="semibold")
                else:
                    ax.set_xlabel(xlabel,labelpad=5)
            axes[i,0].text(-.40,1.03,label,transform=axes[i,0].transAxes,
                           va="bottom",ha="left",fontsize=7.8,fontweight="semibold")
        handles=[Line2D([],[],linestyle="none",marker=m,color=c,ms=5) for m,c in zip(MARKERS,COLORS)]
        fig.legend(handles,LABELS,loc="lower center",bbox_to_anchor=(.5,.014),
                   fontsize=8,ncol=3,frameon=False,handlelength=1.0,columnspacing=2.6)
        fig.subplots_adjust(left=.14,right=.985,bottom=.195,top=.85,wspace=.26,hspace=.53)
        out.parent.mkdir(exist_ok=True,parents=True)
        fig.savefig(out,bbox_inches="tight",pad_inches=.08,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    draw(args.data,args.out)

"""Show where the two certified policies spend native ADMM iterations."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def draw(data, out):
    modes = ("previous", "window")
    work = {mode:np.zeros(61, dtype=np.int64) for mode in modes}
    with gzip.open(data/"requests.jsonl.gz", "rt") as stream:
        for row in map(json.loads,stream):
            if row["repeat"]==1 and row["mode"] in work:
                for candidate in row["candidates"]:
                    work[row["mode"]][candidate["T"]] += candidate["iterations"]
    with (data/"summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r["price"]=="all" and r["mode"] in work:
                if int(r["iterations"]) != work[r["mode"]].sum():
                    raise ValueError("Work profile differs from verified native iteration count")
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":6.7,"axes.linewidth":.55,
                         "pdf.fonttype":42,"svg.fonttype":"none"}):
        fig, ax=plt.subplots(figsize=(3.35,1.20))
        x=np.arange(5,61)
        for m,col,label in (("previous","#638294","Previous suffix"),("window","#343957","Certified window")):
            ax.step(x,work[m].cumsum()[x]/1e6,where="post",color=col,lw=1.45,label=label)
        ax.set(xlim=(5,60),ylim=(0,1.16*max(v.sum() for v in work.values())/1e6),
               xticks=[6,20,40,60],xlabel="Candidate horizon (steps)",ylabel="Iterations (million)")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#a2acb4")
        ax.tick_params(length=2,width=.5,pad=2)
        ax.grid(axis="y",color="#dde3e8",lw=.5)
        ax.legend(loc="upper center",bbox_to_anchor=(.53,1.33),frameon=False,ncol=2,
                  handlelength=1.65,columnspacing=1.2,fontsize=6.5)
        fig.subplots_adjust(left=.155,right=.98,bottom=.33,top=.78)
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,metadata={"CreationDate":None,"ModDate":None})
        plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    draw(args.data,args.out)

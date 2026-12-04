"""Main-text paired benchmark outcomes for the separately seeded difficult hover starts."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .figure import read


def draw(data,out):
    stats=read(data)
    modes=("full","window","fast")
    labels=("Full scan","Window","Motor faces")
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":6.6,"axes.linewidth":.55,
                         "text.color":"#293644","pdf.fonttype":42,"svg.fonttype":"none"}):
        fig,axes=plt.subplots(1,2,figsize=(3.35,1.27),sharey=True)
        for ax,budget in zip(axes,(50,100),strict=True):
            for j,mode in enumerate(modes):
                row=stats["heldout","primary",budget,mode]
                y=2-j
                ax.plot(int(row["success"]),y+.085,'o',ms=3.7,color='#344569',label='Strict hover' if j==0 else None)
                ax.plot(int(row["ground"]),y-.085,'D',ms=3.5,mew=.9,color='#a27051',
                        mfc='white',label='Ground exit' if j==0 else None)
            ax.set_title(f'{budget} ms',fontsize=7,fontweight='semibold',pad=2.3)
            ax.set_xlim(-.7,12.7);ax.set_ylim(-.5,2.5)
            ax.set_xticks([0,3,6,9,12]);ax.set_yticks((2,1,0),labels)
            ax.spines[['top','right','left']].set_visible(False)
            ax.spines['bottom'].set_color('#a4afba')
            ax.tick_params(axis='y',length=0,pad=2)
            ax.tick_params(axis='x',length=2,pad=1)
            ax.grid(axis='x',color='#dfe5e8',lw=.55)
        fig.text(.59,.145,'Starts out of 12',fontsize=6.5,ha='center')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,
                   bbox_to_anchor=(.55,-.045),fontsize=6.4,columnspacing=1.25,handlelength=1)
        fig.subplots_adjust(left=.195,right=.99,top=.83,bottom=.32,wspace=.18)
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,metadata={"CreationDate":None,"ModDate":None});plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();draw(args.data,args.out)

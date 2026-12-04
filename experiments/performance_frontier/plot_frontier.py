"""Make the latency plate from individual timed requests, not archived summaries."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
BEFORE, AFTER, INK, QUIET = "#97aaba", "#35496a", "#253443", "#536575"


def pairs(path, group):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['group'] == group]
    return tuple(np.array([float(r[m+'_wall_ms']) for r in rows]) for m in ('baseline','candidate'))


def scout(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return tuple(np.array([float(r['ns'])/1e3 for r in rows if r['arm']==m])
                 for m in ('native_full','native_prefix'))


def plot(data, out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#cad3d9','axes.labelcolor':QUIET,
                         'xtick.color':QUIET,'ytick.color':QUIET,'text.color':INK})
    flight=lambda p,g: pairs(data/p/'pairs.csv',g)
    charts=[
        ('a','Generic QR · flight','Compiled backward pass → both passes compiled','ms',flight('data','flight'),flight('reverse_data','flight')),
        ('b','Generic QR · parking','Compiled backward pass → both passes compiled','ms',flight('data','docking'),flight('reverse_data','docking')),
        ('c','Flight dynamics','Same solver, original → compiled transition','ms',flight('flight_rollout_data','flight'),flight('flight_rollout_reverse','flight')),
        ('d','Scout Mini · stopping rule','Same compiled backend, full scan → PACES','µs',scout(data/'scout_data/calls.csv'),scout(data/'scout_repeat/calls.csv')),
    ]
    fig,axes=plt.subplots(2,2,figsize=(7.55,4.95))
    fig.subplots_adjust(left=.105,right=.97,bottom=.12,top=.79,hspace=1.05,wspace=.36)
    fig.text(.055,.965,'Planning latency',size=15,weight='semibold',va='top')
    handles=[Line2D([0],[0],color=BEFORE,lw=2,label='Baseline'),
             Line2D([0],[0],color=AFTER,lw=2,label='Optimized'),
             Line2D([0],[0],marker='o',mfc='white',mec=QUIET,lw=0,label='P95 in reversed order')]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.965),ncol=3,fontsize=7.5,
               frameon=False,handlelength=1.5,columnspacing=1.2)
    for i,(ax,(letter,title,subtitle,unit,primary,second)) in enumerate(zip(axes.flat,charts)):
        ax.text(0,1.31,'('+letter+')  '+title,transform=ax.transAxes,size=10,weight='semibold')
        ax.text(0,1.13,subtitle,transform=ax.transAxes,color=QUIET,fontsize=7.4)
        ax.axhline(95,color='#d5dde2',lw=.6,ls=':',zorder=0)
        for v,w,c in zip(primary,second,(BEFORE,AFTER)):
            x=np.sort(v)
            ax.step(np.r_[x[0] if letter=='d' else 0.,x],np.r_[0,np.arange(1,len(x)+1)*100/len(x)],where='post',lw=1.65,color=c)
            ax.plot(np.percentile(w,95),95,'o',ms=4.4,mec=c,mfc='white',mew=1.1,zorder=3)
        ax.set(xlim=(0,max(max(v.max() for v in primary),max(np.percentile(w,95) for w in second))*1.05),
               ylim=(0,103),yticks=[0,50,95],xlabel='Planning time ('+unit+')')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3)); ax.tick_params(length=2.5,pad=2)
        if letter=='d':
            from matplotlib.ticker import FixedLocator, ScalarFormatter
            ax.set_xscale('log')
            ax.set_xlim(10,600)
            ax.xaxis.set_major_locator(FixedLocator([10,25,50,100,250,500]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(axis='x',which='minor',length=0)
            ax.set_xlabel('Planning time (µs, log scale)')
        if i%2==0: ax.set_ylabel('Requests (%)')
        ax.set_axisbelow(True)
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,metadata={'Creator':'PACES plotting code','CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=HERE);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();plot(args.data,args.out)

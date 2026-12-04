"""Plot verified Scout tail latency and sampled settling on paired starting poses."""
import argparse
import csv
import json
import math
from pathlib import Path

MODES = ('affine', 'tail')
ORDERS = ('primary', 'reverse')
INK = '#293642'
GRID = '#DEE5E9'
GLOBAL = '#708696'
LOCAL = '#353F64'


def read_table(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def measurements(data):
    manifest = json.loads((data / 'manifest.json').read_text())
    verified = json.loads((data / 'verification.json').read_text())
    if verified['archive_sha256'] != manifest['archive_sha256']:
        raise ValueError('Replay and measurement archives differ')

    def phase_stats(rows):
        selected = [r for r in rows if r['cohort'] in ORDERS and r['budget_ms'] == '50']
        values = {(r['cohort'],r['mode']): (float(r['latency_ms_p99']), int(r['attempted']))
                  for r in selected}
        expected = {(order, mode) for order in ORDERS for mode in MODES}
        if set(values) != expected or len(selected) != len(expected):
            raise ValueError('Missing or duplicate 50 ms latency result')
        if any(not math.isfinite(v) or v < 0 or n <= 0 for v,n in values.values()):
            raise ValueError('Invalid latency statistic')
        return values

    overall = phase_stats(read_table(data / 'summary.csv'))
    captured = phase_stats([r for r in read_table(data / 'by_phase.csv') if r['phase']=='acquire'])
    changes = {}
    pairs = read_table(data / 'paired.csv')
    for cohort, n in [('primary',64),('reverse',64),('diagnostic',7)]:
        rows = [r for r in pairs if r['cohort']==cohort and r['budget_ms']=='50']
        expected = {s['seed'] for s in manifest['starts'][cohort]}
        if len(rows) != n or {int(r['seed']) for r in rows} != expected:
            raise ValueError('Unpaired settling cohort')
        differences = [float(r['saving_s']) for r in rows]
        if not all(math.isfinite(v) for v in differences):
            raise ValueError('Invalid settling time difference')
        changes[cohort] = (sum(v > 0 for v in differences),
                           sum(v == 0 for v in differences),
                           sum(v < 0 for v in differences))
    return overall, captured, changes


def draw(data, out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    overall, capture, changes = measurements(data)
    max_time = max(v for group in (overall,capture) for v,n in group.values())
    rc = {'font.family':'DejaVu Sans','font.size':8, 'text.color':INK,'axes.labelcolor':INK,
          'xtick.color':INK,'ytick.color':INK,'axes.edgecolor':'#A9B5BE',
          'axes.linewidth':.6,'pdf.fonttype':42,'pdf.compression':9}

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(7.5,4.55))
        layout = fig.add_gridspec(2,2,left=.155,right=.98,bottom=.125,top=.92,
                                  height_ratios=(1.,.98),wspace=.48,hspace=.97)

        def style(ax, title):
            ax.set_title(title,loc='left',fontsize=10,fontweight='semibold',pad=8)
            ax.spines[['left','top','right']].set_visible(False)
            ax.tick_params(axis='y',length=0,pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis='x',color=GRID,lw=.55)

        for column, (group, title) in enumerate(((overall,'(a)  All requests'),(capture,'(b)  Position capture'))):
            ax = fig.add_subplot(layout[0,column])
            style(ax, title)
            counts = []
            for order,y in zip(ORDERS,(1,0)):
                (old,n_old),(new,n_new) = [group[order,mode] for mode in MODES]
                counts.append(f'{n_old:,}' if n_old==n_new else f'{n_old:,} / {n_new:,}')
                ax.plot((old,new),(y+.09,y-.09),lw=1,color='#BDCAD3',zorder=1)
                for val,dy,c,mark in [(old,.09,GLOBAL,'o'),(new,-.09,LOCAL,'D')]:
                    ax.plot(val,y+dy,marker=mark,ls='',mec='white',mew=.45,color=c,ms=5.5,zorder=3)
                    offset = (0,5) if dy>0 else (0,-6)
                    ax.annotate(f'{val:.2f}',(val,y+dy),xytext=offset,textcoords='offset points',
                                ha='center',va='bottom' if dy>0 else 'top',color=c,fontsize=7.3)
            ax.set(yticks=[1,0],yticklabels=[f'Primary\n{counts[0]}',f'Reverse\n{counts[1]}'],
                   ylim=(-.38,1.4),xlim=(0,1.15*max_time),xlabel='P99 planning latency (ms)')
            ax.xaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))

        markers = [Line2D([],[],ls='',marker=mark,color=c,ms=5,label=name) for mark,c,name in
                   [('o',GLOBAL,'Global affine search'),('D',LOCAL,'Localized search')]]
        fig.legend(handles=markers,loc='center',bbox_to_anchor=(.54,.548),ncol=2,
                   handletextpad=.2,columnspacing=1.9,frameon=False,fontsize=7.8)

        ax = fig.add_subplot(layout[1,:])
        style(ax, '(c)  Sampled settling time on paired starts')
        colors = ('#46767D','#D9E0E6','#A27256')
        for cohort,y in zip(('primary','reverse','diagnostic'),(2,1,0)):
            counts = changes[cohort]
            x = 0.
            for count,c in zip(counts,colors,strict=True):
                w = 100*count/sum(counts)
                if w:
                    ax.barh(y,w,left=x,height=.52,color=c,edgecolor='white',linewidth=.65)
                    if w >= 4:
                        ax.text(x+w/2,y,str(count),va='center',ha='center',fontsize=7.3,
                                color=INK if c==colors[1] else 'white')
                x += w
        ax.set(yticks=[2,1,0],yticklabels=['Primary · 64','Reverse · 64','Historical · 7'],
               ylim=(-.48,2.48),xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Paired starts (%)')
        legend = [Patch(facecolor=c,edgecolor='none',label=t) for c,t in
                  zip(colors, ('Earlier','Same','Later'), strict=True)]
        ax.legend(handles=legend,ncol=3,fontsize=7.5,frameon=False,loc='upper right',
                  bbox_to_anchor=(1.01,1.42),handlelength=1.1,columnspacing=1.2)
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    draw(args.data, args.out)

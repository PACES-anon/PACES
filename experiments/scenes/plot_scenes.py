"""Plot measured planar transfer and docking results, using only the two supplied logs."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle


HERE = Path(__file__).resolve().parent
TEAL = "#00766f"
NAVY = "#193e56"
GOLD = "#ab5413"
GRAY = "#65727a"
GRID = "#dbe1e1"


def normalized_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def read_paths(file):
    groups = {}
    with file.open(newline="") as stream:
        for row in csv.DictReader(stream):
            limit, price = float(row["limit"]), float(row["w"])
            if limit == .65:
                groups.setdefault(price, []).append([float(row[q]) for q in ("t","x","y","vx","vy","ax","ay")])
    assert set(groups) == {.01, .10}
    paths = {w: np.array(rows) for w, rows in groups.items()}
    np.testing.assert_allclose(paths[.01][0,1:5], paths[.10][0,1:5], rtol=0, atol=0)
    for v in paths.values():
        t = v[:,0]
        np.testing.assert_array_equal(t, np.arange(len(t)))
        assert np.max(v[(1<=t)&(t<=12),1]) <= -1.50
        assert np.min(v[(13<=t)&(t<=28),2]) >= .35
        assert np.min(v[t>=29,1]) >= -1.05
        assert np.max(np.abs(v[-1,1:3])) <= .045 and np.max(np.abs(v[-1,3:5])) <= .07
        assert np.max(np.abs(v[:-1,5:])) <= .65 and np.max(np.abs(v[1:,3:5])) <= 1.2
    return paths


def read_endpoints(file):
    by_case = {}
    with gzip.open(file, "rt") as stream:
        for line in stream:
            r = json.loads(line)
            if r["condition"] == "disturbed":
                by_case.setdefault(r["seed"], {})[r["method"]] = r
    assert sorted(by_case) == list(range(20))
    values = []
    for records in by_case.values():
        r = records["prefix"]
        end = np.array(r["states"][-1])
        assert set(records) == {"HOP", "full_scan", "prefix"}
        for m in records.values():
            np.testing.assert_allclose(end, m["states"][-1], rtol=0, atol=1e-10)
        physical = [np.linalg.norm(end[:2]), abs(normalized_angle(end[2])), abs(end[3])]
        np.testing.assert_allclose(physical, [r["pos_error"],r["yaw_error"],r["speed_error"]], rtol=1e-10, atol=1e-12)
        position_ok, yaw_ok, speed_ok = [a <= b for a,b in zip(physical, [.12, .15, .15])]
        success = position_ok and yaw_ok and speed_ok and r["plan_failures"] == 0
        assert success == r["success"]
        # Every failure rendered with the cross must fail position and no other test.
        assert yaw_ok and speed_ok and r["plan_failures"] == 0
        values.append([end[0], end[1], int(success)])
    return np.array(values)


def transfer(ax, paths):
    v = paths[.01]
    for price, shade, dash in [(.01,NAVY,"-"),(.10,GOLD,(0,(4,2)))]:
        p = paths[price]
        ax.plot(p[:,1],p[:,2],color=shade,lw=1.55,ls=dash,zorder=3)
        ax.plot(p[-1,1],p[-1,2],"o",ms=2.5,color=shade,zorder=4)
    ax.scatter(v[0,1], v[0,2],s=18,color=NAVY,marker="s",zorder=5)
    ax.annotate("Start",v[0,1:3],xytext=(0,-12),textcoords="offset points",ha="center",size=7.0)
    box = Rectangle((-.045,-.045),.09,.09,ec=TEAL,fc="#d9eee8",lw=1.0,zorder=2)
    ax.add_patch(box)
    ax.annotate("Terminal box",(0,-.045),xytext=(-7,-12),textcoords="offset points",ha="right",
                color=TEAL,size=6.7,arrowprops=dict(arrowstyle="-",lw=.55,color=TEAL,shrinkB=1))
    # Three independent guides for the stated knot ranges. These lines do not
    # outline a static obstacle or assert what happens between sample times.
    for bound, sign, label, align in [(-1.5,-1,"1–12","right"),(-1.05,1,"29–T","left")]:
        ax.plot([bound,bound],[-.06,.29], color=GRAY,ls=(0,(2.4,2)),lw=.8,zorder=1)
        at = .105
        ax.annotate("",(bound+sign*.23,at),(bound,at),arrowprops=dict(arrowstyle="-|>",lw=.8,color=GRAY,shrinkA=0,shrinkB=0,mutation_scale=7))
        ax.text(bound+sign*.09,.022,label,ha=align,color=GRAY,size=6.35)
    ax.plot([-1.92,-.42],[.35,.35],color=GRAY,ls=(0,(2.4,2)),lw=.8,zorder=1)
    ax.annotate("",(-1.22,.475),(-1.22,.35),arrowprops=dict(arrowstyle="-|>",lw=.8,color=GRAY,shrinkA=0,shrinkB=0,mutation_scale=7))
    ax.text(-1.22,.49,"13–28",ha="center",color=GRAY,size=6.4)
    ax.set(xlim=(-2.76,.22),ylim=(-.16,.6),xlabel="Longitudinal position, $x$ (m)",ylabel="Lateral position, $y$ (m)",
           xticks=[-2.5,-2,-1.5,-1,-.5,0],yticks=[0,.2,.4,.6])
    ax.grid(axis="y")
    handles = [Line2D([],[],color=c,lw=1.5,ls=ls,label=f"$w={p:.2f}$, $T={len(paths[p])-1}$")
               for p,c,ls in [(.01,NAVY,"-"),(.10,GOLD,(0,(4,2)))]]
    ax.legend(handles=handles,ncol=2,loc="lower left",bbox_to_anchor=(-.02,1.015),frameon=False,
              borderaxespad=0,columnspacing=1.3,handlelength=1.9)


def docking(ax, endpoints):
    good = endpoints[:,2].astype(bool)
    # y is horizontal so that the lateral spread is readily visible; scale is isotropic.
    circle = Circle((0,0),.12,ec=GRAY,fc="#f1f5f3",ls=(0,(3,2)),lw=.9,zorder=1)
    ax.add_patch(circle)
    ax.axhline(0,color=GRID,lw=.5,zorder=0)
    ax.axvline(0,color=GRID,lw=.5,zorder=0)
    ax.scatter(endpoints[good,1],endpoints[good,0],s=15,marker="o",fc=TEAL,ec="white",lw=.45,zorder=4,
               label=f"Success ({good.sum()})")
    ax.scatter(endpoints[~good,1],endpoints[~good,0],s=21,marker="x",c=GOLD,lw=1.1,zorder=4,
               label=f"Position miss ({(~good).sum()})")
    ax.annotate("0.12 m radius",(.072,.096),xytext=(.12,.111),size=6.5,color=GRAY,ha="center",
                arrowprops=dict(arrowstyle="-",color=GRAY,lw=.55,shrinkA=0,shrinkB=1))
    ax.set_aspect("equal",adjustable="box")
    ax.set(xlim=(-.223,.223),ylim=(-.136,.136),xlabel="Lateral offset, $y$ (m)",ylabel="Longitudinal offset, $x$ (m)",
           xticks=[-.2,-.1,0,.1,.2],yticks=[-.1,0,.1])
    ax.legend(ncol=2,loc="lower left",bbox_to_anchor=(-.015,1.025),frameon=False,borderaxespad=0,
              columnspacing=1.05,handlelength=1.1,handletextpad=.38)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths",type=Path,default=HERE.parent/"constrained/data/paths.csv")
    p.add_argument("--episodes",type=Path,default=HERE.parent/"closed_loop/docking.jsonl.gz")
    p.add_argument("--out",type=Path,default=HERE/"scenes.pdf")
    args=p.parse_args()
    paths, endpoints=read_paths(args.paths),read_endpoints(args.episodes)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.7,"axes.labelsize":7.7,"xtick.labelsize":7,
                         "ytick.labelsize":7,"legend.fontsize":6.85,"axes.axisbelow":True,"grid.color":GRID,
                         "grid.linewidth":.42,"axes.linewidth":.55,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":GRAY,"xtick.major.size":2.6,"ytick.major.size":2.6,"xtick.major.width":.5,
                         "ytick.major.width":.5,"pdf.fonttype":42,"text.color":NAVY,"axes.labelcolor":NAVY})
    fig=plt.figure(figsize=(7.05,2.34))
    ax1=fig.add_axes([.075,.22,.402,.54])
    ax2=fig.add_axes([.573,.22,.417,.54])
    fig.text(.075,.923,"(a)  Sampled corridor constraints",size=8.4,weight="bold")
    fig.text(.573,.923,"(b)  Disturbed docking endpoints",size=8.4,weight="bold")
    transfer(ax1,paths)
    docking(ax2,endpoints)
    fig.savefig(args.out,metadata={"Creator":"plot_scenes.py","CreationDate":None})
    plt.close(fig)


if __name__=="__main__":
    main()

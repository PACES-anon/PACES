"""Render archived failure anatomy and the paired held-out turn ablation."""
import math

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from .diagnose import ORIGINAL, selected
from .results import BUDGETS, MODES, LABELS

INK = "#2E3543"
INDIGO = "#393D69"
MIST = "#678DA4"
LIGHT = "#DCE5EA"
OCHRE = "#A35B3E"


def style_ax(ax, title):
    ax.set_title(title, loc="left", fontweight="semibold", fontsize=10, pad=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E7ECEF", linewidth=.55)
    ax.set_axisbelow(True)


def draw(path, index, seeds, stats):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.edgecolor": "#9DAAB4", "axes.linewidth": .65, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.6, 5.0), layout="constrained")
    ax, matrix, position, heading = fig.subplots(2, 2).ravel()
    style_ax(ax, "(a)   Three earlier misses at 50 ms")
    for r in selected(ORIGINAL):
        obs = [p["observation"] for p in r["plans"]] + [r["last_observation"]]
        t = np.arange(len(obs)) * .2
        ax.plot(t, [100*math.hypot(x, y) for x, y, *_ in obs], color=INDIGO, lw=1.35)
        ax.plot(t, [100*abs(x*math.cos(yaw)+y*math.sin(yaw)) for x, y, yaw, *_ in obs],
                color=MIST, lw=1.1, ls="--")
    ax.axhline(12, lw=.8, color=OCHRE, ls=":")
    ax.set(xlim=(1.6, 8.1), ylim=(-2, 70), ylabel="Position error (cm)", xlabel="Elapsed time (s)")
    ax.legend(handles=[Line2D([], [], color=INDIGO, label="Distance to dock"),
                       Line2D([], [], color=MIST, ls="--", label="Absolute longitudinal error"),
                       Line2D([], [], color=OCHRE, ls=":", label="Tolerance")],
              frameon=False, loc="upper right", handlelength=1.9, fontsize=7)

    by_side = sorted(seeds, key=lambda s: (index[s, 50, "baseline"]["family"], s))
    cells = [[index[s, b, m]["success"] for s in by_side] for b in BUDGETS for m in MODES]
    matrix.set_title("(b)   Strict docking on paired starts", loc="left", fontsize=10,
                     fontweight="semibold", pad=9)
    matrix.imshow(cells, cmap=ListedColormap([OCHRE, LIGHT]), vmin=0, vmax=1, aspect="auto",
                  interpolation="nearest", extent=(0,32,8,0))
    for row in range(1,8):
        matrix.axhline(row, color="white", lw=2.3 if row == 4 else .85)
    for col in range(1,32):
        matrix.axvline(col, color="white", lw=2.5 if col == 16 else .45)
    matrix.set_yticks(np.arange(.5,8), [f"{b} ms   {label}" for b in BUDGETS for label in LABELS], fontsize=7)
    matrix.set_xticks([8,24], ["16 left turns", "16 right turns"])
    matrix.tick_params(length=0)
    matrix.spines[:].set_visible(False)
    matrix.legend(handles=[Line2D([], [], marker="s", color=c, ls="", label=l, markersize=6)
                           for c,l in [(LIGHT,"Docked"),(OCHRE,"Missed")]], ncol=2,
                  loc="upper center", bbox_to_anchor=(.5,-.12), frameon=False, fontsize=7)

    groups = {(r["budget_ms"],r["mode"]): r for r in stats if r["side"] == "all"}
    for panel, name, title, unit, tol, threshold_label in (
            (position, "position_cm", "(c)   Final position", "Distance to dock (cm)", 12., "12 cm tolerance"),
            (heading, "heading_deg", "(d)   Final heading", "Absolute heading error (deg)",
             math.degrees(.15), "8.59° tolerance")):
        style_ax(panel, title)
        panel.axhline(tol, color=OCHRE, ls=":", lw=1.)
        panel.annotate(threshold_label, (.99, tol), xycoords=("axes fraction", "data"),
                       xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                       fontsize=7, color=OCHRE)
        for i, (b,c,marker) in enumerate(zip(BUDGETS, [MIST,INDIGO], ["o","D"])):
            x = np.arange(4) + (i-.5)*.24
            rs = [groups[b,m] for m in MODES]
            y = [r[name+"_p50"] for r in rs]
            panel.vlines(x, [r[name+"_p25"] for r in rs], [r[name+"_p75"] for r in rs], color=c, lw=2)
            panel.scatter(x,y,color=c,marker=marker,s=20,label=f"{b} ms",zorder=3)
        panel.set(xlim=(-.45,3.45), ylabel=unit)
        panel.set_ylim(bottom=-.5)
        panel.set_xticks(range(4), LABELS, fontsize=7.5)
    position.legend(frameon=False, loc="upper right", fontsize=7.2, ncol=2, handletextpad=.2)
    fig.supxlabel("Endpoint markers show medians over all 32 starts. Bars span the interquartile range.", fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)

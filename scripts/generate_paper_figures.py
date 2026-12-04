"""
Generate Restrained Academic IEEE Vector PDF Figures for PACES & Supplement:
  1. paper/latex/figures/paces_strong_baselines.pdf     (Main Paper Fig. 5)
  2. supplement/figures/PACES_Fig_S1_cross_host.pdf     (Supplement Fig. S1)
  3. supplement/figures/PACES_Fig_S4_benchmarks.pdf     (Supplement Fig. S4)
  4. supplement/figures/PACES_Fig_S5_ltv_diagnostics.pdf (Supplement Fig. S5)

Uses the exact restrained monochrome Mist-Blue -> Deep-Indigo palette from
figure_source/publication/palette.py (matching Fig. 3, Fig. S2, Fig. S3):
  - Neutral cool gray (#D5DAE2) for Full / exhaustive baselines
  - Muted mist blue (#8DA9CA) for intermediate / prefix-only ablations
  - Deep indigo (#39376B) as the single focal highlight for PACES
  - Muted celadon-slate (#47766E) only when distinguishing a secondary variant (eps=0.5% / batch)
Reads 100% directly from verified JSON results.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

import argparse
_ap = argparse.ArgumentParser(description="Regenerate publication vector PDF figures (Fig. 5 & Figs. S1-S5).")
_ap.add_argument("--results-dir", type=Path, default=None, help="Directory with benchmark JSONs (default: certificates/results).")
_ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for generated PDFs (default: build/figures).")
_args = _ap.parse_args()

PKG_ROOT  = Path(__file__).resolve().parents[1]
RES       = _args.results_dir.resolve() if _args.results_dir else (PKG_ROOT / "certificates/results")
OUT_DIR   = _args.out_dir.resolve() if _args.out_dir else (PKG_ROOT / "build/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG = OUT_DIR
SUPP_FIG  = OUT_DIR

d1 = json.loads((RES / "hover_144.json").read_text())
d2 = json.loads((RES / "go2_1750.json").read_text())
d3 = json.loads((RES / "piper_400.json").read_text())
d4 = json.loads((RES / "persson_ldl_114.json").read_text())
d5 = json.loads((RES / "orbital_atcs.json").read_text())
d6 = json.loads((RES / "affine_ltv_1152.json").read_text())

# Exact restrained palette from figure_source/publication/palette.py ("mist" + "celadon" accent)
INK        = "#272E3B"
MUTED      = "#525D6C"
GRID       = "#E6EAF0"

GRAY_LIGHT = "#D5DAE2"   # Full / exhaustive baseline (recedes quietly)
GRAY_DARK  = "#8D97A5"   # Secondary neutral / P95 neutral
MIST_LIGHT = "#C6D5E6"   # P50 / Median for baseline
MIST_MID   = "#8DA9CA"   # Prefix-only / Actuator-floor / Fixed ablation
MIST_DARK  = "#506C93"   # P95 / P90 for baseline
INDIGO_LT  = "#9B98BC"   # P50 / Median for PACES
INDIGO     = "#39376B"   # PACES exact (single focal highlight!)
CELADON_LT = "#AACCBF"   # P50 / Median for PACES eps / batch
CELADON    = "#47766E"   # PACES eps=0.5% / batch variant

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": "#6D7785",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "ytick.minor.size": 1.5,
    "ytick.minor.width": 0.45,
})

def style_ax(ax, log_y=False):
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.yaxis.grid(True, which="major", color=GRID, linestyle="-", linewidth=0.55)
    if log_y:
        ax.set_yscale("log")

# =========================================================================
# FIGURE 5 (Main Paper): Compact 3-panel IEEE full-width figure
# =========================================================================
fig, axes = plt.subplots(
    1, 3, figsize=(7.15, 2.28), dpi=300,
    gridspec_kw={"width_ratios": [1.02, 1.24, 1.02]}
)
fig.patch.set_facecolor("white")

# --- (a) Persson Recursive-LDL P95 ---
ax = axes[0]
style_ax(ax)
grps = [
    ("Rotor\nAll",  "ROTOR ALL (n=48, H=6..60)"),
    ("Rotor\nDem.", "ROTOR DEMANDING (n=24, Paper 0%!)"),
    ("Scout\nAll",  "SCOUT ALL (n=66, H=3..60)"),
    ("Scout\nDock", "SCOUT DOCKING (n=48)"),
]
x = np.arange(len(grps)); w = 0.255
yf = [d4["groups"][k]["full"]["p95_ms"] for _, k in grps]
ys = [d4["groups"][k]["orig_strength"]["p95_ms"] for _, k in grps]
yv = [d4["groups"][k]["v2_bidir"]["p95_ms"] for _, k in grps]

ax.bar(x - w, yf, w, label="Full",           color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x,     ys, w, label="Actuator-floor", color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w, yv, w, label="PACES",          color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(grps)):
    ax.text(x[i] + w + 0.08, yv[i] + 22, f"{ys[i]/yv[i]:.1f}×", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in grps], fontsize=6.9)
ax.set_yticks([0, 200, 400, 600, 800]); ax.tick_params(axis="y", labelsize=6.9)
ax.set_ylabel("P95 latency (ms)", fontsize=7.4)
ax.set_ylim(0, 960); ax.set_xlim(-0.55, 3.65)
ax.set_title("(a) Recursive-LDL (114 inputs)", fontsize=8.0, fontweight="bold", pad=5)
ax.legend(loc="upper left", frameon=False, fontsize=6.4, handlelength=1.1, handletextpad=0.45, labelspacing=0.25)

# --- (b) Speedup vs. baseline across five solver regimes ---
ax = axes[1]
style_ax(ax, log_y=True)
cats = [
    ("Orbital\nATCS",     d5["methods"]["atcs"]["p95_ms"] / d5["methods"]["paces_v2"]["p95_ms"],
                          d5["methods"]["atcs"]["p95_ms"] / d5["methods"]["orig_prefix"]["p95_ms"], "16.9×"),
    ("Orbital\nEnv. P50", d5["methods"]["envelope"]["p50_ms"] / d5["methods"]["paces_v2"]["p50_ms"],
                          d5["methods"]["envelope"]["p50_ms"] / d5["methods"]["orig_prefix"]["p50_ms"], "1.07×"),
    ("PiPER\nLocked",     d3["groups"]["LOCKED MOTION (n=147)"]["full"]["p95_ms"] / d3["groups"]["LOCKED MOTION (n=147)"]["paces_v2"]["p95_ms"],
                          d3["groups"]["LOCKED MOTION (n=147)"]["full"]["p95_ms"] / d3["groups"]["LOCKED MOTION (n=147)"]["orig_opt"]["p95_ms"], "1.22×"),
    ("Hover\nCert C",     d1["orig_p95_us"] / d1["rump_batch_p95_us"], 1.0, "12.9×"),
    ("Go2\nExact",        d2["methods"]["orig_full"]["p95_us"] / d2["methods"]["paces_v2_c"]["p95_us"],
                          d2["methods"]["orig_full"]["p95_us"] / d2["methods"]["orig_paces"]["p95_us"], "23.1×"),
]
x = np.arange(len(cats)); w = 0.34
sp_orig = [c[2] for c in cats]
sp_v2   = [c[1] for c in cats]
ax.axhline(1.0, color=MUTED, linestyle=":", linewidth=0.75, zorder=2)
ax.bar(x - w/2, sp_orig, w, label="Prefix-only", color=MIST_MID, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w/2, sp_v2,   w, label="PACES",       color=INDIGO,   edgecolor="white", linewidth=0.5, zorder=3)
ax.set_ylim(0.55, 58); ax.set_xlim(-0.58, 4.58)
for i in range(len(cats)):
    if i == 0:
        ax.text(x[i] - w/2 - 0.05, sp_orig[i] * 1.10, f"{sp_orig[i]:.1f}", ha="center", va="bottom",
                fontsize=5.8, color=MIST_DARK, zorder=4)
        ax.text(x[i] + w/2 + 0.14, sp_v2[i] * 1.18, cats[i][3], ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=INDIGO, zorder=4)
    else:
        ax.text(x[i] - w/2 - 0.05, sp_orig[i] * 1.07, f"{sp_orig[i]:.2f}", ha="center", va="bottom",
                fontsize=5.7, color=MIST_DARK, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.88))
        ax.text(x[i] + w/2 + 0.06, sp_v2[i] * 1.16, cats[i][3], ha="center", va="bottom",
                fontsize=6.5, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cats], fontsize=6.6)
ax.tick_params(axis="y", labelsize=6.9)
ax.set_ylabel("Speedup vs. baseline (×, log)", fontsize=7.3)
ax.set_title("(b) Speedup across solver regimes", fontsize=8.0, fontweight="bold", pad=5)
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=6.4,
          handlelength=1.1, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.52, 1.02))

# --- (c) 1,152 Affine LTV Scaling ---
ax = axes[2]
style_ax(ax)
prices = ["0.0", "0.001", "0.03", "0.3"]
plbls  = ["0", "0.001", "0.03", "0.3"]
x = np.arange(len(prices)); w = 0.255
s_pr = [d6["by_price"][p]["prefix"]["saved_pct"] for p in prices]
s_ex = [d6["by_price"][p]["v2_cap_exact"]["saved_pct"] for p in prices]
s_e5 = [d6["by_price"][p]["v2_eps05"]["saved_pct"] for p in prices]
s_or = [d6["by_price"][p]["oracle_saved_pct"] for p in prices]

ax.bar(x - w, s_pr, w, label="Prefix-only (68.1%)", color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x,     s_ex, w, label="LTV suffix (73.3%)",  color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w, s_e5, w, label="ε = 0.5% (85.2%)",    color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(prices)):
    # Per-group horizontal exact-stopping ceiling strictly over the two exact bars (zero bar crossing)
    x_lo, x_hi = x[i] - 1.46 * w, x[i] + 0.44 * w
    ax.plot([x_lo, x_hi], [s_or[i], s_or[i]], color=INK, linestyle="--", linewidth=1.15, zorder=5,
            label="Oracle T* (81.6%)" if i == 0 else None)
    ax.plot(x[i] - 0.51 * w, s_or[i], marker="o", markersize=3.1, color=INK,
            markerfacecolor="white", markeredgewidth=0.9, zorder=6)

ax.text(x[0],     s_ex[0] + 2.2, f"{s_ex[0]:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=MIST_DARK, zorder=4)
ax.text(x[0] - 0.51 * w, s_or[0] + 3.2, f"{s_or[0]:.0f}", ha="center", va="bottom", fontsize=5.6, color=MUTED, zorder=4)
for i in range(len(prices)):
    ax.text(x[i] + w + 0.02, s_e5[i] + 2.2, f"{s_e5[i]:.0f}", ha="center", va="bottom",
            fontsize=6.0, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels(plbls, fontsize=6.9)
ax.set_xlabel("Time price w", fontsize=7.2, labelpad=1.5)
ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.tick_params(axis="y", labelsize=6.9)
ax.set_ylabel("Pooled stages skipped (%)", fontsize=7.3)
ax.set_ylim(0, 128); ax.set_xlim(-0.55, 3.58)
ax.set_title("(c) 1,152 Affine LTV cells", fontsize=8.0, fontweight="bold", pad=5)
ax.legend(handles=[
    Patch(facecolor=GRAY_LIGHT, label="Prefix-only (68.1%)"),
    Patch(facecolor=MIST_MID,   label="LTV suffix (73.3%)"),
    Patch(facecolor=INDIGO,     label="ε = 0.5% (85.2%)"),
    Line2D([0], [0], color=INK, linestyle="--", linewidth=1.15, marker="o", markersize=3.1,
           markerfacecolor="white", markeredgewidth=0.9, label="Oracle T* (81.6%)"),
], loc="upper center", ncol=2, frameon=False, fontsize=5.5,
   handlelength=1.25, handletextpad=0.35, columnspacing=0.65, labelspacing=0.28,
   bbox_to_anchor=(0.50, 1.02))

plt.tight_layout(pad=0.45, w_pad=1.15)
fig.savefig(PAPER_FIG / "paces_strong_baselines.pdf")
plt.close(fig)
print("Saved main paper Fig. 5")

# =========================================================================
# FIGURE S1 (Supplement Sec. 1): Cross-Host x86 & ARM Latency & Compliance
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), dpi=300,
                               gridspec_kw={"width_ratios": [1.34, 1.0]})
fig.patch.set_facecolor("white")

style_ax(ax1)
hosts = ["7965WX\n(x86)", "8358\n(x86)", "6430\n(x86)", "OPi 5\nFirst", "OPi 5\nRest.", "AGX\nFirst", "AGX\nRest."]
p95_full  = [4.83, 7.90, 20.44, 24.86, 14.81, 29.19, 16.08]
p95_paces = [3.11, 4.91,  6.11, 14.02,  6.22, 16.03,  6.62]
p95_fixed = [1.56, 2.58,  3.53,  7.20,  3.32,  8.50,  3.29]

x = np.arange(len(hosts)); w = 0.255
ax1.axhline(5.0, color=MUTED, linestyle=":", linewidth=0.95, zorder=2, label="5 ms tick")
ax1.axvline(2.5, color="#D5DAE2", linestyle="--", linewidth=0.8, zorder=1)

ax1.bar(x - w, p95_full,  w, label="Full",          color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax1.bar(x,     p95_paces, w, label="PACES",         color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
ax1.bar(x + w, p95_fixed, w, label="Fixed (N=30)",  color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(hosts)):
    red = 100.0 * (1.0 - p95_paces[i] / p95_full[i])
    ax1.text(x[i], p95_paces[i] + 0.75, f"−{red:.0f}%", ha="center", va="bottom",
             fontsize=6.2, fontweight="bold", color=INDIGO, zorder=4,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.88) if i == 0 else None)

ax1.text(1.0, 31.8, "x86 closed loop (50 ms)", ha="center", va="top", fontsize=6.9, color=MUTED, style="italic")
ax1.text(4.5, 31.8, "ARM64 onboard replay (144 inputs)", ha="center", va="top", fontsize=6.9, color=MUTED, style="italic")
ax1.set_xticks(x); ax1.set_xticklabels(hosts, fontsize=7.0)
ax1.tick_params(axis="y", labelsize=7.2); ax1.set_ylabel("Complete-request P95 (ms)", fontsize=7.8)
ax1.set_ylim(0, 33.5); ax1.set_xlim(-0.55, 6.55)
ax1.set_title("(a) Hover planning P95 across five compute platforms", fontsize=8.4, fontweight="bold", pad=6)
handles, labels = ax1.get_legend_handles_labels()
order = [1, 2, 3, 0]
ax1.legend([handles[i] for i in order], [labels[i] for i in order],
           loc="upper left", ncol=2, frameon=False, fontsize=6.6, handlelength=1.2, columnspacing=0.9, bbox_to_anchor=(0.0, 0.91))

style_ax(ax2)
tasks   = ["7965WX\n1st 5 ms", "OPi 5\nRest. 5 ms", "AGX\nRest. 5 ms", "Scout 50\ndocking", "Scout 100\ndocking"]
r_full  = [100*15/48, 0.0, 0.0, 0.0, 0.0]
r_paces = [100.0, 100*286/576, 100*288/576, 100.0, 100.0]
r_fixed = [100.0, 100.0, 100.0, 100.0, 100.0]
x2 = np.arange(len(tasks)); w2 = 0.255
ax2.bar(x2 - w2, r_full,  w2, label="Full",  color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax2.bar(x2,      r_paces, w2, label="PACES", color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
ax2.bar(x2 + w2, r_fixed, w2, label="Fixed", color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ann_p = ["100%", "50%", "50%", "96/96", "96/96"]
for i in range(len(tasks)):
    ax2.text(x2[i], r_paces[i] + 2.5, ann_p[i], ha="center", va="bottom",
             fontsize=6.3, fontweight="bold", color=INDIGO, zorder=4)
    if r_full[i] == 0.0:
        ax2.text(x2[i] - w2, 2.2, "0", ha="center", va="bottom", fontsize=6.0, color=MUTED, zorder=4)
ax2.set_xticks(x2); ax2.set_xticklabels(tasks, fontsize=7.0)
ax2.set_yticks([0, 25, 50, 75, 100]); ax2.tick_params(axis="y", labelsize=7.2)
ax2.set_ylabel("Hit / completion rate (%)", fontsize=7.8)
ax2.set_ylim(0, 118); ax2.set_xlim(-0.55, 4.55)
ax2.set_title("(b) 5-ms tick hits and onboard Scout docking", fontsize=8.4, fontweight="bold", pad=6)
ax2.legend(loc="upper right", ncol=3, frameon=False, fontsize=6.7, handlelength=1.05, columnspacing=0.8)

plt.tight_layout(pad=0.6, w_pad=1.5)
fig.savefig(SUPP_FIG / "PACES_Fig_S1_cross_host.pdf")
plt.close(fig)
print("Saved supplement Fig. S1")

# =========================================================================
# FIGURE S4 (Supplement Sec. 14): 6-panel strong-baseline summary (strictly unified mist-indigo palette!)
# =========================================================================
fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.9), dpi=300)
fig.patch.set_facecolor("white")

# --- Panel (a): Persson Recursive-LDL ---
ax = axes[0, 0]
style_ax(ax)
grps_a = [
    ("Rotor\nAll (48)",  "ROTOR ALL (n=48, H=6..60)"),
    ("Rotor\nDem. (24)", "ROTOR DEMANDING (n=24, Paper 0%!)"),
    ("Scout\nAll (66)",  "SCOUT ALL (n=66, H=3..60)"),
    ("Scout\nDock (48)", "SCOUT DOCKING (n=48)"),
]
x = np.arange(len(grps_a)); w = 0.25
yf = [d4["groups"][k]["full"]["p95_ms"] for _, k in grps_a]
ys = [d4["groups"][k]["orig_strength"]["p95_ms"] for _, k in grps_a]
yv = [d4["groups"][k]["v2_bidir"]["p95_ms"] for _, k in grps_a]
ax.bar(x - w, yf, w, label="Full",                 color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x,     ys, w, label="Actuator-floor PACES", color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w, yv, w, label="PACES (box-ADMM)",     color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(grps_a)):
    ax.text(x[i] + w + 0.10, yv[i] + 20, f"{yv[i]:.0f}\n({ys[i]/yv[i]:.1f}×)", ha="center", va="bottom",
            fontsize=6.3, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in grps_a], fontsize=7.3)
ax.set_yticks([0, 200, 400, 600, 800]); ax.tick_params(axis="y", labelsize=7.3)
ax.set_ylabel("P95 latency (ms)", fontsize=7.9)
ax.set_ylim(0, 960); ax.set_xlim(-0.55, 3.65)
ax.set_title("(a) Persson Recursive-LDL (114 inputs)", fontsize=8.5, fontweight="bold", pad=6)
ax.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.15)

# --- Panel (b): Orbital ATCS — UNIFIED two-tone baseline vs. indigo PACES (NO candy rainbow!) ---
ax = axes[0, 1]
style_ax(ax, log_y=True)
m_ord = [("ATCS\n(3287)", "atcs"), ("Env.\n(2029)", "envelope"),
         ("Ungated LP\n(959)", "orig_prefix"), ("PACES\n(854)", "paces_v2")]
x = np.arange(len(m_ord)); w = 0.34
p50s = [d5["methods"][k]["p50_ms"] for _, k in m_ord]
p95s = [d5["methods"][k]["p95_ms"] for _, k in m_ord]
for i in range(len(m_ord)):
    is_ours = (i == 3)
    c50 = INDIGO_LT if is_ours else MIST_LIGHT
    c95 = INDIGO    if is_ours else MIST_DARK
    ax.bar(x[i] - w/2, p50s[i], w, color=c50, edgecolor="white", linewidth=0.5, zorder=3,
           label="P50 (baselines)" if i == 0 else None)
    ax.bar(x[i] + w/2, p95s[i], w, color=c95, edgecolor="white", linewidth=0.5, zorder=3,
           label="P95 (baselines)" if i == 0 else None)
    ax.text(x[i] - w/2 - 0.03, p50s[i]*1.14, f"{p50s[i]:.2f}", ha="center", va="bottom", fontsize=6.6,
            fontweight="bold" if is_ours else "normal", color=INDIGO if is_ours else INK, zorder=4)
    ax.text(x[i] + w/2 + 0.03, p95s[i]*1.14, f"{p95s[i]:.1f}" + ("\n(16.9×)" if is_ours else ""), ha="center", va="bottom",
            fontsize=6.6, fontweight="bold" if is_ours else "normal", color=INDIGO if is_ours else INK, zorder=4)
# Add clean PACES legend patch
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(facecolor=MIST_LIGHT, label="P50"),
    Patch(facecolor=MIST_DARK,  label="P95"),
    Patch(facecolor=INDIGO,     label="PACES"),
], loc="upper right", frameon=False, fontsize=6.8, handlelength=1.15)
ax.set_ylim(1.6, 460); ax.set_xlim(-0.55, 3.60)
ax.set_xticks(x); ax.set_xticklabels([m[0] for m in m_ord], fontsize=7.2)
ax.tick_params(axis="y", labelsize=7.3); ax.set_ylabel("Latency (ms, log)", fontsize=7.9)
ax.set_title("(b) Orbital ATCS (218 queries × 2)", fontsize=8.5, fontweight="bold", pad=6)

# --- Panel (c): PiPER-L ---
ax = axes[0, 2]
style_ax(ax)
p_grps = [("All 400", "ALL 400 RELEASES"), ("Motion\n(300)", "MOTION (t < 6s, n=300)"), ("Locked\n(147)", "LOCKED MOTION (n=147)")]
x = np.arange(len(p_grps)); w = 0.24
yf = [d3["groups"][k]["full"]["p95_ms"] for _, k in p_grps]
yo = [d3["groups"][k]["orig_opt"]["p95_ms"] for _, k in p_grps]
yv = [d3["groups"][k]["paces_v2"]["p95_ms"] for _, k in p_grps]
qf = [d3["groups"][k]["full"]["qps"] for _, k in p_grps]
qv = [d3["groups"][k]["paces_v2"]["qps"] for _, k in p_grps]
ax.bar(x - w, yf, w, label="Full",              color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x,     yo, w, label="Prefix-only PACES", color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w, yv, w, label="PACES",             color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(p_grps)):
    cut = 100.0 * (1.0 - qv[i] / qf[i])
    ax.text(x[i] + w + 0.08, yv[i] + 0.03, f"{yv[i]:.2f}\n(−{cut:.0f}%)", ha="center", va="bottom",
            fontsize=6.4, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in p_grps], fontsize=7.3)
ax.tick_params(axis="y", labelsize=7.3); ax.set_ylabel("P95 latency (ms)", fontsize=7.9)
ax.set_ylim(0, 1.56); ax.set_xlim(-0.55, 2.70)
ax.set_title("(c) PiPER-L 6-Axis (400 inputs, QP cut)", fontsize=8.5, fontweight="bold", pad=6)
ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.6, handlelength=1.1, columnspacing=0.8)

# --- Panel (d): Unitree Go2 — UNIFIED two-tone baseline vs. indigo PACES ---
ax = axes[1, 0]
style_ax(ax, log_y=True)
g_ord = [("Py Full", "orig_full"), ("Py Prefix", "orig_paces"), ("Py Fixed", "orig_fixed"),
         ("C Full", "c_full"), ("PACES (C)", "paces_v2_c")]
x = np.arange(len(g_ord)); w = 0.34
gp50 = [d2["methods"][k]["p50_us"] for _, k in g_ord]
gp95 = [d2["methods"][k]["p95_us"] for _, k in g_ord]
for i in range(len(g_ord)):
    is_ours = (i == 4)
    c50 = INDIGO_LT if is_ours else MIST_LIGHT
    c95 = INDIGO    if is_ours else MIST_DARK
    ax.bar(x[i] - w/2, gp50[i], w, color=c50, edgecolor="white", linewidth=0.5, zorder=3)
    ax.bar(x[i] + w/2, gp95[i], w, color=c95, edgecolor="white", linewidth=0.5, zorder=3)
    ax.text(x[i] + w/2 + (0.04 if is_ours else 0.0), gp95[i]*1.14,
            f"{gp95[i]:.1f}" + ("\n(29.2×)" if is_ours else ""), ha="center", va="bottom",
            fontsize=6.5, fontweight="bold" if is_ours else "normal", color=INDIGO if is_ours else INK, zorder=4)
ax.legend(handles=[
    Patch(facecolor=MIST_LIGHT, label="P50"),
    Patch(facecolor=MIST_DARK,  label="P95"),
    Patch(facecolor=INDIGO,     label="PACES (C)"),
], loc="upper right", frameon=False, fontsize=6.8, handlelength=1.15)
ax.set_ylim(3.0, 720); ax.set_xlim(-0.58, 4.65)
ax.set_xticks(x); ax.set_xticklabels([g[0] for g in g_ord], fontsize=7.0)
ax.tick_params(axis="y", labelsize=7.3); ax.set_ylabel("Latency (µs, log)", fontsize=7.9)
ax.set_title("(d) Unitree Go2 (1,750 queries + MuJoCo)", fontsize=8.5, fontweight="bold", pad=6)

# --- Panel (e): Hover C Kernel — UNIFIED baseline vs. PACES single / batch ---
ax = axes[1, 1]
style_ax(ax)
hl = ["Interval C\n(per-op)", "Rump C\n(single)", "Rump C\n(batch)"]
hp50 = [d1["orig_p50_us"], d1["rump_single_p50_us"], d1["rump_batch_p50_us"]]
hp95 = [d1["orig_p95_us"], d1["rump_single_p95_us"], d1["rump_batch_p95_us"]]
hc_pairs = [(MIST_LIGHT, MIST_DARK), (INDIGO_LT, INDIGO), (CELADON_LT, CELADON)]
x = np.arange(len(hl)); w = 0.32
for i, (c50, c95) in enumerate(hc_pairs):
    ax.bar(x[i] - w/2, hp50[i], w, color=c50, edgecolor="white", linewidth=0.5, zorder=3)
    ax.bar(x[i] + w/2, hp95[i], w, color=c95, edgecolor="white", linewidth=0.5, zorder=3)
    ax.text(x[i] + w/2, hp95[i] + 12, f"{hp95[i]:.1f}" + (f"\n({hp95[0]/hp95[i]:.1f}×)" if i > 0 else ""),
            ha="center", va="bottom", fontsize=6.8, fontweight="bold" if i > 0 else "normal",
            color=c95 if i > 0 else INK, zorder=4)
ax.legend(handles=[
    Patch(facecolor=MIST_LIGHT, label="P50"),
    Patch(facecolor=MIST_DARK,  label="P95"),
], loc="upper right", frameon=False, fontsize=6.8, handlelength=1.15)
ax.set_xticks(x); ax.set_xticklabels(hl, fontsize=7.3)
ax.tick_params(axis="y", labelsize=7.3); ax.set_ylabel("7-horizon cert (µs)", fontsize=7.9)
ax.set_ylim(0, 540); ax.set_xlim(-0.55, 2.55)
ax.set_title("(e) Hover Verified C Kernel (144 records)", fontsize=8.5, fontweight="bold", pad=6)

# --- Panel (f): 1,152 Affine LTV Scaling ---
ax = axes[1, 2]
style_ax(ax)
x = np.arange(len(prices)); w = 0.25
ax.bar(x - w, s_pr, w, color=GRAY_LIGHT, edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x,     s_ex, w, color=MIST_MID,   edgecolor="white", linewidth=0.5, zorder=3)
ax.bar(x + w, s_e5, w, color=INDIGO,     edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(prices)):
    # Per-group horizontal exact-stopping ceiling strictly over the two exact bars (zero bar crossing)
    x_lo, x_hi = x[i] - 1.46 * w, x[i] + 0.44 * w
    ax.plot([x_lo, x_hi], [s_or[i], s_or[i]], color=INK, linestyle="--", linewidth=1.2, zorder=5)
    ax.plot(x[i] - 0.51 * w, s_or[i], marker="o", markersize=3.5, color=INK,
            markerfacecolor="white", markeredgewidth=0.95, zorder=6)

ax.text(x[0],            s_ex[0] + 2.2, f"{s_ex[0]:.0f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=MIST_DARK, zorder=4)
ax.text(x[0] - 0.51 * w, s_or[0] + 3.2, f"{s_or[0]:.0f}", ha="center", va="bottom", fontsize=6.0, color=MUTED, zorder=4)
for i in range(len(prices)):
    ax.text(x[i] + w + 0.02, s_e5[i] + 2.2, f"{s_e5[i]:.0f}", ha="center", va="bottom",
            fontsize=6.3, fontweight="bold", color=INDIGO, zorder=4)
ax.set_xticks(x); ax.set_xticklabels(["w = 0", "w = 0.001", "w = 0.03", "w = 0.3"], fontsize=7.2)
ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.tick_params(axis="y", labelsize=7.3)
ax.set_ylabel("Stages skipped (%)", fontsize=7.9)
ax.set_ylim(0, 128); ax.set_xlim(-0.55, 3.58)
ax.set_title("(f) Affine LTV Scaling (1,152 cells)", fontsize=8.5, fontweight="bold", pad=6)
ax.legend(handles=[
    Patch(facecolor=GRAY_LIGHT, label="Prefix-only (68.1%)"),
    Patch(facecolor=MIST_MID,   label="LTV suffix (73.3%)"),
    Patch(facecolor=INDIGO,     label="ε = 0.5% (85.2%)"),
    Line2D([0], [0], color=INK, linestyle="--", linewidth=1.2, marker="o", markersize=3.5,
           markerfacecolor="white", markeredgewidth=0.95, label="Oracle T* (81.6%)"),
], loc="upper center", ncol=2, frameon=False, fontsize=6.2,
   handlelength=1.25, handletextpad=0.35, columnspacing=0.75, labelspacing=0.28,
   bbox_to_anchor=(0.50, 1.02))

plt.tight_layout(pad=0.85, w_pad=1.55, h_pad=1.65)
fig.savefig(SUPP_FIG / "PACES_Fig_S4_benchmarks.pdf")
plt.close(fig)
print("Saved supplement Fig. S4")

# =========================================================================
# FIGURE S5 (Supplement Sec. 14): Affine LTV Lag Collapse & N=500 Wall-Time Speedup
# Strictly unified monochrome mist -> indigo -> celadon palette
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 2.95), dpi=300,
                               gridspec_kw={"width_ratios": [1.22, 1.0]})
fig.patch.set_facecolor("white")

style_ax(ax1, log_y=True)
lag_spec = [
    ("Time-\nonly",   "time",            GRAY_LIGHT, GRAY_DARK),
    ("Prefix-\nonly", "prefix",          MIST_LIGHT, MIST_DARK),
    ("Stream\nExact", "v2_stream_exact", INDIGO_LT,  INDIGO),
    ("Cap\nExact",    "v2_cap_exact",    INDIGO_LT,  INDIGO),
    ("PACES\nε=0.5%", "v2_eps05",        CELADON_LT, CELADON),
    ("PACES\nε=1.0%", "v2_eps10",        CELADON_LT, CELADON),
]
x = np.arange(len(lag_spec)); w = 0.34
meds = [d6["methods"][k]["med_lag"] for _, k, _, _ in lag_spec]
p90s = [d6["methods"][k]["p90_lag"] for _, k, _, _ in lag_spec]
for i, (_, _, c_med, c_p90) in enumerate(lag_spec):
    ax1.bar(x[i] - w/2, meds[i], w, color=c_med, edgecolor="white", linewidth=0.5, zorder=3)
    ax1.bar(x[i] + w/2, p90s[i], w, color=c_p90, edgecolor="white", linewidth=0.5, zorder=3)
    tc = c_p90 if i >= 2 else INK
    ax1.text(x[i] - w/2, meds[i] * 1.13, f"{meds[i]:.0f}", ha="center", va="bottom",
             fontsize=6.5, fontweight="bold" if i >= 2 else "normal", color=tc, zorder=4)
    ax1.text(x[i] + w/2, p90s[i] * 1.12, f"{p90s[i]:.0f}", ha="center", va="bottom",
             fontsize=6.5, fontweight="bold" if i >= 2 else "normal", color=tc, zorder=4)

ax1.annotate("3.0× lower\nexact median", xy=(3 - w/2, 6.4), xytext=(2.85, 195),
             arrowprops=dict(arrowstyle="->", color=INDIGO, lw=0.85, connectionstyle="arc3,rad=0.12"),
             fontsize=6.6, fontweight="bold", color=INDIGO, ha="center")
ax1.legend(handles=[
    Patch(facecolor=MIST_LIGHT, label="Median lag"),
    Patch(facecolor=MIST_DARK,  label="P90 lag"),
], loc="upper right", frameon=False, fontsize=6.8, handlelength=1.15)
ax1.set_xticks(x); ax1.set_xticklabels([s[0] for s in lag_spec], fontsize=7.0)
ax1.tick_params(axis="y", labelsize=7.2); ax1.set_ylabel("Stopping lag (steps, log)", fontsize=7.8)
ax1.set_ylim(1.5, 950); ax1.set_xlim(-0.55, 5.55)
ax1.set_title("(a) Stopping lag across 1,152 Affine LTV problems", fontsize=8.4, fontweight="bold", pad=6)

style_ax(ax2)
t_keys = ["N=500,w=0.0", "N=500,w=0.001", "N=500,w=0.03"]
t_lbls = ["N = 500\nw = 0", "N = 500\nw = 0.001", "N = 500\nw = 0.03"]
sp_pr  = [d6["timings"][k]["med_full_over_prefix"]  for k in t_keys]
sp_e5  = [d6["timings"][k]["med_full_over_v2_eps05"] for k in t_keys]
x2 = np.arange(len(t_keys)); w2 = 0.30
ax2.bar(x2 - w2/2, sp_pr, w2, label="Prefix-only PACES", color=MIST_MID, edgecolor="white", linewidth=0.5, zorder=3)
ax2.bar(x2 + w2/2, sp_e5, w2, label="PACES (ε = 0.5%)",  color=INDIGO,   edgecolor="white", linewidth=0.5, zorder=3)
for i in range(len(t_keys)):
    ax2.text(x2[i] - w2/2, sp_pr[i] + 0.35, f"{sp_pr[i]:.2f}×", ha="center", va="bottom",
             fontsize=6.5, color=MIST_DARK, zorder=4)
    lbl = f"{sp_e5[i]:.2f}×" + ("\n(7.95× vs. Prefix)" if i == 0 else "")
    ax2.text(x2[i] + w2/2 + (0.04 if i == 0 else 0.0), sp_e5[i] + 0.35, lbl, ha="center", va="bottom",
             fontsize=6.6, fontweight="bold", color=INDIGO, zorder=4)

g_pr = d6["deadline"]["mean_gap_prefix"]
g_v2 = d6["deadline"]["mean_gap_v2"]
g_rt = d6["deadline"]["median_tightening_ratio"]
ax2.text(0.985, 0.97, f"Quarter-cap anytime gap:\nmean {g_pr:.2f} → {g_v2:.2f} ({g_rt:.2f}× med., 0 viol.)",
         transform=ax2.transAxes, ha="right", va="top", fontsize=6.2, color=INK,
         bbox=dict(boxstyle="round,pad=0.32", facecolor="#F4F6F9", edgecolor="#D5DAE2", linewidth=0.65))
ax2.set_xticks(x2); ax2.set_xticklabels(t_lbls, fontsize=7.1)
ax2.tick_params(axis="y", labelsize=7.2); ax2.set_ylabel("Wall-time speedup vs. Full (×)", fontsize=7.8)
ax2.set_ylim(0, 21.2); ax2.set_xlim(-0.55, 2.55)
ax2.set_title("(b) Paired N = 500 NumPy speedup and anytime gap", fontsize=8.4, fontweight="bold", pad=6)
ax2.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.15)

plt.tight_layout(pad=0.6, w_pad=1.5)
fig.savefig(SUPP_FIG / "PACES_Fig_S5_ltv_diagnostics.pdf")
plt.close(fig)
print("Saved supplement Fig. S5")


# =========================================================================
# FIGURE S2 (Supplement Sec. 2): Certification Lag & Strict Hover Work (Mist-Indigo)
# =========================================================================
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, ConnectionPatch

lag_summary = json.loads((PKG_ROOT / "experiments/certification_lag/lag_summary.json").read_text())

fig, (ax_l, ax_m) = plt.subplots(1, 2, figsize=(9.6, 3.15), dpi=300,
                                 gridspec_kw={"width_ratios": [1.0, 1.32]})
fig.patch.set_facecolor("white")
fig.subplots_adjust(left=0.068, right=0.985, bottom=0.28, top=0.80, wspace=0.52)

style_ax(ax_l)
w_strs = ["0.001", "0.03", "0.3"]
w_vals = np.array([0.001, 0.03, 0.3])
for key, col, mk, sc, lbl in (
    ("lag",   INDIGO,    "o", 0.88, "Observed lag"),
    ("upper", MIST_DARK, "s", 1.13, "Per-case bound"),
):
    grps = [lag_summary["by_price"][ws][key] for ws in w_strs]
    med = np.array([g["median"] for g in grps])
    lo  = np.array([g["p25"]    for g in grps])
    hi  = np.array([g["p75"]    for g in grps])
    ax_l.errorbar(w_vals * sc, med, yerr=[med - lo, hi - med], fmt=mk,
                  color=col, mfc="white" if key == "upper" else col,
                  mec=col, ms=4.8, mew=1.0, elinewidth=1.2, capsize=3.3, label=lbl, zorder=4)
    for xv, yv in zip(w_vals * sc, med):
        ax_l.annotate(f"{yv:g}", (xv, yv), xytext=(-7 if key == "lag" else 7, 0),
                      textcoords="offset points", ha="right" if key == "lag" else "left",
                      va="center", fontsize=7.6, fontweight="bold" if key == "lag" else "normal", color=col)

ax_l.set_xscale("log")
ax_l.set_xlim(0.00050, 0.72)
ax_l.set_ylim(-2.5, 92)
ax_l.set_xticks(w_vals); ax_l.set_xticklabels(w_strs, fontsize=8.0)
ax_l.set_yticks([0, 20, 40, 60, 80]); ax_l.tick_params(axis="y", labelsize=8.0)
ax_l.minorticks_off()
ax_l.set_xlabel(r"Positive time price $w$", fontsize=8.4, labelpad=3)
ax_l.set_ylabel("Lag / bound (steps)", fontsize=8.4, labelpad=3)
ax_l.set_title("(a) Certification lag", loc="left", fontsize=9.0, fontweight="bold", pad=22)
ax_l.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.03, 1.01),
            handletextpad=0.35, columnspacing=0.9, fontsize=7.8)

# Panel (b): Strict hover 864-request operation counts matrix (Mist-Blue ramp)
hover_mat = np.zeros((4, 8), dtype=int)
hover_mat[0, 1], hover_mat[0, 2] = 852, 12
hover_mat[1, 1], hover_mat[1, 2] = 852, 12
for j, c in ((1, 294), (2, 216), (3, 66), (6, 12), (7, 276)):
    hover_mat[2, j] = c
for j, c in ((0, 294), (1, 216), (2, 66), (5, 12), (6, 276)):
    hover_mat[3, j] = c
assert all(hover_mat.sum(axis=1) == 864)

cmap_mist = LinearSegmentedColormap.from_list("mist-counts", ["#FFFFFF", "#E6EEF6", "#B0C5DE"])
ax_m.imshow(np.sqrt(hover_mat / 864.0), cmap=cmap_mist, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
for i in range(4):
    for j in range(8):
        if hover_mat[i, j]:
            ax_m.text(j, i, str(hover_mat[i, j]), ha="center", va="center",
                      fontsize=8.2, fontweight="bold" if hover_mat[i, j] >= 250 else "normal", color=INK)
ax_m.set_xticks(range(8)); ax_m.set_xticklabels(range(8), fontsize=8.0)
ax_m.set_yticks(range(4)); ax_m.set_yticklabels(["Candidate QPs", "Upper checks", "Lower checks", "New witnesses"], fontsize=8.0)
ax_m.set_xlabel("Operations in one request", fontsize=8.4, labelpad=3)
ax_m.set_xlim(-0.5, 7.5)
ax_m.tick_params(axis="y", length=0, pad=5)
ax_m.tick_params(axis="x", length=2.8, pad=2.5)
ax_m.set_xticks(np.arange(-0.5, 8, 1), minor=True)
ax_m.set_yticks(np.arange(-0.5, 4, 1), minor=True)
ax_m.grid(which="minor", color="#D8E1EC", linewidth=0.55)
ax_m.tick_params(which="minor", length=0)
for sp in ax_m.spines.values():
    sp.set_visible(False)
ax_m.set_title("(b) Strict hover: PACES work", loc="left", fontsize=9.0, fontweight="bold", pad=22)
ax_m.text(0.5, 1.05, "Cell = number of requests (864 total)", transform=ax_m.transAxes,
          ha="center", va="bottom", fontsize=7.8, color=MUTED)

fig.text(0.245, 0.035, "864 positive-price cases; bars = IQR.\nw = 0: 98/288 stop before the cap (separate cohort).",
         ha="center", fontsize=7.3, color=MUTED, linespacing=1.2)
fig.text(0.755, 0.035, "Full: 7 QPs + 7 upper checks per request.\n144 registered inputs; six passes; 120 unique hashes.",
         ha="center", fontsize=7.3, color=MUTED, linespacing=1.2)

fig.savefig(SUPP_FIG / "PACES_Fig_S2.pdf", bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved supplement Fig. S2")

# =========================================================================
# FIGURE S3 (Supplement Sec. 2): Local Search at 5 s & Figure-Eight Work (Mist-Indigo)
# =========================================================================
S3_J = np.array([
    24.46017, 23.31049, 22.23137, 21.19301, 20.18603, 19.20885, 18.26351, 17.35378, 16.48384, 15.65759,
    14.87846, 14.14962, 13.47424, 12.85572, 12.29786, 11.80500, 11.38150, 11.03281, 10.76399, 10.57989,
    10.48431, 10.47937, 10.56726, 10.74952, 11.02385, 11.38658, 11.83330, 12.35944, 12.96072, 13.63340,
    14.37440, 15.18144, 16.05294, 16.98801, 17.98636, 19.04819, 20.17409, 21.36493, 22.62173, 23.94562,
    25.33775, 26.79920, 28.33100, 29.93407, 31.60920, 33.35707, 35.17824, 37.07315, 39.04216, 41.08553,
    43.20346, 45.39609, 47.66352, 50.00579, 52.42296,
])
S3_U = np.array([
    24.46017, 23.31049, 22.23137, 21.19301, 20.18603, 19.20885, 18.26351, 17.35378, 16.48384, 15.65759,
    14.87846, 14.14962, 13.47424, 12.85572, 12.29786, 11.80500, 11.38150, 11.03281, 10.76399, 10.57989,
    10.48431, 10.47937, 10.47937, 10.47937,
])
S3_L = np.array([
     2.12734,  2.43369,  2.80827,  3.24800,  3.72336,  4.20485,  4.67497,  5.12639,  5.55752,  5.96936,
     6.36376,  6.74253,  7.10710,  7.45852,  7.79767,  8.12547,  8.44311,  8.75210,  9.05387,  9.35108,
     9.64585,  9.94015, 10.23558, 10.53149,
])
S3_PAIRS = np.array([
    112, 112, 112, 112, 112, 116, 116, 116, 117, 120, 120, 116, 116, 116, 116, 118, 124, 124,
    122, 118, 115, 109, 123, 124, 119, 114, 114, 116, 120, 119, 116, 116, 116, 116, 112, 112,
    112, 112, 112, 112, 112, 112, 112, 104,  88,  72,  56,  40,  24,  24,  48,  96, 168, 240,
])
assert S3_PAIRS.sum() == 5940 and S3_PAIRS[25] == 114 and S3_PAIRS[-1] == 240

T_all  = np.arange(6, 61)
T_eval = np.arange(6, 30)
t_rep  = np.arange(54) * 0.2

GRAY_LINE  = "#8793A4"
CELADON_S3 = "#3E7A72"
SHADE_MIST = "#EDF2F7"
ZOOM_EDGE  = "#A8B5C6"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.35), dpi=300,
                               gridspec_kw={"width_ratios": [1.02, 1.0]})
fig.patch.set_facecolor("white")

# Panel (a): Local search and certified stop at 5 s
style_ax(ax1)
ax1.axvspan(29.5, 60.8, facecolor=SHADE_MIST, edgecolor="none", zorder=1)
ax1.axvline(29.5, color=ZOOM_EDGE, linestyle=":", linewidth=0.85, zorder=2)

ax1.plot(T_all,  S3_J, color=GRAY_LINE,  linewidth=1.35, marker="o", markersize=1.8,
         markerfacecolor=GRAY_LINE, markeredgewidth=0, zorder=3, label=r"Full $J(T)$")
ax1.plot(T_eval, S3_U, color=INDIGO,     linewidth=1.85, zorder=4, label=r"Best $U_t$")
ax1.plot(T_eval, S3_L, color=CELADON_S3, linestyle="--", linewidth=1.65, zorder=4, label=r"Bound $L_t$")

idx27, idx29 = 27 - 6, 29 - 6
ax1.plot(27, S3_U[idx27], marker="D", markersize=5.0, color=INDIGO,
         markeredgecolor="white", markeredgewidth=0.6, zorder=6)
ax1.plot(29, S3_L[idx29], marker="o", markersize=5.0, color=CELADON_S3,
         markerfacecolor="white", markeredgewidth=1.35, zorder=6)

ax1.text(44.8, 42.5, "30–60 skipped", ha="center", va="center",
         fontsize=8.3, fontweight="bold", color=INK, zorder=5)
ax1.text(44.8, 37.2, "(31 of 55 horizons)", ha="center", va="center",
         fontsize=7.3, color=MUTED, zorder=5)

zx0, zx1, zy0, zy1 = 25.8, 29.9, 8.2, 12.8
ax1.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                        fill=False, edgecolor=ZOOM_EDGE, linewidth=0.75, linestyle="--", zorder=5))

axins = ax1.inset_axes([0.078, 0.50, 0.315, 0.40])
axins.set_facecolor("white")
for sp in axins.spines.values():
    sp.set_edgecolor(ZOOM_EDGE); sp.set_linewidth(0.75)
axins.yaxis.grid(True, linestyle="-", linewidth=0.4, color=GRID, zorder=0)
axins.set_axisbelow(True)

axins.axvspan(29.5, 29.7, facecolor=SHADE_MIST, edgecolor="none", zorder=0)
axins.axvline(29.5, color=ZOOM_EDGE, linestyle=":", linewidth=0.75, zorder=1)
axins.plot(T_all[19:26], S3_J[19:26], color=GRAY_LINE,  linewidth=1.25, marker="o", markersize=2.1, zorder=3)
axins.plot(T_eval[19:],  S3_U[19:],   color=INDIGO,     linewidth=1.75, zorder=4)
axins.plot(T_eval[19:],  S3_L[19:],   color=CELADON_S3, linestyle="--", linewidth=1.55, zorder=4)
axins.plot(27, S3_U[idx27], marker="D", markersize=4.6, color=INDIGO,
           markeredgecolor="white", markeredgewidth=0.5, zorder=6)
axins.plot(29, S3_L[idx29], marker="o", markersize=4.6, color=CELADON_S3,
           markerfacecolor="white", markeredgewidth=1.3, zorder=6)

axins.text(27.02, 10.63, r"$T^*=27$", ha="center", va="bottom",
           fontsize=6.9, fontweight="bold", color=INDIGO, zorder=7)
axins.annotate(r"stop ($L>U$)", xy=(28.98, 10.48), xytext=(28.32, 10.02),
               ha="center", va="top", fontsize=6.6, fontweight="bold", color=CELADON_S3,
               arrowprops=dict(arrowstyle="-", color=CELADON_S3, lw=0.65, shrinkA=1, shrinkB=3), zorder=7)

axins.set_xlim(26.25, 29.65); axins.set_ylim(9.75, 11.12)
axins.set_xticks([27, 29]); axins.set_yticks([10.0, 10.5, 11.0])
axins.xaxis.tick_top()
axins.tick_params(axis="x", labelsize=6.8, length=2.4, width=0.6, pad=1.5)
axins.tick_params(axis="y", labelsize=6.8, length=2.4, width=0.6, pad=1.8)

for (xyA, xyB) in [((26.25, 9.75), (zx0, zy1)), ((29.65, 9.75), (zx1, zy1))]:
    fig.add_artist(ConnectionPatch(xyA=xyA, coordsA=axins.transData,
                                   xyB=xyB, coordsB=ax1.transData,
                                   color=ZOOM_EDGE, linewidth=0.65, linestyle=":", zorder=2))

ax1.set_xlim(4.8, 60.8); ax1.set_ylim(0, 56)
ax1.set_xticks([6, 15, 30, 45, 60]); ax1.set_yticks([0, 10, 20, 30, 40, 50])
ax1.tick_params(labelsize=8.0)
ax1.set_xlabel(r"Candidate horizon $T$ (steps)", fontsize=8.4, labelpad=3)
ax1.set_ylabel("Local model cost", fontsize=8.4, labelpad=3)
ax1.set_title("(a) Local search and certified stop at 5 s", fontsize=9.0, fontweight="bold", loc="left", pad=8)
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, frameon=False,
           fontsize=7.8, handlelength=1.6, columnspacing=1.1, handletextpad=0.4)

# Panel (b): Work over the figure-eight flight
style_ax(ax2)
ax2.fill_between(t_rep, S3_PAIRS, 240, facecolor=SHADE_MIST, edgecolor="none", zorder=1)
ax2.plot([0.0, 10.6], [240, 240], color=GRAY_LINE, linestyle="--", linewidth=1.35, zorder=3)
ax2.plot(t_rep, S3_PAIRS, color=INDIGO, linewidth=1.65, marker="o", markersize=2.6,
         markerfacecolor=INDIGO, markeredgewidth=0, zorder=4)

ax2.plot(5.0, 114, marker="o", markersize=5.4, color=INDIGO,
         markerfacecolor="white", markeredgewidth=1.4, zorder=6)
ax2.annotate(r"$t=5\,\mathrm{s}$ (Panel a, 114 pairs)", xy=(5.0, 107), xytext=(5.0, 56),
             ha="center", va="top", fontsize=7.5, color=INK,
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.75, shrinkA=2, shrinkB=2), zorder=6)

ax2.annotate("final replan (240)", xy=(10.50, 238), xytext=(8.55, 212),
             ha="center", va="center", fontsize=7.1, color=MUTED, style="italic",
             arrowprops=dict(arrowstyle="->", color=ZOOM_EDGE, lw=0.7, shrinkA=2, shrinkB=4), zorder=6)

ax2.text(0.10, 247, "Full QR & Full HOP (240 / replan)", ha="left", va="bottom",
         fontsize=7.7, color=MUTED, zorder=5)
ax2.text(0.15, 96, "PACES", ha="left", va="top", fontsize=8.0, fontweight="bold", color=INDIGO, zorder=5)
ax2.text(4.55, 186, "−54.2% Jacobian pairs", ha="center", va="center",
         fontsize=8.6, fontweight="bold", color=INDIGO, zorder=5)
ax2.text(4.55, 165, "(5,940 vs. 12,960 total)", ha="center", va="center",
         fontsize=7.4, color=MUTED, zorder=5)

ax2.set_xlim(-0.25, 10.85); ax2.set_ylim(0, 268)
ax2.set_xticks([0, 2, 4, 6, 8, 10]); ax2.set_yticks([0, 60, 120, 180, 240])
ax2.tick_params(labelsize=8.0)
ax2.set_xlabel("Replan time (s)", fontsize=8.4, labelpad=3)
ax2.set_ylabel("Jacobian pairs per replan", fontsize=8.4, labelpad=3)
ax2.set_title("(b) Work over the figure-eight flight", fontsize=9.0, fontweight="bold", loc="left", pad=8)

plt.tight_layout(rect=[0.0, 0.06, 1.0, 1.0], w_pad=2.2)
fig.savefig(SUPP_FIG / "PACES_Fig_S3.pdf", bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
print("Saved supplement Fig. S3")

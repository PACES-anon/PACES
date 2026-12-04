"""Reanalyse archived lag and work counters without running a solver.

Run from the repository root: python -B -m experiments.paper_followup_20261122.lag_work
Use --check to compare freshly extracted data and captions with the committed files.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import hashlib
import io
import json
from pathlib import Path

from experiments.certification_lag.audit_lag import audit, stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCES = (
    "experiments/scaling/data/design.csv",
    "experiments/scaling/data/traces.csv.gz",
    "experiments/certification_lag/audit_lag.py",
    "experiments/certification_lag/lag_cells.csv",
    "experiments/certification_lag/lag_summary.json",
    "experiments/certification_lag/weak_price_control.csv",
    "experiments/paper_revision_20261122/data/summary.json",
    "experiments/paper_revision_20261122/data/counts.csv",
    "experiments/persson_ldl/protocol.md",
    "experiments/persson_ldl/data/per_request.csv",
    "experiments/persson_ldl/data/summary.csv",
)
METRICS = ("proposal_qps", "upper_calls", "lower_calls", "constructed_witnesses")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def extract():
    design = read_csv(ROOT / SOURCES[0])
    traces = {}
    with gzip.open(ROOT / SOURCES[1], "rt") as stream:
        for row in csv.DictReader(stream):
            key = int(row["n"]), row["family"], int(row["seed"])
            traces.setdefault(key, []).append((int(row["t"]), Fraction(row["prefix"]),
                                               Fraction(row["terminal"])))
    require(len(design) == 1152 and len(traces) == 72, "Changed affine cohort")
    lag = audit(design, traces)
    old_lag = read_csv(ROOT / SOURCES[3])
    require(len(lag) == len(old_lag) == 864, "Changed positive-price census")
    for row, old in zip(lag, old_lag, strict=True):
        for key, value in row.items():
            require(str(value) == old[key], f"Lag record differs in {key}")
    aggregate = json.loads((ROOT / SOURCES[4]).read_text())
    groups = {w: stats([r for r in lag if r["w"] == w])
              for w in sorted({r["w"] for r in lag}, key=float)}
    require(groups == aggregate["by_price"] and stats(lag) == aggregate["all"],
            "Lag summary differs from archived data")
    require(all(0 <= r["lag"] <= r["upper"] for r in lag), "Pointwise lag bound failed")
    require(sum(r["lag"] == r["upper"] for r in lag) == 204, "Changed tight-case count")
    zero = [r for r in design if Fraction(r["w"]) == 0]
    require(len(zero) == 288, "Changed zero-price cohort")
    zero_early = sum(int(r["K_prefix"]) < int(r["cap"]) for r in zero)
    require(zero_early == 98, "Changed zero-price production stop count")
    controls = read_csv(ROOT / SOURCES[5])
    require(len(controls) == 16, "Changed weak-price controls")
    for row in controls:
        require(int(row["K_prefix"]) == (3 if row["q"] == "1" else int(row["N"])),
                "Weak-price control behavior differs")

    hover = json.loads((ROOT / SOURCES[6]).read_text())["hover"]
    counts = [r for r in read_csv(ROOT / SOURCES[7])
              if r["metric"] in METRICS and r["method"] in ("full", "paces")]
    for row in counts:
        for key in ("value", "count", "denominator"):
            row[key] = int(row[key])
    require(hover["candidate_horizons"] == list(range(30, 61, 5))
            and hover["complete_decision_matches"] == 864, "Changed strict hover domain")
    for group in hover["call_groups"]:
        if group["method"] not in ("full", "paces"):
            continue
        rows = [r for r in counts if (r["method"], r["condition"], r["metric"]) ==
                (group["method"], group["condition"], group["metric"])]
        require({str(r["value"]): r["count"] for r in rows} == group["distribution"]
                and sum(r["count"] for r in rows) == group["requests"],
                "Hover counter distribution differs from prior extraction")
    all_paces = {metric: [r for r in counts if r["method"] == "paces"
                         and r["condition"] == "all" and r["metric"] == metric]
                 for metric in METRICS}
    require(all(sum(r["count"] for r in rows) == 864 for rows in all_paces.values()),
            "Counter denominator mismatch")

    rotor_records = [r for r in read_csv(ROOT / SOURCES[9]) if r["platform"] == "rotor"]
    require(len(rotor_records) == 48 * 4 * 3, "Changed recursive-LDL rotor census")
    repeated = defaultdict(list)
    for row in rotor_records:
        repeated[int(row["index"]), row["mode"]].append(row)
        require(row["result"] == "matched" and row["exact_queue"] == "True"
                and row["failed_candidates"] == "0", "Incomplete rotor comparison")
    for rows in repeated.values():
        require({int(r["repeat"]) for r in rows} == {1, 2, 3, 4}
                and len({int(r["qps"]) for r in rows}) == 1, "Rotor repeats differ in work")
    rotor = []
    archived_rotor = read_csv(ROOT / SOURCES[10])
    for method in ("full", "paces", "strengthened"):
        for family in ("all", "mild", "demanding"):
            rows = [r for r in rotor_records if r["mode"] == method and r["repeat"] == "1"
                    and (family == "all" or r["family"] == family)]
            values = [int(r["qps"]) for r in rows]
            archived = next(r for r in archived_rotor if r["platform"] == "rotor"
                            and r["mode"] == method and r["family"] == family)
            require(sum(values) == int(archived["qps"]), "Rotor solve total differs")
            rotor.append(dict(method=method, family=family, inputs=len(rows),
                              all_55=sum(n == 55 for n in values), total_qps=sum(values),
                              minimum_qps=min(values), maximum_qps=max(values)))
    require(all(r["all_55"] == 24 for r in rotor if r["family"] == "demanding"),
            "Demanding rotor fallback count differs")

    summary = {
        "schema": "paces-lag-work-existing-evidence-v1",
        "scope": "Existing-log analysis only; no solver, timing campaign, or simulation was run.",
        "lag": {
            "population": "72 base affine systems x 4 caps x 3 positive time prices = 864 cases; settings sharing a base system are dependent.",
            "definition": "Observed lag K-Tstar; pointwise cap-aware bound min(N-Tstar, max(0, ceil(e_star/w)-1)).",
            "arithmetic_scope": "Exact rational operations on archived rounded decimal trace values, not a reconstruction or interval certification of the original model coefficients.",
            "plot": "Separate medians and interquartile ranges of observed lag and per-case bounds at each positive w; no interpolated theoretical curve or confidence intervals.",
            "all": stats(lag), "by_price": groups,
            "tight_positive_room": sum(r["lag"] == r["upper"] and r["Tstar"] < r["N"] for r in lag),
            "zero_price": {"records": len(zero), "logged_stop_before_cap": zero_early,
                           "logged_at_cap": len(zero)-zero_early,
                           "bound": "No division-by-w bound evaluated; finite cap still applies.",
                           "warning": "Zero price does not imply infinite lag or inevitable full scan. These are production K counters; no rationalized zero-price argmin claim is made."},
            "weak_price_control": "For both w=0 and w=1e-6 and all four caps: q=1 stops at K=3, q=0 reaches cap; both choose T=2. Separate constructed controls, not added to the 864 cases.",
        },
        "strict_hover": {
            "domain": hover["candidate_horizons"], "records": 144,
            "unique_input_hashes": 120, "passes": 6, "requests_per_method": 864,
            "source_host": "Xeon Gold 6430", "call_groups": [r for r in hover["call_groups"] if r["method"] in ("full", "paces")],
            "counter_scope": "Candidate QPs, upper/lower evaluations and constructed witnesses are different operation counts, not equal-cost work units. Counts exclude nonlinear SQP, recovery and uncounted scheduling work.",
        },
        "legacy_rotor": {
            "domain": list(range(6, 61)), "physical_starts": 24, "prices": [0.05, 0.2],
            "unique_state_price_inputs": 48, "timing_repeats": 4,
            "solver": "Persson recursive-LDL native fork, common ADMM settings and guarded stopping, distinct from the strict seven-candidate hover backend.",
            "rows": rotor, "counting": "Once per input (first repetition); all four repetitions have identical candidate counts.",
        },
        "source_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCES},
    }
    return summary, lag, counts, rotor


CAPTION = r"""Affine certification lag and strict-hover auxiliary-work counts.""" + "\n"


def table_text(rotor):
    labels = {"full": "Full scan", "paces": "Prefix PACES", "strengthened": "Strengthened PACES"}
    out = [r"\begin{table}[ht]\centering\small",
           r"\caption{Candidate exhaustion in the recursive-LDL rotor cohort.}",
           r"\label{tab:lag-work-55}",
           r"\begin{tabular}{@{}lrrr@{}}\toprule",
           r"Method & Total candidate QPs & All 55 / all inputs & All 55 / demanding inputs\\\midrule"]
    for method in labels:
        all_row = next(r for r in rotor if r["method"] == method and r["family"] == "all")
        hard = next(r for r in rotor if r["method"] == method and r["family"] == "demanding")
        out.append(f"{labels[method]} & {all_row['total_qps']:,} & {all_row['all_55']}/{all_row['inputs']} & {hard['all_55']}/{hard['inputs']}" + r"\\")
    out.extend([r"\bottomrule\end{tabular}",
                r"\par\smallskip\begin{minipage}{0.97\linewidth}\footnotesize",
                r"Exhaustion means solving all 55 candidates (horizons 6--60). Counts are once per state/price input; the four timing repetitions preserve the same solve counts. These are guarded native LDL results, not the seven-candidate interval-hover experiment.",
                r"The 24 physical starts contain 12 mild and 12 demanding starts; each is evaluated at $w=0.05$ and $0.20$, producing 48 inputs. Both PACES variants enumerate all 55 candidates on all 24 demanding state/price combinations. Fewer solves are therefore not universal. Sources: \path{experiments/persson_ldl/protocol.md} and \path{data/per_request.csv}, cross-checked against \path{data/summary.csv} in that directory.",
                r"\end{minipage}\end{table}", ""])
    return "\n".join(out)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    import numpy as np

    ink, purple, blue, peach = "#242124", "#623e7d", "#126380", "#f5cbaa"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                         "text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax, matrix) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=.068, right=.985, bottom=.30, top=.78, wspace=.63)
    prices = [float(w) for w in summary["lag"]["by_price"]]
    for key, color, marker, scale, label in (("lag", purple, "o", .90, "Observed lag"),
                                             ("upper", blue, "s", 1.11, "Per-case bound")):
        groups = [summary["lag"]["by_price"][str(w)][key] for w in prices]
        med = np.array([g["median"] for g in groups])
        low = np.array([g["p25"] for g in groups]); high = np.array([g["p75"] for g in groups])
        ax.errorbar(np.array(prices)*scale, med, yerr=[med-low, high-med], fmt=marker,
                    color=color, mfc="white" if key == "upper" else color,
                    mec=color, ms=4.5, mew=.9, elinewidth=1.1, capsize=3.2, label=label, zorder=3)
        for x, y in zip(np.array(prices)*scale, med, strict=True):
            ax.annotate(f"{y:g}", (x, y), xytext=(-7 if key == "lag" else 7, 0),
                        textcoords="offset points", ha="right" if key == "lag" else "left",
                        va="center", fontsize=7.5, color=color)
    ax.set_xscale("log")
    ax.set(xlim=(.00055,.65), ylim=(-2,90), xticks=prices, xticklabels=["0.001", "0.03", "0.3"],
           yticks=[0,20,40,60,80], ylabel="Lag / bound (steps)", xlabel="Positive time price $w$")
    ax.minorticks_off(); ax.tick_params(length=2.5, pad=2)
    ax.grid(axis="y", color="#e6e0db", lw=.45); ax.set_axisbelow(True)
    ax.set_title("(a)  Certification lag", loc="left", fontsize=9, fontweight="bold", pad=30)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.06,1.02),
              handletextpad=.3, columnspacing=.6, fontsize=7.6)

    metric_labels = ["Candidate QPs", "Upper checks", "Lower checks", "New witnesses"]
    data = np.zeros((4,8), dtype=int)
    for i, metric in enumerate(METRICS):
        group = next(g for g in summary["strict_hover"]["call_groups"] if g["method"] == "paces"
                     and g["condition"] == "all" and g["metric"] == metric)
        for value, count in group["distribution"].items():
            data[i,int(value)] = count
    cmap = LinearSegmentedColormap.from_list("paces-counts", ["#ffffff", "#eee5f4", "#d4bee5"])
    matrix.imshow(np.sqrt(data/864), cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    for i in range(4):
        for j in range(8):
            if data[i,j]:
                matrix.text(j,i,str(data[i,j]),ha="center",va="center",fontsize=8,color=ink)
    matrix.set(xticks=range(8), xticklabels=range(8), yticks=range(4), yticklabels=metric_labels,
               xlabel="Operations in one request", xlim=(-.5,7.5))
    matrix.tick_params(axis="y",length=0,pad=5);matrix.tick_params(axis="x",length=2.5,pad=2)
    matrix.set_xticks(np.arange(-.5,8,1), minor=True);matrix.set_yticks(np.arange(-.5,4,1),minor=True)
    matrix.grid(which="minor",color="#e5dce9",linewidth=.5);matrix.tick_params(which="minor",length=0)
    matrix.spines["left"].set_visible(False);matrix.spines["bottom"].set_visible(False)
    matrix.set_title("(b)  Strict hover: PACES work",loc="left",fontsize=9,fontweight="bold",pad=30)
    matrix.text(.5,1.08,"Cell = number of requests (864 total)",transform=matrix.transAxes,
                ha="center",fontsize=7.7)
    fig.text(.29,.055,"864 positive-price cases; bars = IQR.\n$w=0$: 98/288 stop before the cap (separate cohort).",
             ha="center",fontsize=7.3,linespacing=1.15)
    fig.text(.765,.055,"Full: 7 QPs + 7 upper checks per request.\n144 registered inputs; six passes; 120 unique hashes.",
             ha="center",fontsize=7.3,linespacing=1.15)
    folder = HERE / "figures";folder.mkdir(exist_ok=True)
    fig.savefig(folder/"lag_work.pdf",metadata={"Title":"Archived certification lag and strict hover operation counts"})
    fig.savefig(folder/"lag_work.png",dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary, lag, counts, rotor = extract()
    outputs = {
        "lag_work_summary.json": json.dumps(summary, indent=2, sort_keys=True)+"\n",
        "lag_work_lag.csv": csv_text(lag), "lag_work_counts.csv": csv_text(counts),
        "lag_work_rotor.csv": csv_text(rotor), "lag_work_caption.tex": "\\caption{"+CAPTION.rstrip()+"}\n",
        "lag_work_tables.tex": table_text(rotor),
    }
    directory = HERE / "data"
    if args.check:
        for name, expected in outputs.items():
            require((directory/name).read_text() == expected, f"Output changed: {name}")
        print(f"Checked {len(outputs)} outputs and {len(SOURCES)} source hashes; 864 lag bounds, 204 tight, hover counters and separate 55-candidate rotor counts.")
    else:
        directory.mkdir(exist_ok=True)
        for name, text in outputs.items():
            (directory/name).write_text(text)
        plot(summary)
        print(HERE/"figures/lag_work.pdf")


if __name__ == "__main__":
    main()

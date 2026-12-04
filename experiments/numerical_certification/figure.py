"""Compact figures from complete, validated numerical-certification reports.

No measurements are generated or fitted here. Every pass and all four arms are
retained; exported CSV cells copy the supplied summary's unrounded statistics.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("legacy_full", "legacy_paces", "full", "paces")
LABELS = {"legacy_full":"Full (original score)",
          "legacy_paces":"PACES (empirical guards)",
          "full":"Full (verified score)",
          "paces":"PACES (verified bounds)"}
COLORS = {"legacy_full":"#A1A5AE", "legacy_paces":"#78899D",
          "full":"#7E9DB2", "paces":"#303E63"}
STEM = "numerical_certification"
REQUIRED_CHECKS = ("complete_census", "inputs_unchanged", "all_new_pairs_bitwise",
    "historical_decisions_preserved", "historical_full_paces_identical",
    "verified_scores_identical", "every_exclusion_checked", "every_queue_replays",
    "all_returns_converged", "cross_pass_outputs_identical", "options_unchanged",
    "runtime_unchanged", "normal_gc", "affinity_unchanged", "sources_unchanged")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(value, label):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError("Expected a finite statistic: "+label)
    if value < 0:
        raise ValueError("Negative statistic: "+label)
    return float(value)


def _count(value, label):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer: "+label)
    return value


def rows_from_summary(summary):
    """Validate the complete six-pass census and preserve report precision."""
    if (summary.get("verified") is not True or summary.get("protocol_complete") is not True or summary.get("observations") != 144
            or summary.get("pairs") != 864):
        raise ValueError("Publication rendering requires all 144 observations and six passes")
    checks = summary.get("checks",{})
    if any(checks.get(key) is not True for key in REQUIRED_CHECKS):
        raise ValueError("Complete numerical-identity, runtime and exclusion checks are required")
    groups = summary.get("per_pass",[])
    keyed = {(g["pass"],g["arm"]):g for g in groups}
    expected = {(p,arm) for p in range(6) for arm in ARMS}
    if len(keyed) != len(groups) or set(keyed) != expected:
        raise ValueError("Every pass must contain all four methods exactly once")
    rows = []
    for p in range(6):
        for arm in ARMS:
            group=keyed[p,arm]
            count=_count(group["count"],"request count")
            if count != 144:
                raise ValueError("Keep every request in each pass denominator")
            row={"pass":p+1,"arm":arm,"method":LABELS[arm],"requests":count}
            for component in ("wall_ms","cpu_ms","certificate_ms"):
                statistics=group[component]
                for stat in ("median","p95","max"):
                    row[f"{component}_{stat}"]=_finite(statistics[stat],component+" "+stat)
                if not statistics["median"] <= statistics["p95"] <= statistics["max"]:
                    raise ValueError("Inconsistent percentile ordering")
            for key in ("proposal_qps","interval_checks","upper_checks"):
                row[key]=_count(group[key],key)
            row["proposal_qps_per_request"]=row["proposal_qps"]/count
            for budget in (50,100):
                valid=_count(group["valid_by_deadline"][str(budget)],"effective delivery")
                if valid > count:
                    raise ValueError("Delivery numerator exceeds the complete denominator")
                row[f"valid_by_{budget}_ms"]=valid
                row[f"valid_by_{budget}_ms_percent"]=100.*valid/count
            if row["valid_by_50_ms"] > row["valid_by_100_ms"]:
                raise ValueError("Deadline counts are not nested")
            rows.append(row)
    return rows


def render(rows, out):
    """Render supplied validated rows; no data files are created by this step."""
    cache=Path(tempfile.gettempdir())/"paces-mpl-numerical-certification"
    cache.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(cache))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    import numpy as np

    font=ROOT/"figure_source/publication/fonts/herosfigure-regular.ttf"
    font_manager.fontManager.addfont(str(font))
    family=font_manager.FontProperties(fname=str(font)).get_name()
    style={"font.family":family,"font.size":7.2,"axes.labelsize":7.2,
        "xtick.labelsize":6.7,"ytick.labelsize":6.7,"axes.titlesize":7.5,
        "axes.labelcolor":"#343B48","text.color":"#303744",
        "xtick.color":"#67717C","ytick.color":"#67717C",
        "axes.edgecolor":"#AAB2BB","axes.linewidth":.55,
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "savefig.facecolor":"white","figure.facecolor":"white"}
    out=Path(out)
    keyed={(r["pass"],r["arm"]):r for r in rows}
    passes=np.arange(1,7)
    with plt.rc_context(style):
        fig,axes=plt.subplots(1,3,figsize=(7.15,2.63))
        fig.subplots_adjust(left=.075,right=.985,bottom=.19,top=.70,wspace=.49)
        handles=[]
        for arm in ARMS:
            values=[keyed[p,arm]["wall_ms_p95"] for p in passes]
            line,=axes[0].plot(passes,values,color=COLORS[arm],linewidth=1.35,
                linestyle="--" if arm.startswith("legacy") else "-",
                marker="s" if arm.startswith("legacy") else "o",markersize=3.,
                markeredgewidth=.65,markerfacecolor="white",label=LABELS[arm])
            handles.append(line)
        for arm in ("full","paces"):
            for ax,key in ((axes[1],"proposal_qps_per_request"),(axes[2],"certificate_ms_p95")):
                ax.plot(passes,[keyed[p,arm][key] for p in passes],
                    color=COLORS[arm],linewidth=1.5,marker="o",markersize=3.,
                    markeredgewidth=.65,markerfacecolor="white")
        titles=("(a)  Complete request","(b)  Candidate work","(c)  Certificate overhead")
        labels=("Wall P95 (ms)","QP solves / request","Certificate P95 (ms)")
        for ax,title,label in zip(axes,titles,labels):
            ax.set_title(title,loc="left",pad=7.,fontweight="normal")
            ax.set_xlabel("Pass",labelpad=3.);ax.set_ylabel(label,labelpad=4.)
            ax.set_xticks(passes);ax.set_xlim(.8,6.2)
            ax.set_ylim(bottom=0.)
            ax.grid(axis="y",color="#DDE2E7",linewidth=.5,alpha=.8)
            ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(direction="out",length=2.3,width=.55,pad=2.5)
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.99),
                   ncol=2,frameon=False,columnspacing=2.2,handlelength=2.3,
                   handletextpad=.65,labelspacing=.55,fontsize=7.)
        paths=[]
        for extension in ("pdf","png","svg"):
            path=out/f"{STEM}.{extension}"
            fig.savefig(path,dpi=300,metadata={"Creator":"PACES numerical-certification report"})
            paths.append(path)
        plt.close(fig)
    return paths,{"matplotlib":matplotlib.__version__,"numpy":np.__version__,
                  "font":str(font.relative_to(ROOT)),"font_sha256":digest(font)}


def generate(data,out):
    data=Path(data).resolve();out=Path(out).resolve()
    summary_path=data if data.is_file() else data/"summary.json"
    summary=json.loads(summary_path.read_text())
    rows=rows_from_summary(summary)
    out.mkdir(parents=True,exist_ok=True)
    csv_path=out/f"{STEM}.csv"
    with csv_path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    images,rendering=render(rows,out)
    caption=("Numerical certification on the same 144 retained planning inputs in six balanced passes. "
        "(a) Complete-request wall-time P95 for all four methods. "
        "(b) Mean candidate QP solves per request for the two verified-score methods. "
        "(c) Certificate-time P95, including feasible-upper validation in both verified methods "
        "and bound construction/evaluation in verified PACES. "
        "Passes repeat the same inputs; they are not independent task populations. "
        "The 50/100 ms columns in the data export are offline effective-delivery checks, "
        "not new closed-loop success measurements.\n")
    caption_path=out/f"{STEM}.caption.txt";caption_path.write_text(caption)
    provenance={"schema":1,"summary":str(summary_path),"summary_sha256":digest(summary_path),
        "figure_script_sha256":digest(__file__),"raw_sha256":summary.get("raw_sha256"),
        "scope":summary.get("scope"),"checks":summary["checks"],
        "historical_decisions_preserved":summary["checks"].get("historical_decisions_preserved"),
        "summary_verified":summary.get("verified"),"protocol_complete":summary["protocol_complete"],
        "statistics":"Exact summary quantiles and counts; no averaging across passes or omitted observations",
        "panels":{"a":"wall_ms.p95, all four arms",
                  "b":"proposal_qps/count, verified Full and PACES",
                  "c":"certificate_ms.p95, verified Full and PACES"},
        "rendering":rendering,
        "files":{p.name:digest(p) for p in (csv_path,*images,caption_path)}}
    path=out/f"{STEM}.provenance.json"
    path.write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    return provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=generate(args.data,args.out)
    print(json.dumps({"summary_sha256":result["summary_sha256"],"files":list(result["files"])}))


if __name__=="__main__":main()

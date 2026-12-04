"""Scientific figures from the complete audited strict closed-loop report."""
import argparse
from pathlib import Path

import numpy as np

from . import report


def rows_from_metrics(metrics):
    groups=metrics["measured_groups"]
    keyed={(g["phase"],g["budget_ms"]):g for g in groups}
    if len(groups)!=4 or len(keyed)!=4 or set(keyed)!=set(report.GROUPS):
        raise ValueError("Every measured order/budget group must remain visible")
    rows=[]
    for phase,budget in report.GROUPS:
        methods=keyed[phase,budget]["methods"]
        if set(methods)!=set(report.MODES): raise ValueError("A controller arm is missing")
        for mode in report.MODES:
            method=methods[mode];stats=method["statistics"];quality=method["physical_checks"]
            cost=method["cost_vs_fixed"];n=quality["episodes"]
            if n!=48 or stats["episodes"]!=n or stats["scheduled"]!=960:
                raise ValueError("Complete retained group denominators changed")
            if quality["first_tick"]>n or quality["first_tick"]<0:
                raise ValueError("Invalid first-command installation census")
            if cost["paired_complete_cost_cases"]+cost["incomplete_cost_exclusions"]!=n:
                raise ValueError("Incomplete cost pairs must remain accounted for")
            raw=quality["raw_violations"]
            values={"phase":phase,"budget_ms":budget,"mode":mode,"label":report.LABELS[mode],
                "episodes":n,"scheduled":stats["scheduled"],"submitted":stats["submitted"],
                "request_p95_ms":stats["requests_p95_ms"],"first_request_p95_ms":stats["first_request_p95_ms"],
                "effective_delivery_percent":stats["effective_delivery_percent"],
                "successes":quality["successes"],"success_percent":100*quality["successes"]/n,
                "first_5ms_count":quality["first_tick"],"first_5ms_percent":100*quality["first_tick"]/n,
                "cost_change_percent_vs_fixed":cost["paired_sum_cost_change_percent"],
                "cost_change_percent_vs_fixed_low":cost["paired_sum_cost_change_percent_low"],
                "cost_change_percent_vs_fixed_high":cost["paired_sum_cost_change_percent_high"],
                "paired_complete_cost_cases":cost["paired_complete_cost_cases"],
                "incomplete_cost_exclusions":cost["incomplete_cost_exclusions"],
                "raw_violations":raw,"raw_unknown_requests":quality["raw_unknown_requests"],
                "material_raw_violations":quality["material_raw_violations"],
                "applied_violations":quality["applied_violations"],
                "ground_contacts":quality["ground_contacts"],"native_converged":quality["native_converged"],
                "full_duration_cost_sum":quality["full_duration_cost_sum"],"completed":quality["completed"]}
            for key in ("request_p95_ms","first_request_p95_ms","effective_delivery_percent","success_percent","first_5ms_percent"):
                if values[key] is None or not np.isfinite(values[key]) or values[key]<0:
                    raise ValueError("Unknown/invalid required plotted statistic: "+key)
            low,point,high=(values["cost_change_percent_vs_fixed"+suffix] for suffix in ("_low","","_high"))
            if point is None:
                if low is not None or high is not None or cost["paired_complete_cost_cases"]:
                    raise ValueError("Unknown cost must have no complete pairs or confidence endpoints")
            elif any(v is None or not np.isfinite(v) for v in (low,point,high)) or low>high:
                raise ValueError("Malformed paired cost confidence interval")
            rows.append(values)
    return rows


def load_verified_report(path):
    path=Path(path);publication=report.read(path/"publication.json")
    if publication.get("ready") is not True:
        raise ValueError("Physical and same-input integrity audits must pass before publication rendering")
    for name,expected in publication["files"].items():
        if report.digest(report.child(path,name))!=expected:
            raise ValueError("Published report artifact changed: "+name)
    for name,expected in publication.get("report_sources",{}).items():
        if report.digest(report.child(report.ROOT,name))!=expected:
            raise ValueError("Report source changed after its statistics were built")
    metrics=report.read(path/"plot_data.json")
    if not report.identity_ready(metrics.get("same_input")):
        raise ValueError("Complete same-input evidence is missing")
    return metrics,publication


def draw(rows,path,paper=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5,
        "axes.titlesize":8,"axes.labelsize":7.5,"xtick.labelsize":7,"ytick.labelsize":7,
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#89939A",
        "axes.linewidth":.6,"pdf.fonttype":42,"ps.fonttype":42,"savefig.facecolor":"white"})
    panels=("latency","first","cost") if paper else ("latency","delivery","success","first","cost","violations")
    fig,axes=plt.subplots(1 if paper else 2,3,figsize=(7.2,2.65 if paper else 4.8),squeeze=False)
    lookup={(r["phase"],r["budget_ms"],r["mode"]):r for r in rows}
    xs=np.arange(4,dtype=float);offsets=np.linspace(-.24,.24,4)
    ticklabels=[("P" if p=="primary" else "R")+f" · {b}" for p,b in report.GROUPS]
    for index,(ax,panel) in enumerate(zip(axes.flat,panels)):
        ax.set_title(f"({chr(97+index)}) "+{
            "latency":"Complete-request latency","delivery":"Effective delivery",
            "success":"Hover success","first":"First command by 5 ms",
            "cost":"Executed cost vs fixed SQP","violations":"Motor-bound violations"}[panel],loc="left",pad=6)
        ax.set_xticks(xs,ticklabels);ax.set_xlabel("Order · budget (ms)")
        ax.grid(axis="y",color="#E8ECEF",linewidth=.5,zorder=0)
        ax.tick_params(width=.6,length=2.5)
        for j,mode in enumerate(report.MODES):
            points=[lookup[p,b,mode] for p,b in report.GROUPS]
            x=xs+offsets[j];color=report.COLORS[mode]
            if panel=="cost":
                for xx,row in zip(x,points):
                    y=row["cost_change_percent_vs_fixed"]
                    if y is None:
                        ax.text(xx,0,"?",ha="center",va="center",color=color,fontsize=8)
                        continue
                    low,high=(row["cost_change_percent_vs_fixed"+suffix] for suffix in ("_low","_high"))
                    ax.vlines(xx,low,high,color=color,lw=1,zorder=2)
                    ax.plot(xx,y,"o",ms=3.6,mec=color,mfc="white" if row["incomplete_cost_exclusions"] else color,zorder=3)
                ax.axhline(0,color="#9CA5AC",lw=.6,ls=(0,(3,3)),zorder=1)
                ax.set_ylabel("Paired full-duration cost change (%)")
            elif panel=="violations":
                raw=[np.nan if row["raw_violations"] is None else row["raw_violations"] for row in points]
                applied=[row["applied_violations"] for row in points]
                ax.plot(x-.025,raw,"o",ms=3.5,color=color,zorder=3)
                ax.plot(x+.025,applied,"x",ms=3.8,color=color,zorder=3)
                for xx,row in zip(x,points):
                    if row["raw_violations"] is None: ax.text(xx,0,"?",color=color,ha="center")
                ax.set_ylabel("Motor samples (raw ○ / applied ×)")
            else:
                field={"latency":"request_p95_ms","delivery":"effective_delivery_percent",
                    "success":"success_percent","first":"first_5ms_percent"}[panel]
                ax.plot(x,[row[field] for row in points],"o",ms=3.7,color=color,zorder=3)
                ax.set_ylabel("P95 (ms)" if panel=="latency" else "Percent of scheduled releases" if panel=="delivery" else "Percent of episodes")
                if panel in ("delivery","success","first"): ax.set_ylim(-4,104)
        # Set limits after all methods. Setting a lower bound during the first
        # arm disables later autoscaling and can hide a slower subsequent arm.
        if panel=="latency":
            ax.set_ylim(0,max(1.,1.12*max(r["request_p95_ms"] for r in rows)))
        elif panel=="violations":
            largest=max([r["applied_violations"] for r in rows]+[
                r["raw_violations"] for r in rows if r["raw_violations"] is not None])
            ax.set_ylim(-.03*max(1.,largest),max(1.,1.12*largest))
        ax.set_xlim(-.48,3.48)
    handles=[Line2D([],[],marker="o",ls="",color=report.COLORS[m],markersize=4,label=report.LABELS[m]) for m in report.MODES]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,1.0),ncol=4,frameon=False,
        columnspacing=1.2,handletextpad=.4,fontsize=7.3)
    note="P/R: primary/reverse. All episodes retained. Cost bars: 95% paired start-cluster intervals."
    if any(r["incomplete_cost_exclusions"] for r in rows):
        note+=" Open points: incomplete pairs excluded; ?: no complete cost."
    fig.text(.5,.012,note,ha="center",fontsize=6.3,color="#525B63")
    fig.tight_layout(rect=(0,.05,1,.91 if paper else .94),pad=.7,w_pad=1.3,h_pad=1.4)
    for extension in ("pdf","svg","png"):
        fig.savefig(str(path)+"."+extension,dpi=240,bbox_inches="tight",pad_inches=.04)
    limits={panel:list(ax.get_ylim()) for panel,ax in zip(panels,axes.flat)}
    plt.close(fig)
    return {"axis_limits":limits}


def build(report_path,out):
    report_path,out=Path(report_path),Path(out)
    if out.exists(): raise FileExistsError("Use a fresh figure output directory")
    metrics,publication=load_verified_report(report_path)
    rows=rows_from_metrics(metrics);out.mkdir(parents=True)
    report.csv_file(out/"certificate_closed_loop.csv",rows)
    draw(rows,out/"certificate_closed_loop")
    draw(rows,out/"certificate_closed_loop_paper",paper=True)
    caption=("Strict-certification delayed nonlinear hover on the same rented CPU. Each primary/reverse "
        "50/100-ms group contains 48 retained start/condition episodes per method. Complete-request latency "
        "includes certification, scheduling, SQP and recovery. First-command delivery uses actual 5-ms "
        "installation events. Cost contrasts use 1,000 paired start-cluster draws and full-duration paired "
        "cost sums; incomplete pairs, invalid requests and failed episodes remain in the report. All results "
        "are simulation; timing-dependent feedback states may differ.\n")
    (out/"certificate_closed_loop.caption.txt").write_text(caption)
    files={p.name:report.digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    report.write(out/"provenance.json",{"schema":1,"ready":True,"files":files,
        "report_publication_sha256":report.digest(report_path/"publication.json"),
        "plot_data_sha256":report.digest(report_path/"plot_data.json"),
        "figure_source_sha256":report.digest(__file__),"report_sources":publication["report_sources"],
        "identity_audit_sha256":metrics["same_input"]["audit_sha256"],
        "population":"16 measured groups; no phase, arm, failure or regression filtered"})
    return {"rows":len(rows),"files":list(files)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,required=True);parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();print(build(args.report,args.out))


if __name__=="__main__": main()

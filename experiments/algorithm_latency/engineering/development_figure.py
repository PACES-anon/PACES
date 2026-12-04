"""Preserve the rejected initialization study in a source-bound research figure.

P95 estimates are copied from the measured development summary and checked
against the independent diagnosis. No solver, new percentile or selection runs.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
GROUPS=(("primary",50),("primary",100),("reverse",50),("reverse",100))
MODES=("fixed_refined","previous_paces","paces")
LABELS={"fixed_refined":"Fixed SQP","previous_paces":"Previous PACES","paces":"Costate candidate (rejected)"}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)


def one(rows,**wanted):
    result=[row for row in rows if all(row.get(key)==value for key,value in wanted.items())]
    if len(result)!=1:raise ValueError("Incomplete or duplicate plotted group: "+str(wanted))
    return result[0]


def rows_from_evidence(summary,diagnosis,candidate_id):
    """Map all four groups; rejected evidence cannot silently become admitted."""
    if summary["admission_candidates"] or summary["selected_candidate_id"] is not None:
        raise ValueError("This historical figure must retain its rejected outcome")
    candidate=summary["candidates"][candidate_id]
    if candidate["admitted"] is not False:
        raise ValueError("The historical candidate has been relabelled as admitted")
    if any(candidate["latency_gates"].get(f"measured_{phase}_{budget}_p95_nonincreasing") is not False
           for phase,budget in GROUPS):
        raise ValueError("Every historical P95 rejection must remain explicit")
    points=[]
    for phase,budget in GROUPS:
        group=one(candidate["groups"],kind="measured",phase=phase,budget_ms=budget)
        for mode in MODES:
            saved=group["candidate" if mode=="paces" else mode]
            independently=one(diagnosis["groups"],kind="measured",order=phase,budget_ms=budget,mode=mode)
            if (not close(saved["p95_ms"],independently["all_request_p95_ms"]) or
                    not close(saved["first_p95_ms"],independently["first_wall_ms"]["p95"]) or
                    saved["requests"]!=independently["requests"] or saved["episodes"]!=independently["first_requests"] or
                    independently["wall_population_complete"] is not True or independently["wall_unknown_requests"]!=0):
                raise ValueError("P95 or first/all-request population differs from independent evidence")
            counts={}
            for prefix,key in (("total","algorithm_work"),("first","first_algorithm_work"),("warm","warm_algorithm_work")):
                work=independently[key];field=work["fields"]["refinement_iterations"]
                if field["unknown_requests"] or field["known_requests"]!=work["requests"] or field["complete_request_total"] is None:
                    raise ValueError("Unknown refinement work cannot be plotted as zero")
                counts[prefix+"_sqp_iterations"]=field["complete_request_total"]
            if counts["total_sqp_iterations"]!=counts["first_sqp_iterations"]+counts["warm_sqp_iterations"]:
                raise ValueError("First/warm SQP accounting does not cover all requests")
            actual=independently["first_actual_install_delay_ticks"]
            if saved["first_tick"]!=actual.get("1",0) or sum(actual.values())>saved["episodes"]:
                raise ValueError("Actual first-tick count was replaced by a scheduled count")
            p95=saved["p95_ms"]
            if not math.isfinite(p95) or p95<0:raise ValueError("Invalid complete-request P95")
            if saved["episodes"]!=16 or saved["requests"]!=320 or saved["first_tick"]!=16:
                raise ValueError("Historical development and actual-first-tick census changed")
            points.append({"phase":phase,"budget_ms":budget,"mode":mode,"label":LABELS[mode],
                "requests":saved["requests"],"episodes":saved["episodes"],"p95_ms":p95,
                "first_p95_ms":saved["first_p95_ms"],"actual_tick1":saved["first_tick"],
                "total_executed_cost":saved["total_cost"],"admitted":False if mode=="paces" else None,**counts})
    if len(points)!=12:raise ValueError("All three arms and four measured groups are required")
    for phase,budget in GROUPS:
        old=one(points,phase=phase,budget_ms=budget,mode="previous_paces")
        new=one(points,phase=phase,budget_ms=budget,mode="paces")
        if new["p95_ms"]<=old["p95_ms"]:
            raise ValueError("The historical P95 regression was relabelled as an improvement")
    return points


def load_verified(grid):
    grid=Path(grid).resolve();data=grid/"development";sidecar=grid/"independent_replay"
    names={"registration":data/"registration.json","manifest":data/"manifest.json",
        "completion":data/"completion.json","summary":data/"summary.json",
        "original_verification":data/"verification.json","diagnosis":sidecar/"diagnosis.json",
        "independent_replay":sidecar/"physical_replay.json","probe_summary":data/"probe_summary.json"}
    if any(not path.is_file() for path in names.values()):
        raise FileNotFoundError("Incomplete initial-grid evidence; no figure is written")
    r={key:read(path) for key,path in names.items()}
    registration,manifest,completion,summary=(r[key] for key in ("registration","manifest","completion","summary"))
    expected={"registration_sha256":digest(names["registration"]),"manifest_sha256":digest(names["manifest"]),
        "completion_sha256":digest(names["completion"]),"original_summary_sha256":digest(names["summary"]),
        "original_verification_sha256":digest(names["original_verification"]),"original_verification":r["original_verification"]}
    if r["diagnosis"]["source"]!=expected or r["independent_replay"]["sources"]!=expected:
        raise ValueError("Independent diagnosis/replay is bound to different original evidence")
    replay=r["independent_replay"]
    if (replay["verified"] is not True or replay["original_summary_replaced"] is not False or
            replay["selection_changed"] is not False or replay["episodes"]!=manifest["episodes"] or
            replay["requests"]!=r["diagnosis"]["submitted_requests"]):
        raise ValueError("Independent replay is incomplete or changed the original failed admission")
    if (manifest["episodes"]!=manifest["expected_episodes"] or manifest["episodes"]!=240 or
            completion["run_completed"] is not True or manifest["run_completed"] is not True or
            any(completion[key] is not True for key in ("sources_unchanged","runtime_unchanged")) or
            completion["registration_sha256"]!=expected["registration_sha256"] or
            summary["manifest_sha256"]!=expected["manifest_sha256"] or
            summary["registration_sha256"]!=expected["registration_sha256"]):
        raise ValueError("Measured development registration or complete population changed")
    files=dict(names)
    for name,sha in completion["files"].items():
        path=(data/name).resolve()
        if not path.is_relative_to(data) or digest(path)!=sha:raise ValueError("Measured artifact changed: "+name)
        files["development/"+name]=path
    sources=registration["numerical_sources"]|registration["sources"]
    for name,sha in sources.items():
        if digest(ROOT/name)!=sha:raise ValueError("Measured source changed: "+name)
    for key,path in (("script_sha256",HERE/"development_replay.py"),("diagnostic_helper_sha256",HERE/"diagnose.py")):
        if r["diagnosis"][key]!=digest(path):raise ValueError("Independent reporting source changed")
    if (registration["probe_summary_sha256"]!=digest(names["probe_summary"]) or
            not all(r["probe_summary"]["common_gates"].values())):
        raise ValueError("The complete initial replay shortlist changed")
    candidates=list(summary["candidates"])
    if len(candidates)!=1:raise ValueError("Historical initial-grid representative census changed")
    candidate_id=candidates[0]
    points=rows_from_evidence(summary,r["diagnosis"],candidate_id)
    # Independently sum actual raw work/installations, without recomputing any
    # percentile or fitting an estimator. Failed attempts remain in the totals.
    observed=defaultdict(lambda:{"episodes":0,"requests":0,"iterations":0,"first":0,"tick1":0,"cost":0.})
    for archive in manifest["archives"]:
        path=data/archive["file"]
        if digest(path)!=archive["sha256"]:raise ValueError("Raw episode archive changed")
        with gzip.open(path,"rt") as stream:
            for line in stream:
                episode=json.loads(line)
                if episode["kind"]!="measured":continue
                mode="paces" if episode["candidate"]==candidate_id else episode["candidate"]
                key=(episode["phase"],episode["budget_ms"],mode);group=observed[key]
                group["episodes"]+=1;group["cost"]+=episode["observed_cost"]
                group["tick1"]+=sum(e["cycle"]==0 and e["tick"]==1 for e in episode["installed"])
                for record in episode["plans"]:
                    if record["delivery_status"]=="busy":continue
                    group["requests"]+=1
                    attempts=record.get("refinement_attempts",[])
                    if not attempts or record.get("refinement_work_complete") is not True:
                        raise ValueError("Complete raw refinement-attempt evidence is required")
                    value=sum(a["iterations"] for a in attempts)
                    if any(a.get("work_recorded") is not True for a in attempts) or value!=record["iterations"]:
                        raise ValueError("Raw attempt work is incomplete")
                    group["iterations"]+=value
                    if record["cycle"]==0:group["first"]+=value
    if set(observed)!={(phase,budget,mode) for phase,budget in GROUPS for mode in MODES}:
        raise ValueError("Raw measured group census differs")
    for row in points:
        actual=observed[row["phase"],row["budget_ms"],row["mode"]]
        for left,right in (("episodes","episodes"),("requests","requests"),("total_sqp_iterations","iterations"),
                           ("first_sqp_iterations","first"),("actual_tick1","tick1")):
            if row[left]!=actual[right]:raise ValueError("Raw work or actual installation disagrees: "+left)
        if not close(row["total_executed_cost"],actual["cost"]):raise ValueError("Executed-cost total changed")
    return points,{"schema":1,"role":"historical_rejected_development_figure","candidate_id":candidate_id,
        "admitted":False,"selection_changed":False,"original_verification":r["original_verification"],
        "independent_replay":replay,"input_counts":r["probe_summary"]["input_counts"],
        "latency_gates":summary["candidates"][candidate_id]["latency_gates"],
        "files":{key:{"path":str(path),"sha256":digest(path)} for key,path in files.items()},
        "numerical_sources":sources,"figure_source_sha256":digest(__file__),
        "scope":"Original eight development starts, nominal/gust; measured wall includes all requests and validation. This rejected study does not replace the preceding admitted method or its retained-data results."}


def data_artifacts(points,provenance,grid,out):
    out,grid=Path(out).resolve(),Path(grid).resolve()
    if out.is_relative_to(grid):raise ValueError("Write artifacts outside the archived development data")
    out.parent.mkdir(parents=True,exist_ok=True);path=out.with_suffix(".csv")
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    record=out.with_suffix(".data_provenance.json")
    record.write_text(json.dumps(provenance|{"rendered":False,"artifacts":{path.name:digest(path)}},indent=2,allow_nan=False)+"\n")
    return [path,record]


def draw(points,provenance,grid,out):
    files=data_artifacts(points,provenance,grid,out);out=Path(out).resolve()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type
    set_type();theme=PALETTES["mist"]
    colors={"fixed_refined":theme["metal_dark"],"previous_paces":theme["flight"],"paces":theme["full"]}
    table={(row["phase"],row["budget_ms"],row["mode"]):row for row in points}
    with plt.rc_context({"text.color":theme["ink"],"axes.labelcolor":theme["ink"],"svg.fonttype":"path"}):
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.65));fig.subplots_adjust(left=.085,right=.985,bottom=.23,top=.73,wspace=.33)
        for ax in axes:
            ax.spines[["top","right"]].set_visible(False);ax.spines[["left","bottom"]].set_color(theme["guide"])
            ax.grid(axis="y",color=theme["grid"],lw=.4);ax.set_axisbelow(True)
            ax.tick_params(length=2.3,width=.55,labelsize=7,colors=theme["text2"])
            ax.set_xticks(range(4),["P50","P100","R50","R100"])
        for index,mode in enumerate(MODES):
            rows=[table[phase,budget,mode] for phase,budget in GROUPS]
            axes[0].plot(range(4),[row["p95_ms"] for row in rows],color=colors[mode],
                marker=("s","o","D")[index],markersize=3.6,lw=.9,label=LABELS[mode],
                linestyle="-" if mode=="paces" else (0,(3,2)))
        for offset,mode in ((-.15,"previous_paces"),(.15,"paces")):
            values=[table[phase,budget,mode]["total_sqp_iterations"] for phase,budget in GROUPS]
            xs=[i+offset for i in range(4)];axes[1].bar(xs,values,width=.26,color=colors[mode])
            for x,value in zip(xs,values):axes[1].text(x,value+14,str(value),ha="center",va="bottom",fontsize=6.8,color=theme["text2"])
        axes[0].set_title("(a) Complete-request tail",loc="left",fontsize=8,pad=8)
        axes[0].set_ylabel("P95 (ms)",fontsize=8);axes[0].set_ylim(bottom=0)
        axes[1].set_title("(b) Less SQP work; admission failed",loc="left",fontsize=8,pad=8)
        axes[1].set_ylabel("SQP iterations / 320 requests",fontsize=8)
        axes[1].set_ylim(0,max(row["total_sqp_iterations"] for row in points if row["mode"]!="fixed_refined")*1.18)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.51,.99),ncol=3,frameon=False,fontsize=7)
        fig.text(.5,.105,"Development only · P/R: execution order · 50/100: budget (ms) · all four tail-latency gates failed",
                 ha="center",fontsize=6.5,color=theme["text2"])
        for extension in ("pdf","png","svg"):
            path=out.with_suffix("."+extension);fig.savefig(path,dpi=450,facecolor="white");files.append(path)
        plt.close(fig)
    caption=out.with_suffix(".caption.txt")
    caption.write_text("Rejected costate-initialization development study. (a) Measured complete-request P95 for fixed SQP, previous PACES and the costate candidate on eight starts with nominal/gust disturbances. P/R denote execution order and 50/100 the budget in milliseconds. (b) Total native SQP iterations, including all attempts, for previous PACES and the candidate; fewer iterations did not improve any of the four overall-P95 groups. All three arms install 64/64 first queues at tick 1 across these groups. This is development evidence, not a new retained-data result. Values are copied from the immutable development summary and independently replayed diagnosis; raw work and installation counts are cross-checked. The original replay-script failure and failed admission remain archived. No interval or hardware-deadline guarantee is inferred.\n")
    files.append(caption)
    record=out.with_suffix(".provenance.json")
    record.write_text(json.dumps(provenance|{"rendered":True,"rendering":{"palette":"mist","font":"Heros Figure","matplotlib":matplotlib.__version__},
        "artifacts":{path.name:digest(path) for path in files}},indent=2,allow_nan=False)+"\n")
    return files+[record]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid",type=Path,default=HERE/"initial_grid")
    parser.add_argument("--out",type=Path,default=ROOT/"presentation/supplementary/initialization_development")
    parser.add_argument("--data-only",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args();points,provenance=load_verified(args.grid)
    if args.check_only:print(json.dumps({"verified":True,"groups":len(points),"admitted":False}))
    else:
        for path in (data_artifacts if args.data_only else draw)(points,provenance,args.grid,args.out):print(path)

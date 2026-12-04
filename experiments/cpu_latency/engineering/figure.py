"""Three-panel descriptive CPU-attribution figure, after complete paired audit.

No solver or new timing. No confidence intervals from repeated observations.
PDF is opt-in; ordinary rendering produces PNG/SVG only. Tests need not render.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import platform

from . import compare as comparison
from . import report as attribution
from .profile import ROOT, HERE, digest, read, write

MODES = ("full","previous_paces","paces")
LABELS = {"full":"Full scan","previous_paces":"Previous PACES","paces":"PACES"}
PROFILES = ("before","after")
PROFILE_LABELS = {"before":"Before affinity exclusion","after":"After affinity exclusion"}
PASSES = tuple(range(1,7))


def finite(value):
    if not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError("Every plotted value must be finite; no silent omission")
    return float(value)


def table_rows(proof):
    """Keep 48 labeled observations / 24 distinct inputs and all six passes."""
    if proof["paired_requests"] != 1728 or not all(proof["registration_equality"].values()):
        raise ValueError("Complete registered paired comparison is required")
    native, spans, p95 = [],[],[]
    groups = defaultdict(list)
    seen = set()
    case_inputs = {}
    for pair in proof["all_pairs"]:
        key = tuple(pair[k] for k in ("pass","fixture","mode","kind"))
        if (key in seen or pair["pass"] not in PASSES or pair["mode"] not in MODES or
                pair["kind"] not in ("plain","instrumented")):
            raise ValueError("Duplicate or unexpected figure observation")
        seen.add(key)
        case = pair["case_id"]
        if case in case_inputs and case_inputs[case] != pair["input_sha256"]:
            raise ValueError("Complete input changed across repeats")
        case_inputs[case] = pair["input_sha256"]
        if pair["kind"] != "instrumented":
            continue
        selected = [(name,value) for name,value in pair["phases"].items()
                    if name.startswith("sqp.") and name.endswith(".solve")]
        if len(selected) != 1:
            raise ValueError("This figure requires the complete single-solve native SQP population")
        label,value = selected[0]
        for profile in PROFILES:
            phase = value[profile]
            if (phase is None or phase["calls"] != 1 or phase["errors"] or
                    not phase["pmu_metrics"]["usable"] or not phase["pmu"]["usable_fraction"]):
                raise ValueError("Unusable native PMU observation; preserve evidence instead of filtering")
            cpu,cpi = finite(phase["thread_cpu_ms"]),finite(phase["pmu_metrics"]["cpi"])
            if cpu <= 0 or cpi <= 0:
                raise ValueError("Native CPU time and CPI must be positive")
            row = {"profile":profile,"mode":pair["mode"],"case_id":case,
                "input_sha256":pair["input_sha256"],"pass":pair["pass"],"native_phase":label,
                "thread_cpu_ms":cpu,"cpi":cpi,
                "instructions":finite(phase["pmu_metrics"]["instructions"]),
                "cycles":finite(phase["pmu_metrics"]["cycles"]),
                "pmu_running_fraction":finite(phase["pmu"]["running_fraction"])}
            native.append(row)
            groups[(pair["mode"],case,profile)].append(row)
    if (len(seen) != 1728 or len(case_inputs) != 48 or len(set(case_inputs.values())) != 24 or
            set(Counter(case_inputs.values()).values()) != {2}):
        raise ValueError("Expected 48 archived case observations containing 24 duplicated complete inputs")
    expected = {(mode,case,profile) for mode in MODES for case in case_inputs for profile in PROFILES}
    if set(groups) != expected or len(native) != 1728:
        raise ValueError("All 864 native observations from each profile must be retained")
    for mode in MODES:
        for case in sorted(case_inputs):
            row = {"mode":mode,"case_id":case,"input_sha256":case_inputs[case],"repeats":6}
            for profile in PROFILES:
                values = groups[(mode,case,profile)]
                if len(values) != 6 or {v["pass"] for v in values} != set(PASSES):
                    raise ValueError("Six complete native repeats required for every case and arm")
                cpu = [v["thread_cpu_ms"] for v in values]
                row.update({profile+"_min_cpu_ms":min(cpu),profile+"_max_cpu_ms":max(cpu),
                            profile+"_cpu_span_percent":100*(max(cpu)/min(cpu)-1)})
            spans.append(row)
    for pass_id in PASSES:
        rows = [p for p in proof["all_pairs"] if (p["pass"],p["mode"],p["kind"]) == (pass_id,"paces","plain")]
        if len(rows) != 48 or {p["case_id"] for p in rows} != set(case_inputs):
            raise ValueError("Every no-wrapper replay pass requires all 48 archived observations")
        row = {"pass":pass_id,"observations":48,"distinct_complete_inputs":24}
        for profile in PROFILES:
            values = [finite(p[profile+"_wall_ms"]) for p in rows]
            if min(values) < 0:
                raise ValueError("Negative latency")
            row[profile+"_plain_replay_p95_ms"] = attribution.stats(values)["p95"]
            row[profile+"_plain_replay_max_ms"] = max(values)
            row[profile+"_above_5_ms"] = sum(v>5 for v in values)
        p95.append(row)
    return {"cpu_span":spans,"native_cpi":native,"plain_replay":p95}


def verify_worker_completion(directory,registered,summary):
    """Recheck archived startup/shutdown contracts, without loading a solver."""
    setup,complete = read(directory/"setup.json"),read(directory/"completion.json")
    expected = {mode+"/"+kind for mode in MODES for kind in ("plain","instrumented")}
    if (set(setup) != expected or set(complete["workers"]) != expected or
            complete["submitted_requests"] != 1728 or complete["failures"] or
            summary["requests"] != 1728 or summary["expected_requests"] != 1728 or
            summary["numerical_failures"]):
        raise ValueError("Incomplete worker/call census or retained numerical failure")
    runtime_fields = ("target","manifest_sha256","library_hashes")
    reference = None
    for name in sorted(expected):
        start,end = setup[name],complete["workers"][name]
        if not start["ok"] or not end["ok"]:
            raise ValueError("Every worker must finish its runtime/options audit")
        start,end = start["result"],end["result"]
        if start["options"] != end["options"] or start["affinity"] != registered["affinity"]:
            raise ValueError("Worker options or registered affinity changed")
        a,b = [{k:value["runtime"][k] for k in runtime_fields} for value in (start,end)]
        if a != b or a["target"] != "AVX" or not all(a["library_hashes"].values()):
            raise ValueError("Worker backend runtime changed")
        if reference is not None and a != reference:
            raise ValueError("The six workers must use the same AVX runtime")
        reference = a
    return reference


def load_verified(before,after):
    before,after = Path(before).resolve(),Path(after).resolve()
    runtimes = []
    for directory in (before,after):
        for name in ("registration.json","summary.json","completion.json","setup.json","observations.jsonl.gz"):
            if not (directory/name).is_file():
                raise FileNotFoundError("Complete evidence required; no figure written: "+str(directory/name))
        registered,summary = read(directory/"registration.json"),read(directory/"summary.json")
        if not all(summary.get(k) is True for k in ("numerically_valid","sources_unchanged","options_unchanged")):
            raise ValueError("Numerical/source/solver-option gates must all pass before plotting")
        runtimes.append(verify_worker_completion(directory,registered,summary))
        if len(registered["sources"]) != 160:
            raise ValueError("Expected the frozen 160 numerical sources")
        for name,expected in registered["sources"].items():
            if digest(ROOT/name) != expected:
                raise ValueError("Frozen numerical source changed: "+name)
        for name,expected in registered["engineering_sources"].items():
            if digest(HERE/name) != expected:
                raise ValueError("Frozen profiling source changed: "+name)
    if runtimes[0] != runtimes[1]:
        raise ValueError("Backend binaries differ across profiling interventions")
    proof = comparison.compare(before,after)
    tables = table_rows(proof)
    provenance = {"scope":"Descriptive engineering replay under documented current-user background-thread affinity exclusion, not physical first-tick delivery or hard isolation",
        "complete_paired_requests":1728,"native_observations_per_profile":864,
        "archived_case_observations_per_method":48,"distinct_complete_inputs":24,
        "case_by_arm_repeat_groups":144,"distinct_complete_input_by_arm_combinations":72,
        "independence":"Nominal/gust first observations duplicate complete inputs; six passes are repeats. No independent-sample confidence intervals.",
        "selection":"All three methods, both profiles, all 48 archived observations and all six passes; no tail/PMU filtering",
        "registration_equality":proof["registration_equality"],
        "worker_runtime":runtimes[0],
        "source_files":{profile:{name:{"path":str(directory/name),"sha256":digest(directory/name)}
             for name in ("registration.json","summary.json","completion.json","setup.json","observations.jsonl.gz")}
             for profile,directory in (("before",before),("after",after))},
        "figure_source_sha256":digest(__file__),"comparison_source_sha256":digest(comparison.__file__),
        "attribution_source_sha256":digest(attribution.__file__),
        "comparison_protocol_sha256":digest(HERE/"comparison_protocol.md"),
        "numeric_source_hashes":read(before/"registration.json")["sources"],
        "environment_note":"Actual affinity application/restoration is documented separately; root/system and other-user workloads remain unconstrained"}
    return tables,provenance


def export_tables(tables,out):
    paths = []
    for name,rows in tables.items():
        path = out.with_name(out.name+"_"+name).with_suffix(".csv")
        with path.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        paths.append(path)
    return paths


def draw(tables,provenance,out,*,pdf=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type
    theme = PALETTES["mist"]
    colors = {"before":theme["flight"],"after":theme["full"]}
    styles = {"full":"-","previous_paces":(0,(4,2)),"paces":(0,(1,1.5))}
    set_type()
    with plt.rc_context({"text.color":theme["ink"],"axes.labelcolor":theme["ink"],
                         "axes.unicode_minus":False,"svg.fonttype":"path","svg.hashsalt":"cpu-affinity-attribution"}):
        fig,axes = plt.subplots(1,3,figsize=(7.1,2.7))
        fig.subplots_adjust(left=.073,right=.99,bottom=.235,top=.76,wspace=.41)
        for ax in axes:
            ax.spines[["top","right"]].set_visible(False)
            for side in ("left","bottom"):
                ax.spines[side].set_color(theme["guide"]);ax.spines[side].set_linewidth(.55)
            ax.tick_params(length=2.4,width=.55,colors=theme["text2"],labelsize=7)
            ax.grid(axis="y",color=theme["grid"],linewidth=.4);ax.set_axisbelow(True)
        ax = axes[0]
        for i,mode in enumerate(MODES):
            points = [r for r in tables["cpu_span"] if r["mode"] == mode]
            for j,row in enumerate(points):
                jitter = ((j*17)%48-23.5)/47*.13
                xs = [i-.145+jitter,i+.145+jitter]
                ys = [row[p+"_cpu_span_percent"] for p in PROFILES]
                ax.plot(xs,ys,color=theme["guide"],alpha=.45,lw=.35,zorder=1)
                for x,y,p in zip(xs,ys,PROFILES):
                    ax.scatter([x],[y],s=6.5,color=colors[p],alpha=.78,linewidths=0,zorder=2)
            for p,offset in (("before",-.145),("after",.145)):
                median = attribution.stats(r[p+"_cpu_span_percent"] for r in points)["p50"]
                ax.plot([i+offset-.082,i+offset+.082],[median,median],color=colors[p],lw=1.4,zorder=3)
        ax.set_xticks(range(3),["Full\nscan","Previous\nPACES","PACES"])
        ax.set_xlim(-.4,2.4);ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylabel("Native SQP CPU span (%)")
        ax.set_title("(a) Repeat-to-repeat variation",loc="left",fontsize=8)
        ax = axes[1]
        for mode in MODES:
            for profile in PROFILES:
                values = sorted(r["cpi"] for r in tables["native_cpi"] if (r["mode"],r["profile"]) == (mode,profile))
                ax.step(values,[(i+1)/len(values) for i in range(len(values))],where="post",
                        color=colors[profile],ls=styles[mode],lw=1.05)
        ax.set_ylim(0,1.02);ax.set_yticks([0,.5,1]);ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel("Native SQP CPI");ax.set_ylabel("Empirical CDF")
        ax.set_title("(b) Cycles per instruction",loc="left",fontsize=8)
        ax.legend(handles=[Line2D([],[],color=theme["text2"],ls=styles[m],lw=1.05,label=LABELS[m]) for m in MODES],
                  loc="lower right",frameon=False,fontsize=6.1,handlelength=2.2,labelspacing=.35,borderaxespad=.1)
        ax = axes[2]
        for profile,marker in (("before","o"),("after","s")):
            ax.plot(PASSES,[r[profile+"_plain_replay_p95_ms"] for r in tables["plain_replay"]],
                    color=colors[profile],marker=marker,markersize=3.1,lw=1.1)
        ax.axhline(5,color=theme["text2"],lw=.7,ls=(0,(3,2)),zorder=0)
        ax.text(.03,5.045,"5 ms",transform=ax.get_yaxis_transform(),fontsize=6.6,color=theme["text2"])
        high = max(5.5,max(r[p+"_plain_replay_p95_ms"] for r in tables["plain_replay"] for p in PROFILES)*1.08)
        ax.set_ylim(0,high);ax.set_xlim(.8,6.2);ax.set_xticks(PASSES);ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("Replay pass");ax.set_ylabel("PACES replay P95 (ms)")
        ax.set_title("(c) No-wrapper first-input replay",loc="left",fontsize=8)
        fig.legend(handles=[Line2D([],[],color=colors[p],lw=1.4,marker=marker,markersize=3.2,label=PROFILE_LABELS[p])
                           for p,marker in (("before","o"),("after","s"))],
                   loc="upper center",bbox_to_anchor=(.53,.98),ncol=2,frameon=False,fontsize=7,
                   columnspacing=2.5,handlelength=2.5)
        fig.text(.5,.02,"Engineering replay · 48 first observations (24 distinct inputs) · all six passes retained",
                 ha="center",va="bottom",fontsize=6.2,color=theme["text2"])
        paths=[]
        for suffix in ((".png",".svg",".pdf") if pdf else (".png",".svg")):
            path=out.with_suffix(suffix)
            metadata = {"Date":None} if suffix==".svg" else {"CreationDate":None,"ModDate":None} if suffix==".pdf" else {}
            fig.savefig(path,dpi=400,facecolor="white",metadata=metadata)
            paths.append(path)
        plt.close(fig)
    provenance["rendering"]={"matplotlib":matplotlib.__version__,"python":platform.python_version(),
        "palette":"mist","palette_source_sha256":digest(ROOT/"figure_source/publication/palette.py"),
        "type_source_sha256":digest(ROOT/"figure_source/publication/type_style.py"),
        "font_sha256":{name:digest(ROOT/"figure_source/publication/fonts"/name)
                       for name in ("herosfigure-regular.ttf","herosfigure-bold.ttf")}}
    return paths


CAPTION = """Engineering replay under documented current-user background-thread affinity exclusion.
(a) Native SQP thread-CPU span, 100 × (maximum/minimum − 1), across six repeats
of each archived case observation; thin lines pair profiles and short bars show
descriptive medians. Each method retains 48 labeled observations containing 24
distinct complete numerical inputs. (b) Empirical CDFs retain all 288 native SQP
calls per method and profile (864 per profile); colors indicate profiles and
line styles indicate methods. Generic cache events are not plotted or renamed
as L3 misses. (c) Ordinary, unwrapped PACES replay P95 for all 48 cycle-0
observations in each of six passes; the 5 ms line is a reference, not physical
first-command installation evidence. Instrumented end-to-end timings do not
enter panel (c). Repeats and duplicated nominal/gust inputs are not independent
samples; no independent-sample confidence interval is asserted. The numerical
algorithm, constraints, accuracy, backend, complete outputs and schedule remain
fixed. This is not hard/system-wide isolation or a new algorithmic gain.
"""


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before",type=Path,required=True);p.add_argument("--after",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data-only",action="store_true",help="Validate and export CSV/provenance without rendering")
    p.add_argument("--pdf",action="store_true",help="Explicitly also render PDF after artifact authorization")
    args=p.parse_args()
    before,after,out=args.before.resolve(),args.after.resolve(),args.out.resolve()
    if out.is_relative_to(before) or out.is_relative_to(after):
        raise ValueError("Keep figure artifacts outside either source archive")
    tables,provenance=load_verified(before,after)
    out.parent.mkdir(parents=True,exist_ok=True)
    paths=export_tables(tables,out)
    caption=out.with_suffix(".caption.txt");caption.write_text(CAPTION);paths.append(caption)
    if not args.data_only:
        paths+=draw(tables,provenance,out,pdf=args.pdf)
    provenance["artifacts"]={path.name:digest(path) for path in paths}
    write(out.with_suffix(".provenance.json"),provenance)
    print(json.dumps({"artifacts":[str(path) for path in paths],"rendered":not args.data_only},indent=2))


if __name__=="__main__":
    main()

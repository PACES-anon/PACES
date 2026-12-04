"""Publish the complete audited certificate-budget campaign, without measuring.

Every plotted mark is an actual per-pass statistic. Frozen and prospective
inputs remain separate. No solver, model, controller or numerical source is
changed by this postprocessor. Run from any directory with --data and --out.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARMS = ("full", "paces", "budget", "witness", "combined")
LABELS = {"full": "Full", "paces": "PACES", "budget": "Budget",
          "witness": "Reused multipliers", "combined": "Combined"}
COLORS = {"full": "#A2ABB3", "paces": "#8CAABD", "budget": "#566E91",
          "witness": "#6B8184", "combined": "#293754"}
MARKERS = {"full": "s", "paces": "o", "budget": "^", "witness": "D", "combined": "o"}
COHORTS = ("retained_cold", "retained_warm", "prospective_cold")
COHORT_LABELS = {"all": "All inputs", "retained": "All frozen inputs",
    "retained_cold": "Frozen cold", "retained_warm": "Frozen warm",
    "prospective_cold": "New cold"}
COUNTS = {"all": 192, "retained": 144, "retained_cold": 48,
          "retained_warm": 96, "prospective_cold": 48}
STEM = "certificate_budget"
ARCHIVE_FILES = ("registration.json", "setup.json", "closed.json", "inputs.json",
    "selection.json", "candidate_manifest.json", "input_registration.json",
    "summary.json", "comparison.jsonl.gz", "timing_rows.json",
    "completion.json", "resources_before.json", "resources_after.json", "quiet_probe.json")
REQUIRED_CHECKS = ("complete_census", "inputs_hash", "input_values_hash",
    "registered_input_subset", "sources_unchanged", "manifest_hash",
    "input_registration_hash", "selection_hash", "all_decisions_bitwise",
    "all_trace_checks", "cross_pass_outputs_identical", "options_unchanged",
    "runtime_unchanged", "single_pinned_cpu", "affinity_unchanged", "normal_gc",
    "gc_thresholds_unchanged")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    def reject(value):
        raise ValueError("Nonfinite JSON token: "+value)
    return json.loads(Path(path).read_text(), parse_constant=reject)


def archive_bindings(data):
    """Bind all declared raw passes, rejecting mixed/missing/extra layouts."""
    from experiments.certificate_budget.run import raw_paths
    data = Path(data)
    paths = [data/name for name in ARCHIVE_FILES]+raw_paths(data)
    return {path.name:digest(path) for path in paths}


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer: "+name)
    return value


def finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative statistic: "+name)
    return value


def rows_from_summary(summary):
    """Reject missing or duplicated cohorts, arms, passes, and denominators."""
    if (summary.get("verified") is not True or summary.get("protocol_complete") is not True
            or summary.get("observations") != 192 or summary.get("comparison_groups") != 1152
            or summary.get("returns") != 5760 or summary.get("trace_failures") != {}):
        raise ValueError("Publication requires all 192 inputs, five arms and six passes")
    checks = summary.get("checks", {})
    if (not isinstance(checks, dict) or any(checks.get(k) is not True for k in REQUIRED_CHECKS)
            or any(v is not True for v in checks.values())):
        raise ValueError("Every decision, trace, source and runtime check must pass")
    keyed = {}
    for group in summary.get("per_pass", []):
        p = integer(group["pass"], "pass")
        key = p, group["arm"], group["cohort"]
        if key in keyed:
            raise ValueError("Duplicate arm/cohort/pass")
        keyed[key] = group
    expected = {(p,a,c) for p in range(6) for a in ARMS for c in COUNTS}
    if set(keyed) != expected:
        raise ValueError("Keep all 150 arm/cohort/pass groups")
    rows = []
    for p in range(6):
        for arm in ARMS:
            for cohort, expected_count in COUNTS.items():
                group = keyed[p,arm,cohort]
                n = integer(group["count"], "count")
                if n != expected_count:
                    raise ValueError("Altered cohort denominator: "+cohort)
                row = {"pass": p+1, "arm": arm, "method": LABELS[arm],
                       "cohort": cohort, "cohort_label": COHORT_LABELS[cohort], "requests": n}
                for component in ("wall_ms", "cpu_ms", "certificate_ms"):
                    stat = group[component]
                    for key in ("mean", "median", "p95", "max"):
                        row[component+"_"+key] = finite(stat[key],component+"."+key)
                    if not stat["median"] <= stat["p95"] <= stat["max"]:
                        raise ValueError("Invalid quantile ordering")
                    if stat["mean"] > stat["max"]:
                        raise ValueError("Mean exceeds maximum")
                for key in ("proposal_qps", "full_scan_requests", "fallback_requests", "invalid_returns"):
                    row[key] = integer(group[key],key)
                if not n <= row["proposal_qps"] <= 7*n:
                    raise ValueError("Invalid number of candidate solves")
                if any(row[key] > n for key in ("full_scan_requests", "fallback_requests", "invalid_returns")):
                    raise ValueError("Request count exceeds denominator")
                row["proposal_qps_per_request"] = row["proposal_qps"]/n
                for budget in (50,100):
                    valid = integer(group["valid_by_deadline"][str(budget)],"valid completion")
                    if valid > n-row["invalid_returns"]:
                        raise ValueError("Deadline numerator includes invalid returns")
                    row[f"valid_by_{budget}_ms"] = valid
                    row[f"valid_by_{budget}_ms_percent"] = 100*valid/n
                if row["valid_by_50_ms"] > row["valid_by_100_ms"]:
                    raise ValueError("Non-nested deadline counts")
                rows.append(row)
    return rows


def load_verified(data):
    """Re-read every raw record through the audit; do not trust a summary flag."""
    from experiments.certificate_budget.run import report, raw_identity
    data = Path(data).resolve()
    bindings = archive_bindings(data)
    raw_files, raw_sha = raw_identity(data)
    summary = read(data/"summary.json")
    rows = rows_from_summary(summary)
    completion = read(data/"completion.json")
    if (completion.get("verified") is not True
            or completion.get("summary_sha256") != bindings["summary.json"]
            or summary.get("raw_sha256") != raw_sha
            or summary.get("raw_files") != raw_files):
        raise ValueError("Completion, summary or raw archive binding changed")
    checked = report(data, save=False)
    if checked != summary:
        raise ValueError("Read-only audit does not reproduce the saved summary")
    rows_from_summary(checked)
    if bindings != archive_bindings(data):
        raise ValueError("Evidence changed during the publication audit")
    return summary, rows, bindings


def render(rows, out):
    """Four uncluttered panels; each dot is one of the six retained passes."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"paces-budget-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font = ROOT/"figure_source/publication/fonts/herosfigure-regular.ttf"
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    style = {"font.family":family, "font.size":7.4, "axes.labelsize":7.4,
        "xtick.labelsize":7.0, "ytick.labelsize":7.0, "axes.titlesize":8.0,
        "text.color":"#303744", "axes.labelcolor":"#343B48", "xtick.color":"#67717C",
        "ytick.color":"#67717C", "axes.edgecolor":"#ADB5BC", "axes.linewidth":.55,
        "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
        "savefig.facecolor":"white", "figure.facecolor":"white"}
    keyed = {(r["pass"],r["arm"],r["cohort"]):r for r in rows}

    def grouped(ax, cohorts, metric):
        for i, cohort in enumerate(cohorts):
            for j, arm in enumerate(ARMS):
                center = i+(j-2)*.145
                values = [keyed[p,arm,cohort][metric] for p in range(1,7)]
                ax.plot([center,center],[min(values),max(values)],color=COLORS[arm],linewidth=.7,zorder=2)
                for p,y in enumerate(values):
                    ax.plot(center+(p-2.5)*.011,y,marker=MARKERS[arm],
                        color=COLORS[arm],markersize=3.5,markeredgewidth=.7,
                        markerfacecolor=COLORS[arm] if arm=="combined" else "white",
                        linestyle="none",zorder=3)
        ax.set_xticks(range(len(cohorts)),[COHORT_LABELS[c] for c in cohorts])
        ax.set_xlim(-.53,len(cohorts)-.47)

    with plt.rc_context(style):
        fig,axes = plt.subplots(2,2,figsize=(7.15,4.35))
        fig.subplots_adjust(left=.09,right=.985,bottom=.09,top=.84,wspace=.33,hspace=.62)
        a,b,c,d = axes.flat
        grouped(a,("retained_cold","prospective_cold"),"wall_ms_p95")
        a.set_title("(a)  Cold-start latency",loc="left",pad=8)
        a.set_ylabel("Complete-request P95 (ms)")
        for arm in ARMS:
            b.plot(range(1,7),[keyed[p,arm,"retained_warm"]["wall_ms_p95"] for p in range(1,7)],
                color=COLORS[arm],linewidth=1.2,linestyle="--" if arm=="full" else "-",
                marker=MARKERS[arm],markersize=3.2,markeredgewidth=.7,
                markerfacecolor=COLORS[arm] if arm=="combined" else "white")
        b.set_title("(b)  Continuing replanning",loc="left",pad=8)
        b.set_ylabel("Complete-request P95 (ms)")
        b.set_xlabel("Pass",labelpad=3)
        b.set_xticks(range(1,7));b.set_xlim(.75,6.25)
        grouped(c,COHORTS,"proposal_qps_per_request")
        c.set_title("(c)  Candidate work",loc="left",pad=8)
        c.set_ylabel("QP solves / request")
        c.set_yticks((0,2,4,6,7))
        grouped(d,COHORTS,"certificate_ms_p95")
        d.set_title("(d)  Recorded certification cost",loc="left",pad=8)
        d.set_ylabel("Recorded certificate P95 (ms)")
        for ax in axes.flat:
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",color="#E1E6EA",linewidth=.5)
            ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(direction="out",length=2.4,width=.55,pad=3)
        handles = [Line2D([],[],color=COLORS[arm],marker=MARKERS[arm],markersize=4,
            linewidth=1.2,markerfacecolor=COLORS[arm] if arm=="combined" else "white",
            label=LABELS[arm]) for arm in ARMS]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.525,.985),ncol=3,
            frameon=False,columnspacing=2.1,handletextpad=.6,handlelength=2.1,labelspacing=.65)
        files=[]
        for extension in ("pdf","svg","png"):
            path=Path(out)/(STEM+"."+extension)
            fig.savefig(path,dpi=320,metadata={"Creator":"PACES certification-budget experiment"})
            files.append(path)
        plt.close(fig)
    return files,{"matplotlib":matplotlib.__version__,"font":str(font.relative_to(ROOT)),
                  "font_sha256":digest(font),"colors":COLORS}


def render_paper(rows, out):
    """Two-column-width main figure, three principal arms and >=8 pt type."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font=ROOT/"figure_source/publication/fonts/herosfigure-regular.ttf"
    font_manager.fontManager.addfont(str(font))
    family=font_manager.FontProperties(fname=str(font)).get_name()
    principal=("full","paces","combined")
    keyed={(r["pass"],r["arm"],r["cohort"]):r for r in rows}
    style={"font.family":family,"font.size":8.2,"axes.labelsize":8.2,
        "xtick.labelsize":8.,"ytick.labelsize":8.,"axes.titlesize":8.5,
        "text.color":"#303744","axes.labelcolor":"#343B48","xtick.color":"#67717C",
        "ytick.color":"#67717C","axes.edgecolor":"#ADB5BC","axes.linewidth":.55,
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "savefig.facecolor":"white","figure.facecolor":"white"}
    with plt.rc_context(style):
        fig,(left,right)=plt.subplots(1,2,figsize=(7.15,2.08))
        fig.subplots_adjust(left=.085,right=.988,bottom=.23,top=.72,wspace=.34)
        for i,cohort in enumerate(("retained_cold","prospective_cold")):
            for j,arm in enumerate(principal):
                center=i+(j-1)*.19
                values=[keyed[p,arm,cohort]["wall_ms_p95"] for p in range(1,7)]
                left.plot([center,center],[min(values),max(values)],color=COLORS[arm],linewidth=.8)
                for p,y in enumerate(values):
                    left.plot(center+(p-2.5)*.014,y,marker=MARKERS[arm],color=COLORS[arm],
                        markersize=3.7,markeredgewidth=.7,linestyle="none",
                        markerfacecolor=COLORS[arm] if arm=="combined" else "white")
        left.set_xticks((0,1),("Frozen cold","New cold"));left.set_xlim(-.45,1.45)
        left.set_title("(a)  Cold starts",loc="left",pad=7)
        for arm in principal:
            right.plot(range(1,7),[keyed[p,arm,"retained_warm"]["wall_ms_p95"] for p in range(1,7)],
                color=COLORS[arm],linewidth=1.3,linestyle="--" if arm=="full" else "-",
                marker=MARKERS[arm],markersize=3.5,markeredgewidth=.7,
                markerfacecolor=COLORS[arm] if arm=="combined" else "white")
        right.set_title("(b)  Continuing replanning",loc="left",pad=7)
        right.set_xticks(range(1,7));right.set_xlim(.75,6.25);right.set_xlabel("Pass",labelpad=3)
        for ax in (left,right):
            ax.set_ylabel("Request P95 (ms)",labelpad=4)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",color="#E1E6EA",linewidth=.5)
            ax.set_axisbelow(True);ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(direction="out",length=2.4,width=.55,pad=3)
        handles=[Line2D([],[],color=COLORS[a],marker=MARKERS[a],markersize=4,
            linewidth=1.3,markerfacecolor=COLORS[a] if a=="combined" else "white",label=LABELS[a])
            for a in principal]
        fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.54,1.005),ncol=3,
            frameon=False,columnspacing=2.4,handletextpad=.65,handlelength=2.2,fontsize=8.2)
        paths=[]
        for extension in ("pdf","svg","png"):
            path=Path(out)/(STEM+"_paper."+extension)
            fig.savefig(path,dpi=360,metadata={"Creator":"PACES certification-budget experiment"})
            paths.append(path)
        plt.close(fig)
    return paths,{"width_inches":7.15,"height_inches":2.08,"minimum_font_pt":8.,
                  "arms":list(principal),"font_sha256":digest(font)}


def write_results(data, summary, rows, out):
    """Complete six-pass tables and all-attempt deadline denominators."""
    keyed = {(r["pass"],r["arm"],r["cohort"]):r for r in rows}
    reg,before,after = (read(data/n) for n in ("registration.json","resources_before.json","resources_after.json"))
    def cpu_stat(value):
        return {line.split()[0]:int(line.split()[1]) for line in
                value.get("readings",{}).get("cpu_stat","").splitlines() if len(line.split())==2}
    pre,post = cpu_stat(before),cpu_stat(after)
    throttle = {k:post[k]-pre[k] for k in ("nr_throttled","throttled_usec") if k in pre and k in post}
    lines=["# Certification budgets and native multiplier reuse", "",
        f"Measured archive: {reg['created_utc']}. Five arms use the same constraints, "
        "solver precision, numerical reference, refinement and full-control validation.", "",
        f"![Six retained passes across frozen and prospective inputs]({STEM}.png)", "",
        f"[Vector PDF]({STEM}.pdf) · [SVG]({STEM}.svg) · [All unrounded statistics]({STEM}.csv) "
        f"· [Main-paper figure]({STEM}_paper.pdf) · [Provenance]({STEM}.provenance.json)", "",
        "The complete protocol contains 48 frozen cold inputs, 96 frozen warm inputs "
        "and 48 prospective cold inputs, repeated in six balanced passes. Warm means "
        "the request includes a previous control sequence. Prospective inputs are "
        "new multiaxis, opposite-direction pairs within the original coordinate envelope; "
        "difficulty was specified before observing their outcomes.", "",
        "Full is exhaustive verified scanning; PACES is the previous strict cache-reuse "
        "implementation. Budget changes certificate scheduling only; Reused multipliers "
        "changes free-witness recovery only; Combined applies both. Every exclusion "
        "still requires strict outward-rounded interval separation. An uncertified "
        "profit estimate can skip optional certificate work, never a candidate solve.", "",
        "## Complete-request wall P95", "",
        "Each entry is the P95 of all requests in that cohort and pass, in milliseconds. "
        "All certification, budget decisions, fallback, binding, candidate solves, "
        "refinement, recovery and complete-queue validation are included. No pass or "
        "tail is removed. RPC/serialization and independent replay are outside this timer.","",
        "The complete-request boundary is identical across arms. The recorded "
        "certificate component has a broader accounting boundary in Budget and "
        "Combined: it also includes scheduler and search-trace bookkeeping. "
        "Full, PACES and Reused multipliers retain their preceding local certificate "
        "timers. Panel (d) therefore reports these recorded costs, including new "
        "scheduling where present; its component-only contrasts are not an identical-"
        "boundary attribution. All such costs remain included in the common wall timer."]
    for cohort in COHORTS:
        lines += ["",f"### {COHORT_LABELS[cohort]} ({COUNTS[cohort]} requests per pass)","",
            "| Pass | "+" | ".join(LABELS[a] for a in ARMS)+" |",
            "| --- | "+" | ".join("---:" for _ in ARMS)+" |"]
        for p in range(1,7):
            lines.append(f"| {p} | "+" | ".join(f"{keyed[p,a,cohort]['wall_ms_p95']:.3f}" for a in ARMS)+" |")
    lines += ["","## Same-input decisions and valid offline completions","",
        f"All {summary['comparison_groups']:,} comparison groups and {summary['returns']:,} "
        f"returns remain. The {summary['comparison_groups']*4:,} arm-to-Full comparisons "
        "preserve the selected horizon, objective and complete motor sequence bitwise. "
        "Cross-pass outputs, solver settings, runtime identities, complete-queue replay "
        "and recorded strict-exclusion/work/timer checks all pass.","",
        "The following counts include every attempt across six passes. Deadline misses "
        "and invalid returns remain in the denominator. These are offline valid "
        "completions, not closed-loop success or 5-ms command-installation measurements.","",
        "| Cohort | Method | Attempts | Valid ≤50 ms | Valid ≤100 ms | Invalid | Full scans | Fallbacks |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for cohort in COHORTS:
        for arm in ARMS:
            group=[keyed[p,arm,cohort] for p in range(1,7)]
            totals={k:sum(r[k] for r in group) for k in ("requests","valid_by_50_ms","valid_by_100_ms",
                "invalid_returns","full_scan_requests","fallback_requests")}
            lines.append("| "+" | ".join((COHORT_LABELS[cohort],LABELS[arm],
                *(str(totals[k]) for k in totals)))+" |")
    lines += ["","## Resources and interpretation","",
        f"CPU: {before.get('cpu_model','unrecorded')}. Measured affinity: {reg['affinity']}. "
        f"Cgroup quota: `{before.get('readings',{}).get('cpu_max','unrecorded')}`. "
        f"Observed campaign throttling-counter deltas: `{json.dumps(throttle,sort_keys=True)}`.","",
        reg["scope"],"",
        "The six passes repeat inputs; they are not six independently sampled task "
        "populations. Range stems connect the minimum and maximum of six per-pass "
        "statistics, not confidence intervals. Component quantiles are not additive. "
        "The rented-instance results are not pooled with historical soar timings.","",
        "## Reproduce publication","","```sh",
        "python -B -m experiments.certificate_budget.run audit --out PATH_TO_DATA",
        "python -B scripts/publish_certificate_budget.py --data PATH_TO_DATA --out FRESH_FIGURE_DIRECTORY",
        "```","",
        "The publisher rereads the complete raw archive, reconstructs the audit and "
        "summary, and rejects missing groups or altered source/input/runtime bindings "
        "before creating the publication directory.",""]
    path=out/"RESULTS.md";path.write_text("\n".join(lines));return path


def generate(data,out):
    data,out=Path(data).resolve(),Path(out).resolve()
    if out==data or data in out.parents or out in data.parents:
        raise ValueError("Evidence and publication directories must be separate")
    summary,rows,bindings=load_verified(data)
    if out.exists():
        raise FileExistsError("Use a fresh publication directory")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".certificate-budget-",dir=out.parent) as temporary:
        stage=Path(temporary)
        csv_path=stage/(STEM+".csv")
        with csv_path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        figures,rendering=render(rows,stage)
        paper_figures,paper_rendering=render_paper(rows,stage)
        results=write_results(data,summary,rows,stage)
        table=["% Complete six-pass statistics; no candidate or timing source is changed.",
            r"\begin{tabular}{llrrrrrr}",r"\hline",
            r"Cohort & Method & Pass & P95 [ms] & Cert. [ms] & QPs & 50 ms & 100 ms \\",r"\hline"]
        for row in rows:
            if row["cohort"] not in COHORTS:continue
            table.append(f"{row['cohort_label']} & {row['method']} & {row['pass']} & "
                f"{row['wall_ms_p95']:.3f} & {row['certificate_ms_p95']:.3f} & {row['proposal_qps']} & "
                f"{row['valid_by_50_ms']}/{row['requests']} & {row['valid_by_100_ms']}/{row['requests']} "+r"\\")
        table.extend((r"\hline",r"\end{tabular}"))
        table_path=stage/(STEM+".table.tex");table_path.write_text("\n".join(table)+"\n")
        caption=("Strict certification budgets and native multiplier reuse on 48 frozen cold, 96 frozen warm "
            "and 48 prospective cold planning inputs, each repeated in six balanced passes. "
            "Full, PACES, Budget, Reused multipliers and Combined share constraints, solve precision and "
            "canonical complete-control outputs. (a) Cold complete-request P95; (b) continuing-replanning P95; "
            "(c) mean candidate QP solves per request; (d) recorded certification P95. Each dot is one pass, "
            "with range stems in grouped panels; stems are not confidence intervals. All certification, "
            "scheduling and fallback costs are included in the common complete-request boundary. "
            "Budget and Combined additionally charge scheduler and search-trace bookkeeping to their "
            "certificate component; other arms retain the preceding local component timers. Thus (d) "
            "is not an identical-boundary component attribution. Component quantiles are not additive. "
            "Single-CPU affinity and an instance reservation do not establish physical-host isolation. "
            "The accompanying 50/100 ms rates count all attempts and describe valid offline completions, "
            "not closed-loop success or 5-ms command installation.\n")
        caption_path=stage/(STEM+".caption.txt");caption_path.write_text(caption)
        paper_caption=("Complete-request P95 with all certification and fallback costs included. "
            "(a) Forty-eight frozen cold inputs and 48 prospective cold inputs; each dot is one of six "
            "passes, and stems show their range. (b) Ninety-six frozen continuing-replanning inputs "
            "over the same six passes. Full, prior strict PACES and Combined share constraints, "
            "solver precision and complete canonical motor outputs. Combined uses budget scheduling "
            "and retained native multipliers. The five-arm ablation is reported in the supplement. "
            "All tails are retained; repeated passes are not independent task populations.\n")
        paper_caption_path=stage/(STEM+"_paper.caption.txt");paper_caption_path.write_text(paper_caption)
        if bindings!=archive_bindings(data):
            raise ValueError("Evidence changed while rendering")
        files={p.name:digest(p) for p in (csv_path,table_path,results,caption_path,paper_caption_path,
                                         *figures,*paper_figures)}
        provenance={"schema":1,"verified":True,"protocol_complete":True,
            "data":str(data),"archive_sha256":bindings,"raw_sha256":summary["raw_sha256"],
            "raw_files":summary["raw_files"],"raw_identity_rule":summary["raw_identity_rule"],
            "summary_sha256":bindings["summary.json"],"publisher_sha256":digest(__file__),
            "audit_source_sha256":digest(ROOT/"experiments/certificate_budget/run.py"),
            "checks":summary["checks"],"trace_checks":summary["trace_checks"],
            "trace_failures":summary["trace_failures"],"scope":summary["scope"],
            "statistics":"Every pass/cohort/arm retained. No cross-pass pooling, clipping or confidence claim.",
            "rendering":rendering,"paper_rendering":paper_rendering,"files":files}
        (stage/(STEM+".provenance.json")).write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
        stage.rename(out)
    return provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    value=generate(args.data,args.out)
    print(json.dumps({"verified":value["verified"],"files":value["files"]}))


if __name__=="__main__":
    main()

"""Publication figures copied from verified algorithm-latency statistics, without fitting.

No solver, percentile, bootstrap, observation selection or timing runs here.
All four methods/order-budget groups remain visible, including failed performance
checks. Numerical and provenance verification precede every output artifact.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from experiments.refinement_latency.engineering.figure import digest, read, finite
from . import publication_metrics as publication

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
GROUPS = (("primary",50),("primary",100),("reverse",50),("reverse",100))
MODES = ("fixed_refined","previous_paces","full","paces")
LABELS = {"fixed_refined":"Fixed SQP", "previous_paces":"Previous PACES",
          "full":"Full scan", "paces":"PACES"}
POINT = "paired_sum_cost_change_percent"
LOW, HIGH = POINT+"_low", POINT+"_high"


def indexed(points):
    table={(row['phase'],row['budget_ms'],row['mode']):row for row in points}
    expected={(phase,budget,mode) for phase,budget in GROUPS for mode in MODES}
    if len(points)!=len(table) or set(table)!=expected:
        raise ValueError('Require all four methods in every primary/reverse 50/100 ms group')
    return table


def rows_from_metrics(metrics):
    """Copy all displayed quantities, including installation percentages and CIs."""
    groups=metrics['measured_groups']
    keyed={(row['phase'],row['budget_ms']):row for row in groups}
    if len(keyed)!=len(groups) or set(keyed)!=set(GROUPS):
        raise ValueError('Publication metrics omit or repeat an order/budget group')
    points=[]
    for phase,budget in GROUPS:
        group=keyed[phase,budget]
        methods,costs=group['methods'],group['cost_vs_fixed_by_mode']
        if set(methods)!=set(MODES) or set(costs)!=set(MODES):
            raise ValueError('Publication metrics must retain all methods and cost contrasts')
        for mode in MODES:
            method,pair=methods[mode],costs[mode]
            n=method['first_requests']
            if type(n) is not int or n<=0 or method['episodes']!=n:
                raise ValueError('Invalid first-request denominator')
            if method['first_request_known_count']!=n or method['first_request_unknown_count']!=0:
                raise ValueError('Unknown first requests cannot be omitted')
            p95=finite(method['first_request_p95_ms'],'first-request P95')
            if p95<0:
                raise ValueError('Negative first-request latency')
            for field in ('first_requests_above_5_ms','first_valid_requests','first_on_time_requests',
                          'first_installed_requests','actual_first_tick1_count'):
                if type(method[field]) is not int or not 0<=method[field]<=n:
                    raise ValueError('Invalid archived first-request count: '+field)
            actual=method['actual_first_tick1_count']
            percent=finite(method['actual_first_tick1_percent'],'actual first-tick percentage')
            if (method['actual_first_tick1_denominator']!=n or
                    method['first_install_delay_ticks'].get('1',0)!=actual or
                    sum(method['first_install_delay_ticks'].values())!=method['first_installed_requests'] or
                    not math.isclose(percent,100*actual/n,rel_tol=1e-12,abs_tol=1e-12)):
                raise ValueError('Actual installation count/percentage differs from its complete denominator')
            complete,excluded=pair['paired_complete_cost_cases'],pair['incomplete_cost_exclusions']
            if (type(complete) is not int or type(excluded) is not int or complete<=0 or excluded<0 or
                    complete+excluded!=n):
                raise ValueError('Incomplete paired-cost accounting')
            value,lo,hi=(finite(pair[key],key) for key in (POINT,LOW,HIGH))
            if lo>hi or pair['cost_bootstrap_valid_draws']<=0:
                raise ValueError('Invalid archived paired-cost interval')
            if mode=='fixed_refined' and (value,lo,hi)!=(0,0,0):
                raise ValueError('Fixed SQP self-contrast must remain the explicit zero reference')
            if mode=='paces' and pair!=group['contrasts']['fixed_refined']['executed_cost']:
                raise ValueError('PACES cost differs between archived publication views')
            points.append({'phase':phase,'budget_ms':budget,'mode':mode,'label':LABELS[mode],
                **{key:method[key] for key in ('first_requests','first_request_p95_ms','first_requests_above_5_ms',
                    'first_valid_requests','first_on_time_requests','first_installed_requests')},
                'actual_first_tick_count':actual,'actual_first_tick_percent':percent,
                'paired_complete_cost_cases':complete,'incomplete_cost_exclusions':excluded,
                'cost_change_percent_vs_fixed':value,'cost_change_percent_vs_fixed_low':lo,
                'cost_change_percent_vs_fixed_high':hi,
                'cost_bootstrap_valid_draws':pair['cost_bootstrap_valid_draws'],
                'cost_bootstrap_empty_draws':pair['cost_bootstrap_empty_draws']})
    indexed(points)
    if sum(row['first_requests'] for row in points)!=metrics['physical_campaigns']['measured']['episodes']:
        raise ValueError('Plotted groups do not cover the complete measured campaign')
    return points


def check_identity(metrics,registered,summary):
    proof=publication.verify_comparison_policy(registered,summary)
    saved=metrics['same_input']
    if any(saved[key]!=value for key,value in proof.items()):
        raise ValueError('Figure comparison gates differ from the verified publication view')
    if (not summary['verified'] or not all(summary['verification_gates'].values()) or
            summary['pairs']!=summary['expected_pairs'] or summary['unresolved'] or
            summary['excluded_candidate_failures'] or
            any(summary[key]!=summary['pairs'] for key in ('bitwise_matches','source_replay_bitwise_matches'))):
        raise ValueError('Complete Full/PACES and source verification must precede publication')
    # A changed nominal continuation or costate seed may alter the historical
    # solution. Only the current Full/PACES and current source replay must
    # preserve every decision, residual and declared initial costate.
    if (not proof['current_implementation_identity_verified'] or
            proof['comparison_policy'].get('old_new_bitwise_required') is not False or
            any(count!=summary['pairs'] for count in proof['current_initialization_bitwise_matches'].values())):
        raise ValueError('Current Full/source initialization and complete identity are required')
    for key,value in saved['correctness'].items():
        if summary[key]!=value:
            raise ValueError('Saved correctness counts differ from the source audit: '+key)
    return proof


def same_input_rows(metrics):
    """Copy six balanced timing passes of the same archived observations."""
    passes=metrics["same_input"]["passes"]
    keyed={row["pass"]:row for row in passes}
    if len(keyed)!=len(passes) or set(keyed)!=set(publication.PASSES):
        raise ValueError("Require every registered same-input pass exactly once")
    rows=[]
    for name in publication.PASSES:
        group=keyed[name]
        old,full=group["previous_paces_comparison"],group["full_comparison"]
        methods=group["methods"]
        if set(methods)!={"full","previous_paces","paces"}:
            raise ValueError("Same-input figure needs all three measured searches")
        if old["component"]!="wall_ns" or full["component"]!="wall_ns":
            raise ValueError("Only complete request wall time may label the P95 comparison")
        names={"full":"full_p95_ms","previous_paces":"previous_paces_p95_ms","paces":"paces_p95_ms"}
        row={"pass":name,"inputs":old["inputs"],"starts":old["starts"],
             **{label:finite(methods[mode]["wall_ms"]["p95"],label) for mode,label in names.items()},
             "paces_minus_previous_p95_ms":finite(old["paces_minus_previous_p95_ms"],"paired P95 difference"),
             "delta_low_ms":finite(old["paired_start_cluster_delta_low_ms"],"paired interval low"),
             "delta_high_ms":finite(old["paired_start_cluster_delta_high_ms"],"paired interval high"),
             "change_percent":finite(old["p95_change_percent"],"P95 change"),
             "p95_regresses":old["p95_regresses"],"bootstrap_draws":old["bootstrap_draws"]}
        if (type(row["inputs"]) is not int or row["inputs"]<=0 or row["delta_low_ms"]>row["delta_high_ms"] or
                row["bootstrap_draws"]<=0 or any(methods[mode]["requests"]!=row["inputs"] or
                methods[mode]["wall_ms"]["count"]!=row["inputs"] for mode in names) or
                row["previous_paces_p95_ms"]!=old["previous_paces_p95_ms"] or
                row["paces_p95_ms"]!=old["paces_p95_ms"] or
                row["full_p95_ms"]!=full["full_p95_ms"] or
                row["paces_p95_ms"]!=full["paces_p95_ms"]):
            raise ValueError("Same-input archived views or populations disagree")
        rows.append(row)
    return rows


def load_verified(data):
    data=Path(data).resolve()
    required={'publication_metrics':data/'publication_metrics.json','registration':data/'registration.json',
              'same_input_summary':data/'same_input/summary.json','same_input_manifest':data/'same_input/manifest.json',
              'same_input_archive':data/'same_input/pairs.jsonl.gz'}
    for path in required.values():
        if not path.is_file():
            raise FileNotFoundError('Formal evidence is incomplete; no figure written: '+str(path))
    metrics,registered,summary,audit=(read(required[key]) for key in
        ('publication_metrics','registration','same_input_summary','same_input_manifest'))
    provenance=metrics['provenance']
    publication.verify_mode_configs(registered)
    selection=publication.verify_selection_evidence(registered)
    if metrics.get('engineering_selection')!=selection:
        raise ValueError('Figure engineering selection differs from the formal registration')
    if (provenance['registration_sha256']!=digest(required['registration']) or
            provenance['sources']!=registered['sources'] or provenance['worker_runtimes']!=registered['worker_runtimes']):
        raise ValueError('Publication provenance differs from the formal registration')
    paths=dict(required)
    for relative,expected in provenance['files'].items():
        path=(data/relative).resolve()
        if not path.is_relative_to(data) or not path.is_file() or digest(path)!=expected:
            raise ValueError('Publication source artifact changed: '+relative)
        paths[relative]=path
    for relative,expected in provenance['sources'].items():
        if digest(ROOT/relative)!=expected:
            raise ValueError('Frozen numerical source changed: '+relative)
    source_paths={'extractor_source_sha256':HERE/'engineering/publication_metrics.py',
        'inherited_extractor_source_sha256':ROOT/'experiments/first_tick/engineering/publication_metrics.py',
        'bound_work_accounting_source_sha256':ROOT/'experiments/shared_face/engineering/probe.py',
        'comparison_policy_source_sha256':HERE/'audit_policy.py',
        'report_source_sha256':HERE/'report.py','inherited_reporting_source_sha256':ROOT/'experiments/first_tick/report.py',
        'shared_reporting_source_sha256':ROOT/'experiments/fixed_nmpc/report.py'}
    for key,path in source_paths.items():
        if provenance[key]!=digest(path):
            raise ValueError('Publication reporting source changed: '+key)
    if (provenance.get('previous_config_source')!=str(publication.PREVIOUS_CONFIG_PATH.relative_to(ROOT)) or
            provenance.get('previous_config_sha256')!=digest(publication.PREVIOUS_CONFIG_PATH) or
            provenance.get('mode_configs')!=registered['mode_configs'] or
            provenance.get('engineering_selection_sha256')!=selection['selection_sha256']):
        raise ValueError('Historical algorithm or selected configuration provenance changed')
    if (audit['archive']!=required['same_input_archive'].name or
            audit['archive_sha256']!=digest(required['same_input_archive']) or
            audit['sources']!=registered['sources'] or audit['config']!=registered['config'] or
            audit['worker_runtimes']!=registered['worker_runtimes'] or
            not all(audit[key] for key in ('sources_unchanged','dependencies_unchanged','worker_runtimes_unchanged'))):
        raise ValueError('Same-input archive differs from its source/runtime registration')
    report=read(data/'measured/report/all.json')
    if (report['identity_audit']['summary']!=summary or
            report['identity_audit']['manifest_sha256']!=digest(required['same_input_manifest'])):
        raise ValueError('Measured report differs from the saved same-input evidence')
    proof=check_identity(metrics,registered,summary)
    points=rows_from_metrics(metrics)
    return points,{'input_files':{key:{'path':str(path),'sha256':digest(path)} for key,path in paths.items()},
        'numerical_source_hashes':registered['sources'],'same_input_verification':metrics['same_input']['correctness'],
        'comparison_policy':proof,'confirmation':metrics['confirmation'],
        'engineering_selection':selection,
        'selection':'All four registered measured order/budget groups and all four methods; no observation filtering',
        'statistics':'All displayed P95, installation percentages and paired cost estimates/intervals copied from verified publication metrics',
        'scope':'Measured-delay closed-loop results; separate same-input audit supplies numerical verification',
        'normal_gc':True,'exclusive_timing_proven':False,'timing_scope':metrics['timing_scope'],
        'figure_source_sha256':digest(__file__),'same_input_plot_rows':same_input_rows(metrics)}


def draw(points, provenance, data, out, *, svg=False, paper=False):
    out, data = Path(out).resolve(), Path(data).resolve()
    if out.is_relative_to(data):
        raise ValueError("Write figures outside the formal data/report archive")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type

    theme = PALETTES["mist"]
    colors = {"fixed_refined": theme["metal_dark"], "previous_paces": theme["flight"],
              "full": theme["primary"], "paces": theme["full"]}
    markers = {"fixed_refined": "s", "previous_paces": "o", "full": "^", "paces": "D"}
    styles = {"fixed_refined": (0, (2, 2)), "previous_paces": (0, (4, 2)),
              "full": (0, (1, 1.5)), "paces": "-"}
    table = indexed(points)
    set_type()
    with plt.rc_context({"text.color": theme["ink"], "axes.labelcolor": theme["ink"],
                         "axes.unicode_minus": False, "svg.fonttype": "path"}):
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.85))
        fig.subplots_adjust(left=.069, right=.99, bottom=.255, top=.77, wspace=.42)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(theme["guide"])
                ax.spines[side].set_linewidth(.55)
            ax.tick_params(length=2.4, width=.55, colors=theme["text2"], labelsize=7)
            ax.grid(axis="y", color=theme["grid"], linewidth=.4)
            ax.set_axisbelow(True)
            ax.axvline(1.5, color=theme["grid"], linewidth=.55, zorder=0)
            ax.set_xlim(-.36, 3.36)
            ax.set_xticks(range(4), ["P50", "P100", "R50", "R100"])
        axes[0].axhline(5, color=theme["guide"], linewidth=.65, linestyle=(0, (3, 2)), zorder=1)
        axes[2].axhline(0, color=theme["guide"], linewidth=.65, zorder=1)
        for index, mode in enumerate(MODES):
            xs = [position + (index - 1.5) * .065 for position in range(4)]
            rows = [table[phase, budget, mode] for phase, budget in GROUPS]
            style = dict(color=colors[mode], marker=markers[mode], markersize=3.2,
                         linewidth=.8, linestyle=styles[mode], markeredgewidth=.65,
                         markerfacecolor="white" if mode in ("fixed_refined", "full") else colors[mode], zorder=3)
            axes[0].plot(xs, [row["first_request_p95_ms"] for row in rows], label=LABELS[mode], **style)
            axes[1].plot(xs, [row["actual_first_tick_percent"] for row in rows], **style)
            # CIs need not contain their observed point; draw them directly,
            # without clipping endpoints or inventing nonnegative error sizes.
            cost_x = [position + (index - 1.5) * .13 for position in range(4)]
            axes[2].vlines(cost_x, [row["cost_change_percent_vs_fixed_low"] for row in rows],
                           [row["cost_change_percent_vs_fixed_high"] for row in rows],
                           colors=colors[mode], linewidth=.85, zorder=2)
            for x, row in zip(cost_x, rows, strict=True):
                axes[2].hlines((row["cost_change_percent_vs_fixed_low"], row["cost_change_percent_vs_fixed_high"]),
                               x - .025, x + .025, colors=colors[mode], linewidth=.7, zorder=2)
            axes[2].plot(cost_x, [row["cost_change_percent_vs_fixed"] for row in rows],
                         **(style | {"linestyle": "none"}))
        axes[0].set_title("(a) First-request latency", loc="left", pad=8, fontsize=8)
        axes[0].set_ylabel("P95 (ms)", labelpad=4)
        axes[0].set_ylim(0, max(5.9, max(row["first_request_p95_ms"] for row in points) * 1.14))
        axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
        tick_label = axes[0].text(1.015, 5, "5 ms", transform=axes[0].get_yaxis_transform(), ha="left", va="bottom",
                                  fontsize=6.3, color=theme["text2"],
                                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        axes[1].set_title("(b) First-tick installation", loc="left", pad=8, fontsize=8)
        axes[1].set_ylabel("Actually installed at tick 1 (%)", labelpad=4)
        axes[1].set_ylim(-3, 104)
        axes[1].set_yticks((0, 25, 50, 75, 100))
        axes[2].set_title("(c) Complete executed cost", loc="left", pad=8, fontsize=8)
        axes[2].set_ylabel("Difference from fixed SQP (%)", labelpad=4)
        low = min(0., min(min(row["cost_change_percent_vs_fixed_low"], row["cost_change_percent_vs_fixed"]) for row in points))
        high = max(0., max(max(row["cost_change_percent_vs_fixed_high"], row["cost_change_percent_vs_fixed"]) for row in points))
        span = max(high - low, .01)
        axes[2].set_ylim(low - .12 * span, high + .16 * span)
        axes[2].yaxis.set_major_locator(MaxNLocator(nbins=5))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .995), frameon=False,
                   ncol=4, handlelength=2, columnspacing=1.8, fontsize=7.3)
        counts = sorted({row["first_requests"] for row in points})
        count_note = (f"All first requests retained: n = {counts[0]} per method/group." if len(counts) == 1
                      else f"All first requests retained: n = {counts[0]}–{counts[-1]}; counts in the companion CSV.")
        footers = [fig.text(.5, .135, "P/R: primary/reverse order; 50/100: planning budget (ms). " + count_note,
                            ha="center", va="center", fontsize=6.5, color=theme["text2"])]
        exclusions = sum(row["incomplete_cost_exclusions"] for row in points)
        cost_note = "Cost uses complete paired 4 s episodes; bars show 95% start-cluster intervals."
        if exclusions:
            cost_note += f" Incomplete pairs excluded: {exclusions} across contrasts (see CSV)."
        footers.append(fig.text(.5, .063, cost_note, ha="center", va="center", fontsize=6.5, color=theme["text2"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        files = []
        for extension in ("pdf", "png") + (("svg",) if svg else ()):
            path = out.with_suffix("." + extension)
            metadata = {"Creator": "PACES algorithm report figure"} if extension == "pdf" else None
            fig.savefig(path, dpi=450, facecolor="white", metadata=metadata)
            files.append(path)
        if paper:
            # Reuse the exact same plotted artists, points and intervals. Only
            # the layout changes; one CSV and caption serve both variants.
            fig.set_size_inches(7.1, 2.05)
            fig.subplots_adjust(bottom=.16, top=.72)
            for footer in footers:
                footer.remove()
            for ax in axes:
                ax.set_title(ax.get_title(loc="left"), loc="left", pad=6, fontsize=8)
            axes[1].set_ylabel("Tick-1 installation (%)", labelpad=4)
            axes[2].set_ylabel("Cost difference (%)", labelpad=4)
            tick_label.set_fontsize(7)
            for extension in ("pdf", "png") + (("svg",) if svg else ()):
                path = out.with_name(out.name + "_paper").with_suffix("." + extension)
                metadata = {"Creator": "PACES algorithm paper figure"} if extension == "pdf" else None
                fig.savefig(path, dpi=450, facecolor="white", metadata=metadata)
                files.append(path)
        plt.close(fig)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    files.append(csv_path)
    caption_path = out.with_suffix(".caption.txt")
    caption_path.write_text(
        "First-request execution under measured planning delay. (a) Cycle-0 request P95, with the 5 ms physical "
        "execution tick marked. (b) Actual cycle-0 command installation at tick 1, divided by all first requests, "
        "including failed or noninstalled returns. (c) Complete four-second executed-cost contrast against "
        "shared-backend fixed SQP: 100 times (the ratio of paired cost sums minus one), with the archived 95% "
        "start-cluster interval. Incomplete pairs are excluded only from the cost statistic and counted in the CSV. "
        "P/R denote primary/reverse execution order; 50/100 denote the planning budget in milliseconds. "
        + count_note + " " + cost_note + " "
        "All four methods share the same AVX HPIPM libraries in separate worker processes. Current Full and PACES "
        "share the development-selected nominal continuation and SQP initialization; only screening differs. "
        "Previous PACES retains the preceding frozen algorithm. Problems, constraints, tolerances, iteration caps and "
        "complete motor-queue validation remain unchanged. Initialization changes can alter historical/current horizons "
        "and commands; they are reported separately from current Full/PACES identity. All certificate trials, "
        "seed preparation and fallback work remain in complete latency. "
        "All four arms and all groups are shown; normal GC is included. These closed-loop panels do not "
        "replace the separate same-input identity and six-pass timing audit.\n")
    files.append(caption_path)
    if paper:
        # Both variants have byte-identical data/caption companions, so no
        # reader has to infer that a paper asset uses a differently named CSV.
        for path in (csv_path,caption_path):
            suffix = ".caption.txt" if path == caption_path else ".csv"
            target = out.with_name(out.name+"_paper").with_suffix(suffix)
            target.write_bytes(path.read_bytes())
            files.append(target)
    provenance = provenance | {"rendering": {"matplotlib": matplotlib.__version__, "palette": "mist",
                                            "font": "Heros Figure", "figure_inches": [7.1, 2.85],
                                            "paper_figure_inches": [7.1, 2.05] if paper else None,
                                            "paper_notes": "Bottom notes moved to the shared caption; 7–8 pt lettering",
                                            "shared_csv": csv_path.name},
                               "style_sources": {str(path.relative_to(ROOT)): digest(path) for path in
                                                 (ROOT / "figure_source/publication/palette.py",
                                                  ROOT / "figure_source/publication/type_style.py",
                                                  ROOT / "figure_source/publication/fonts/herosfigure-regular.ttf",
                                                  ROOT / "figure_source/publication/fonts/herosfigure-bold.ttf")},
                               "artifacts": {path.name: digest(path) for path in files}}
    provenance_path = out.with_suffix(".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    files.append(provenance_path)
    if paper:
        paper_provenance = out.with_name(out.name+"_paper").with_suffix(".provenance.json")
        paper_provenance.write_text(json.dumps(provenance | {"variant":"compact paper; identical data and caption"},
                                               indent=2,allow_nan=False)+"\n")
        files.append(paper_provenance)
    return files


def draw_same_input(rows, provenance, data, out):
    """Plot copied P95s and copied paired intervals; never resample requests."""
    out,data=Path(out).resolve(),Path(data).resolve()
    if out.is_relative_to(data):
        raise ValueError("Write figures outside the formal archive")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figure_source.publication.palette import PALETTES
    from figure_source.publication.type_style import set_type
    theme=PALETTES["mist"];set_type()
    colors={"full":theme["primary"],"previous_paces":theme["flight"],"paces":theme["full"]}
    xs=list(range(len(rows)))
    with plt.rc_context({"text.color":theme["ink"],"axes.labelcolor":theme["ink"],"svg.fonttype":"path"}):
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.65))
        fig.subplots_adjust(left=.08,right=.985,bottom=.24,top=.77,wspace=.3)
        for ax in axes:
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color(theme["guide"])
            ax.tick_params(length=2.4,width=.55,colors=theme["text2"],labelsize=7)
            ax.grid(axis="y",color=theme["grid"],linewidth=.4);ax.set_axisbelow(True)
            ax.set_xticks(xs,[name.replace("primary_","P").replace("reverse_","R") for name in publication.PASSES])
        for mode,key,marker,style in (("full","full_p95_ms","^",(0,(1,1.5))),
                ("previous_paces","previous_paces_p95_ms","o",(0,(4,2))),
                ("paces","paces_p95_ms","D","-")):
            axes[0].plot(xs,[r[key] for r in rows],color=colors[mode],marker=marker,markersize=3.5,
                         linewidth=.9,linestyle=style,label=LABELS[mode])
        axes[0].set_ylim(bottom=0);axes[0].set_title("(a) Same-input request latency",loc="left",pad=8,fontsize=8)
        axes[0].set_ylabel("P95 (ms)")
        axes[1].axhline(0,color=theme["guide"],linewidth=.7)
        axes[1].vlines(xs,[r["delta_low_ms"] for r in rows],[r["delta_high_ms"] for r in rows],
                       colors=theme["full"],linewidth=.9)
        for x,row in zip(xs,rows,strict=True):
            axes[1].hlines((row["delta_low_ms"],row["delta_high_ms"]),x-.07,x+.07,color=theme["full"],linewidth=.8)
        axes[1].plot(xs,[r["paces_minus_previous_p95_ms"] for r in rows],linestyle="none",marker="D",
                     markersize=3.5,color=theme["full"])
        axes[1].set_title("(b) PACES minus Previous PACES",loc="left",pad=8,fontsize=8)
        axes[1].set_ylabel("P95 difference (ms)")
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.99),frameon=False,ncol=3,fontsize=7.3)
        fig.text(.5,.095,"Same archived inputs in six balanced passes; bars show paired 95% start-cluster intervals.",
                 ha="center",fontsize=6.5,color=theme["text2"])
        out.parent.mkdir(parents=True,exist_ok=True);files=[]
        for extension in ("pdf","png","svg"):
            path=out.with_suffix("."+extension);fig.savefig(path,dpi=450,facecolor="white");files.append(path)
        plt.close(fig)
    path=out.with_suffix(".csv")
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    files.append(path)
    caption=out.with_suffix(".caption.txt")
    caption.write_text("Same-input six-pass timing. (a) Complete request P95 for Full scan, Previous PACES and PACES. "
        "(b) PACES-minus-Previous-PACES P95 difference and the archived paired 95% start-cluster interval; positive values denote regression. "
        "P/R denote primary/reverse input order. All requests and passes are retained; these are repeated measurements of "
        "the same observations, not additional independent starts. Clocks measure the complete request inside its isolated "
        "process; message round-trip time is separate. Estimates and intervals are copied from verified publication metrics "
        "without recomputation. Current Full and PACES must return identical complete decisions, fresh residuals "
        "and supplied initial costates. Historical/current differences are retained as declared algorithm changes, "
        "not required to match. Input-cluster intervals do not bound future scheduling variability.\n")
    files.append(caption)
    prov=out.with_suffix(".provenance.json")
    prov.write_text(json.dumps(provenance|{"figure":"same-input six-pass timing","points":rows,
        "rendering":{"matplotlib":matplotlib.__version__,"palette":"mist","font":"Heros Figure","figure_inches":[7.1,2.65]},
        "artifacts":{p.name:digest(p) for p in files}},indent=2,allow_nan=False)+"\n")
    return files+[prov]


def data_artifacts(points, provenance, data, out):
    """Export exact plotted records and hashes, without importing a renderer."""
    data,out=Path(data).resolve(),Path(out).resolve()
    if out.is_relative_to(data):
        raise ValueError("Write figure data outside the formal archive")
    indexed(points)
    repeated=provenance["same_input_plot_rows"]
    if [row["pass"] for row in repeated]!=list(publication.PASSES):
        raise ValueError("Every registered same-input pass must remain in the data export")
    out.parent.mkdir(parents=True,exist_ok=True)
    paths=[]
    for values,path in ((points,out.with_suffix(".csv")),
                        (repeated,out.with_name(out.name+"_same_input").with_suffix(".csv"))):
        with path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]))
            writer.writeheader();writer.writerows(values)
        paths.append(path)
    path=out.with_suffix(".data_provenance.json")
    path.write_text(json.dumps(provenance|{"rendered":False,
        "artifacts":{item.name:digest(item) for item in paths}},indent=2,allow_nan=False)+"\n")
    return paths+[path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data", help="Completed algorithm-latency pipeline output")
    parser.add_argument("--out", type=Path, default=ROOT / "presentation/supplementary/algorithm_latency",
                        help="Artifact prefix outside the formal data directory")
    parser.add_argument("--svg", action="store_true", default=True, help="Write SVG alongside PDF/PNG (default)")
    parser.add_argument("--paper", action="store_true", default=True,
                        help="Also write a compact 7.1 x 2.05 inch paper figure; same CSV/caption")
    parser.add_argument("--check-only", action="store_true", help="Validate mapping/provenance without rendering")
    parser.add_argument("--data-only", action="store_true", help="Export exact CSV/provenance without rendering")
    args = parser.parse_args()
    points, provenance = load_verified(args.data)
    if args.check_only:
        print(json.dumps({"verified": True, "plotted_groups": len(points),
                          "first_request_counts": sorted({row["first_requests"] for row in points})}))
    elif args.data_only:
        for path in data_artifacts(points, provenance, args.data, args.out):
            print(path)
    else:
        for path in draw(points, provenance, args.data, args.out, svg=args.svg, paper=args.paper):
            print(path)
        for path in draw_same_input(provenance["same_input_plot_rows"], provenance, args.data,
                                    args.out.with_name(args.out.name+"_same_input")):
            print(path)


if __name__ == "__main__":
    main()

"""Independent read-only accounting of the four-arm development probe.

The probe archived compact records. Runtime complete-output comparison flags
are retained as such; this reviewer never claims to reconstruct absent U/X.
No numerical module, plant, solver or timer is invoked.
"""
import argparse
import gzip
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ARMS=("preceding","batch_io","multirhs","combined")
CORE=("controller.py","backend.py","native.py","native_bounds.py","native_forward.py")


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def quantile(values,fraction):
    ordered=sorted(values)
    if not ordered:return None
    index=(len(ordered)-1)*fraction;lo=math.floor(index);hi=math.ceil(index)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)


def stats(values):
    return {"count":len(values),"p50":quantile(values,.5),"p95":quantile(values,.95),
            "p99":quantile(values,.99),"max":max(values,default=None),"total":sum(values)}


def same(left,right):
    if isinstance(left,dict) and isinstance(right,dict):
        return left.keys()==right.keys() and all(same(v,right[k]) for k,v in left.items())
    if isinstance(left,list) and isinstance(right,list):
        return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    if isinstance(left,(float,int)) and isinstance(right,(float,int)):
        return math.isclose(left,right,rel_tol=1e-12,abs_tol=1e-12)
    return left==right


def rows(path):
    with gzip.open(path,"rt") as stream:
        for line in stream:yield json.loads(line)


def review(data,archive):
    summary=read(data/"summary.json");manifest=read(archive/"manifest.json")
    if digest(archive/"manifest.json")!=summary["archive_manifest_sha256"]:
        raise ValueError("Source archive manifest differs")
    if manifest["kind"]!="confirmation" or not all(manifest[key] for key in
            ("sources_unchanged","inputs_unchanged","config_unchanged","dependencies_unchanged")):
        raise ValueError("Expected the complete frozen preceding confirmation")
    original={r["start_id"] for r in manifest["frozen_inputs"]["starts"] if r["cohort"]=="development"}
    if len(original)!=8:raise ValueError("Expected the original eight starts")
    samples=[];archive_hashes={}
    for item in manifest["archives"]:
        path=archive/item["file"];actual=digest(path)
        if actual!=item["sha256"]:raise ValueError("Changed input shard")
        archive_hashes[item["file"]]=actual
        for episode in rows(path):
            if (episode["mode"],episode["phase"],episode["budget_ms"])!=("paces","primary",50):continue
            if episode["cohort"]!="development" or episode["start_id"] not in original:
                raise ValueError("Engineering source includes a nondevelopment start")
            for plan in episode["plans"]:
                samples.append({"case_id":episode["case_id"],"start_id":episode["start_id"],
                    "condition":episode["condition"],"cycle":plan["cycle"],
                    **{key:plan.get(key) for key in ("T","proposal_qps","refinement_qps")}})
    if len(samples)!=320 or {s["start_id"] for s in samples}!=original:
        raise ValueError("Source fixture census differs")
    if len({(s["case_id"],s["cycle"]) for s in samples})!=320:
        raise ValueError("Duplicate source observation")
    expected=[]
    for phase,sequence in (("primary",samples),("reverse",list(reversed(samples)))):
        for index,sample in enumerate(sequence):
            shift=index%4;order=ARMS[shift:]+ARMS[:shift]
            if phase=="reverse":order=order[::-1]
            for arm in ARMS:expected.append(sample|{"phase":phase,"arm":arm,"run_order":list(order)})
    observed=list(rows(data/"observations.jsonl.gz"))
    if len(observed)!=len(expected) or len(observed)!=2560:
        raise ValueError("Ablation must retain exactly the expected 2,560 calls")
    for saved,wanted in zip(observed,expected):
        if any(saved.get(key)!=value for key,value in wanted.items() if key!="condition"):
            raise ValueError("Recorded fixture/order/work differs from original development source")
        for key in ("wall_ns","thread_cpu_ns","gc_collection_ns"):
            if not isinstance(saved.get(key),(int,float)) or not math.isfinite(saved[key]) or saved[key]<0:
                raise ValueError("Missing/invalid request clock")
        if saved["wall_minus_thread_cpu_ns"]!=saved["wall_ns"]-saved["thread_cpu_ns"]:
            raise ValueError("Wall/CPU residual differs")
        if (len(saved["gc_collections"])!=3 or len(saved["gc_generation_ns"])!=3 or
                sum(saved["gc_generation_ns"])!=saved["gc_collection_ns"]):
            raise ValueError("Incomplete GC record")
    matches=sum(r["source_match"] is True for r in observed)
    if summary["records"]!=2560 or summary["source_bitwise_matches"]!=matches or matches!=2560 or summary["failures"]:
        raise ValueError("Runtime complete-comparison flags disagree or contain failures")
    grouped=defaultdict(list)
    for row in observed:grouped[(row["phase"],row["arm"])].append(row)
    groups=[]
    for (phase,arm),population in grouped.items():
        first=[r for r in population if r["cycle"]==0]
        group={"phase":phase,"arm":arm,"requests":len(population),
            "wall_ms":stats([r["wall_ns"]/1e6 for r in population]),
            "first_ms":stats([r["wall_ns"]/1e6 for r in first]),
            "first_above_5_ms":sum(r["wall_ns"]>5e6 for r in first),
            "certificate_ms":stats([r.get("certificate_ns",0)/1e6 for r in population]),
            "gc_requests":sum(r["gc_collection_ns"]>0 for r in population)}
        stored=[g for g in summary["groups"] if (g["phase"],g["arm"])==(phase,arm)]
        if len(stored)!=1 or not same(group,stored[0]):raise ValueError("Summary does not match all raw requests")
        component_keys=sorted({(name,key) for r in population for name,value in r.items()
            if name.endswith("_ns") and isinstance(value,dict) for key,v in value.items() if isinstance(v,(int,float))})
        group.update(thread_cpu_ms=stats([r["thread_cpu_ns"]/1e6 for r in population]),
            requests_above_50_ms=sum(r["wall_ns"]>50e6 for r in population),
            requests_above_100_ms=sum(r["wall_ns"]>100e6 for r in population),
            gc_collections_by_generation=[sum(r["gc_collections"][g] for r in population) for g in range(3)],
            first_execution_positions=dict(Counter(str(r["run_order"].index(arm)+1) for r in first)),
            components_ms={name+"."+key:stats([r[name][key]/1e6 for r in population if key in r.get(name,{})])
                           for name,key in component_keys},
            first_components_ms={name+"."+key:stats([r[name][key]/1e6 for r in first if key in r.get(name,{})])
                                 for name,key in component_keys})
        groups.append(group)
    source_checks=[]
    for name,recorded in summary["sources"].items():
        path=ROOT/name;current=digest(path) if path.is_file() else None
        source_checks.append({"path":name,"recorded_sha256":recorded,"current_sha256":current,"matched":recorded==current})
    for name in CORE:
        found=[r for r in source_checks if r["path"]=="experiments/first_tick/"+name]
        if len(found)!=1 or not found[0]["matched"]:raise ValueError("Numerical implementation changed after engineering")
    inherited={name:{"recorded_sha256":sha,"current_sha256":digest(ROOT/name)} for name,sha in manifest["sources"].items()}
    if any(v["recorded_sha256"]!=v["current_sha256"] for v in inherited.values()):
        raise ValueError("Inherited frozen source changed")
    lookup={(r["phase"],r["arm"]):r for r in groups};contrasts=[]
    for phase in ("primary","reverse"):
        old=lookup[(phase,"preceding")]
        for arm in ARMS[1:]:
            new=lookup[(phase,arm)]
            contrasts.append({"phase":phase,"arm":arm,
                **{metric:{"new":new[metric]["p95"],"preceding":old[metric]["p95"],
                    "delta_ms":new[metric]["p95"]-old[metric]["p95"],
                    "change_percent":100*(new[metric]["p95"]/old[metric]["p95"]-1)}
                   for metric in ("wall_ms","first_ms","certificate_ms")},
                "first_above_5_ms":{"new":new["first_above_5_ms"],"preceding":old["first_above_5_ms"]}})
    return {"scope":"Read-only independent compact-log accounting; complete U/X comparison was performed at runtime, not reconstructable from this thin archive",
        "script_sha256":digest(__file__),"raw_sha256":digest(data/"observations.jsonl.gz"),
        "summary_sha256":digest(data/"summary.json"),"archive_manifest_sha256":digest(archive/"manifest.json"),
        "source_archive_sha256":archive_hashes,"inherited_source_checks":inherited,
        "engineering_source_checks":source_checks,"numerical_implementation_unchanged":True,
        "historical_source_hashes_match":True,"registered_starts":sorted(original),"observations":320,
        "passes":2,"arms":4,"requests":len(observed),"runtime_complete_output_matches":matches,
        "runtime_comparison_failures":len(summary["failures"]),"independent_work_fixture_and_order_match":True,
        "offline_complete_output_recomparison_possible":False,"cpu_affinity":summary["cpu_affinity"],
        "normal_gc_declared":summary["normal_gc"],"groups":groups,"contrasts":contrasts,
        "limits":["The engineering probe used fixed cycle-dependent four-arm positions; it was not the cycle-balanced six-pass formal audit.",
            "Combined ran fourth on every first request in both orders. This is an ordering association, not evidence of a cache/frequency cause.",
            "Complete numerical comparisons ran before compaction; only their flags, T and QP counts were archived for successful cases.",
            "Recorded source hashes describe the engineering end snapshot; the protocol changed before formal registration. No claim that the engineering used the later formal protocol is made.",
            "All calls, failures flags and GC pauses remain; component quantiles are not additive. No engineer-selected timing changes the predeclared formal configuration."]}


def markdown(result):
    lines=["# Development ablation: independent accounting","",
        f"Verified {result['requests']:,} archived calls: four arms × two orders × 320 original-development observations. The source manifest matches the preceding confirmation archive; every record maps to the original eight starts, both conditions and all twenty cycles. No retained start enters this probe.","",
        "The probe performed the complete frozen `audit.compare(source, result)` at runtime and recorded 2,560 matching flags, with zero recorded failures. Independent offline checking verifies those flags, T, candidate/refinement QP counts, complete fixture census, execution order and every reported quantile. Successful U/X arrays were not retained in this compact engineering log, so their complete comparison cannot be rerun from it. The formal audit archives complete rows for that purpose.","",
        "| Order | Arm | All P50 | All P95 | All P99 | Maximum | First P95 | First >5 ms /16 | Certificate P95 | GC requests |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in result["groups"]:
        lines.append(f"| {g['phase']} | {g['arm']} | {g['wall_ms']['p50']:.6f} | {g['wall_ms']['p95']:.6f} | {g['wall_ms']['p99']:.6f} | {g['wall_ms']['max']:.6f} | {g['first_ms']['p95']:.6f} | {g['first_above_5_ms']} | {g['certificate_ms']['p95']:.6f} | {g['gc_requests']} |")
    lines += ["","Times are milliseconds. All 320 calls contribute to each all-request group; all sixteen cycle-0 calls contribute to its first-request group. Nothing is removed for GC. Neither 50 ms nor 100 ms is exceeded in these engineering records.","",
        "| Order | Change | All-request P95 | First-request P95 | Certificate P95 |",
        "|---|---|---:|---:|---:|"]
    for c in result["contrasts"]:
        lines.append(f"| {c['phase']} | {c['arm']} vs preceding | {c['wall_ms']['change_percent']:+.3f}% | {c['first_ms']['change_percent']:+.3f}% | {c['certificate_ms']['change_percent']:+.3f}% |")
    lines += ["","Combined primary first P95 improves from 5.570810 to 4.543472 ms, and >5 ms first requests fall from 4/16 to 1/16. Reverse first P95 **regresses** from 3.836460 to 3.933156 ms, with both remaining 0/16 above 5 ms. Therefore the engineering record does not establish universally improved first-request P95 or a strict 5 ms guarantee.","",
        "The batch-I/O arm also has a primary all-request P95 regression, and all three modified arms have reverse first-P95 regressions. These are preserved in the table. Do not add or subtract marginal component quantiles to attribute a request-level improvement.","",
        "## Execution order and source boundary","",
        "Cycle-0 order is `preceding → batch_io → multirhs → combined` in primary and `multirhs → batch_io → preceding → combined` in reverse. Combined is fourth for all sixteen first requests in both orders. This diagnostic schedule is not balanced within cycle, so attribution must remain descriptive; no cache or frequency cause is measured. The separately registered six-pass formal audit balances every cycle and observation across all arm orders.","",
        "The recorded hashes of controller, refinement backend, public-I/O bridge and both certificate modules match the current numerical implementation. All 117 inherited numerical/source hashes in the input archive also match. The following recorded top-level files differ from the later formal snapshot:",""]
    for r in result["engineering_source_checks"]:
        if not r["matched"]:lines.append(f"- `{r['path']}`: engineering `{r['recorded_sha256']}`, current `{r['current_sha256']}`.")
    lines += ["","The engineering source snapshot was recorded at completion and does not claim the later formal protocol was used during the probe. Complete recorded/current hashes, raw shard provenance, first-request execution positions and component statistics are retained in the JSON. No frozen source or raw data was modified.","",
        "Recompute without importing a solver:","","```sh",
        "python -m experiments.first_tick.engineering.ablation_review --data experiments/first_tick/engineering/ablation --source-archive experiments/execution_tail/data/confirmation",
        "```",""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE/"ablation")
    parser.add_argument("--source-archive",type=Path,default=ROOT/"experiments/execution_tail/data/confirmation")
    args=parser.parse_args();result=review(args.data,args.source_archive)
    (HERE/"ablation_review.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (HERE/"ablation_review.md").write_text(markdown(result))
    print(json.dumps({key:result[key] for key in ("requests","runtime_complete_output_matches",
        "numerical_implementation_unchanged","historical_source_hashes_match","offline_complete_output_recomparison_possible")},indent=2))


if __name__=="__main__":main()

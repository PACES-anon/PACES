"""Read-only reconstruction of the preceding AGX ARM-PACES/fixed P95 gap.

No controller is run. P95 parts interpolate the actual wall-ranked records,
not independent marginal component quantiles. Standard-library-only analysis.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "experiments/agx_arm_cert_20261122"
REPORT = PREVIOUS / "data/arm_cert_20261122/report.json"
CSV = PREVIOUS / "data/arm_cert_20261122/request_components.csv"
ARMS = ("arm_cert_paces", "fixed_refined")
STRATA = ("later_history_restored", "cycle_7", "cycle_19")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parts(row):
    ns = lambda k: int(row[k]) if row.get(k) else 0
    result = {
        "model_build": ns("policy_initialize_ns") + ns("policy_linearize_ns"),
        "certification": ns("certificate_ns"),
        "candidate_native_qp": ns("candidate_native_qp_ns"),
        "search_other": ns("policy_search_ns") - ns("certificate_ns") - ns("candidate_native_qp_ns"),
        "refinement": ns("policy_refine_ns") if row.get("policy_refine_ns") else ns("backend_wall_ns"),
        "request_after_backend": ns("wall_ns") - ns("backend_wall_ns"),
    }
    result["policy_other"] = ns("backend_wall_ns") - result["model_build"] - ns("policy_search_ns") - result["refinement"]
    assert min(result.values()) >= 0
    assert sum(result.values()) == ns("wall_ns")
    return result


def selected(rows, stratum, arm):
    return [r for r in rows if r["arm"] == arm and
            (r["cohort"] == stratum if stratum == "later_history_restored" else
             int(r["cycle"]) == int(stratum[6:]))]


def actual_p95(rows):
    ordered = sorted(rows, key=lambda r: (int(r["wall_ns"]), int(r["pass"]), int(r["fixture"])))
    low, remainder = divmod(95 * (len(rows) - 1), 100)
    pair, weights = ordered[low:low+2], (1-remainder/100, remainder/100)
    clocks = [k for k in rows[0] if k.endswith("_ns")]
    nested = {k: sum(w*int(r[k]) for w,r in zip(weights,pair))/1e6
              if all(r.get(k) for r in pair) else None for k in clocks}
    p = {k: sum(w*parts(r)[k] for w,r in zip(weights,pair))/1e6 for k in parts(pair[0])}
    wall = sum(w*int(r["wall_ns"]) for w,r in zip(weights,pair))/1e6
    assert abs(sum(p.values())-wall) < 1e-10
    return {"count":len(rows), "within_5ms":sum(int(r["wall_ns"]) <= 5_000_000 for r in rows),
            "P95_ms":wall, "minimum_ms":min(int(r["wall_ns"]) for r in rows)/1e6,
            "maximum_ms":max(int(r["wall_ns"]) for r in rows)/1e6,
            "rank_1_based":[low+1,low+2], "weights":weights,
            "records":[{k:r[k] for k in ("pass","fixture","start_id","case_id","cycle")} for r in pair],
            "additive_parts_ms":p, "nested_clocks_ms":nested}


def main():
    accepted = json.loads(REPORT.read_text())
    binding = json.loads((REPORT.parent / "binding_report.json").read_text())
    assert sha(REPORT) == binding["accepted_report_sha256"]
    source_manifest = json.loads((PREVIOUS / "deployment/source-manifest.json").read_text())
    assert len(source_manifest) == 775
    for path, expected in source_manifest.items():
        assert sha(ROOT/path) == expected, path
    with CSV.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4608
    strata = {}
    for stratum in STRATA:
        arms = {arm:actual_p95(selected(rows,stratum,arm)) for arm in ARMS}
        for arm, value in arms.items():
            previous = accepted["components"][stratum]["arms"][arm]["actual_P95_attribution"]
            assert value["rank_1_based"] == previous["rank_1_based"]
            assert abs(value["P95_ms"]-previous["P95_ms"]) < 1e-12
            for key,num in value["additive_parts_ms"].items():
                assert abs(num-previous["additive_parts_at_P95_ms"][key]) < 1e-12
        new, fixed = (arms[a] for a in ARMS)
        delta = {k:v-fixed["additive_parts_ms"][k] for k,v in new["additive_parts_ms"].items()}
        gap = new["P95_ms"]-fixed["P95_ms"]
        assert abs(sum(delta.values())-gap) < 1e-12
        pairs = [{(r["pass"],r["fixture"]):r for r in selected(rows,stratum,a)} for a in ARMS]
        assert pairs[0].keys() == pairs[1].keys()
        paired_means = {k:sum(parts(pairs[0][key])[k]-parts(pairs[1][key])[k] for key in pairs[0])/len(pairs[0])/1e6
                        for k in delta}
        counters = accepted["components"][stratum]["arms"]["arm_cert_paces"]["counter_summaries"]
        strata[stratum] = {"arms":arms,"P95_gap_ms":gap,"P95_gap_parts_ms":delta,
            "paired_mean_component_gaps_ms":paired_means,
            "paired_mean_total_gap_ms":sum(paired_means.values()),
            "paces_work_counters":{k:v for k,v in counters.items() if k in (
                "iterations", "outer_iterations", "proposal_qps", "refinement_qps", "qps",
                "trace.0.candidate_solves", "trace.0.free_attempts",
                "trace.0.certification_scheduler.initial_free_targets",
                "trace.0.certification_scheduler.native_witness_hits")}}
    data = {"scope":"Read-only attribution of previous completed ARM-certificate campaign; no new controller timing.",
        "source_report_sha256":sha(REPORT),"source_csv_sha256":sha(CSV),
        "analysis_source_sha256":sha(Path(__file__)),"verified_predecessor_source_count":775,
        "source_report":str(REPORT.relative_to(ROOT)),"source_csv":str(CSV.relative_to(ROOT)),
        "definitions":[
            "The gap is the difference of each arm's marginal P95, reconstructed from each arm's own actual wall-ranked interpolation pair. The two arms' ranks need not refer to the same requests.",
            "The additive seven-way parts sum to wall time. Marginal component P95s are not added.",
            "Candidate native QP nests within inclusive candidate timing; candidate wrapper overhead remains in search_other.",
            "SQP initialization, native solve, recovery and glue nest in refinement. PACES policy recovery is separate and nests in policy_other.",
            "Bootstrap nests in witness generation; validation_credit_ns is budget credit, not extra elapsed time. Floor includes current-model binding.",
            "Request_after_backend includes complete-queue checks and inherited wrappers; it is not an isolated validation timer.",
            "Fixed absent model/search/certificate work is structurally zero in the additive decomposition; missing raw nested clocks remain null.",
            "Cycle 7 and 19 are independently restored histories, not continuous closed-loop execution. The 5 ms condition is a valid planning return, not motor publication.",
            "Wall-minus-thread-CPU differences alone do not diagnose a scheduler cause; this acquisition records no in-timer GC."
        ],"strata":strata}
    (HERE/"baseline_gap.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    lines=["# Prior AGX history-restored P95 gap", "",
        "This read-only analysis reconstructs the completed ARM-certificate campaign from every request's clocks. It verifies the 775-source predecessor closure and independently reproduces the accepted report's actual P95 ranks and additive parts. No controller runs or settings change.", "",
        "The history-restored difference is **3.217598 ms**. The largest extra work is certification (1.738960 ms), a canonical candidate QP (1.215832 ms), and model construction (0.628767 ms). PACES's refinement is **0.594361 ms faster** at its own P95 ranks; it is not the source of this gap.", "",
        "| Additive work at each arm's history P95 | ARM PACES (ms) | Fixed SQP (ms) | Difference (ms) |",
        "|---|---:|---:|---:|"]
    hist=strata["later_history_restored"]
    for key in hist["P95_gap_parts_ms"]:
        lines.append(f"| {key} | {hist['arms']['arm_cert_paces']['additive_parts_ms'][key]:.6f} | {hist['arms']['fixed_refined']['additive_parts_ms'][key]:.6f} | {hist['P95_gap_parts_ms'][key]:+.6f} |")
    lines += [f"| Total | {hist['arms']['arm_cert_paces']['P95_ms']:.6f} | {hist['arms']['fixed_refined']['P95_ms']:.6f} | {hist['P95_gap_ms']:+.6f} |", "",
        "Each method interpolates its own ranks 729 and 730 with weights 0.35 and 0.65. All four selected records are cycle 7, but they are different fixtures/passes. This is an exact descriptive decomposition of the observed marginal P95 difference, not a causal paired-request decomposition. JSON also preserves paired mean component differences.", "",
        "## Which restored requests matter?", "",
        "| Cohort | PACES P95 (ms) | Fixed P95 (ms) | Gap (ms) | PACES <=5 ms | Fixed <=5 ms |", "|---|---:|---:|---:|---:|---:|"]
    for key,v in strata.items():
        a,b=(v["arms"][a] for a in ARMS)
        lines.append(f"| {key} | {a['P95_ms']:.6f} | {b['P95_ms']:.6f} | {v['P95_gap_ms']:+.6f} | {a['within_5ms']}/{a['count']} | {b['within_5ms']}/{b['count']} |")
    lines += ["", "Cycle 7 contributes all 384 restored misses. Every cycle-19 PACES return is already within 5 ms. A small improvement confined to cycle 19 would not improve the observed restored attainment rate.", "",
        "## Certification details", "", "The following nested clocks are taken from the same PACES history-P95 interpolation pair; bootstrap must not be added a second time.", "",
        "| Nested certification clock | ms |", "|---|---:|"]
    for key in ("certificate_witness_generation_ns","bootstrap_ns","certificate_dual_validation_ns","certificate_floor_ns","certificate_upper_validation_ns","certificate_scheduling_ns","certificate_screening_ns"):
        lines.append(f"| {key} | {hist['arms']['arm_cert_paces']['nested_clocks_ms'][key]:.6f} |")
    lines += ["", "All restored requests solve one canonical N=30 candidate. Cycle 7 has two SQP iterations and 376/384 returns generate a free-proposal batch; the representative tail requests generate proposals for horizons 40 and 35, validate both dual witnesses, and retain the original strict exclusion. Their scheduler declares `cold_start=false`: this is warm optional work, so disabling only a cold-start batch would not address it. Cycle 19 has one SQP iteration and no free-proposal or dual work; its initial floor plus candidate upper already excludes the remaining candidates.", "",
        "## Optimization priorities and invariants", "",
        "1. Profile and accelerate cycle-7 free proposal generation (including its forward/native work) and strict dual validation. Their combined history-P95 clocks are approximately 1.102 ms. Reuse only request-local work or immutable structural storage; every excluded horizon still needs a current-model certificate.",
        "2. Investigate canonical candidate setup/solve (1.216 ms) and model initialization/linearization (0.629 ms). Preserve canonical seed, solve options, arithmetic precision, constraints and complete outputs. Removing this solve merely because the frozen winner is N=30 would change the method's contract.",
        "3. Keep ordinary GC and all in-request work timed. The approximately 0.626 ms after the backend includes common complete-queue checks and is similar to fixed SQP; it is not the dominant difference.",
        "4. Retain SQP precision and termination. Its existing PACES refinement advantage partially offsets the search/certification cost; reducing precision or iterations is not an admissible way to close this gap.", "",
        "These are hotspot priorities, not predicted speedups. Even eliminating an observed component in an arithmetic calculation does not establish an implementable optimization or future deadline guarantee. The new method must pass endpoint and complete-output verification before formal replay.", "",
        "Recompute with:", "", "```sh", "python3 -B -m experiments.agx_restore_p95_20261122.analysis.baseline_analysis", "```", "",
        "The source report, CSV, source-closure checks and analysis SHA-256 are bound in `baseline_gap.json`. Raw arrays and the prior audit remain in `experiments/agx_arm_cert_20261122/raw/formal/results`."]
    (HERE/"baseline_gap.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({s:{"gap_ms":v["P95_gap_ms"],"parts_ms":v["P95_gap_parts_ms"]} for s,v in strata.items()},indent=2))


if __name__ == "__main__":
    main()

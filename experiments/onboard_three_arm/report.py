"""Recompute the three-arm board report from complete immutable replay logs.

This module never runs a solver or advances a plant. The source-bound numerical
verifier owns certificate/seed/constraint acceptance. This layer independently
rechecks all raw clocks, full returned arrays, cohort/order counts and statistics.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARMS = ("full", "paces", "fixed_refined")
COHORTS = ("first", "later_history_restored")
BOARDS = {
    "orangepi5max": {"name": "Orange Pi 5 Max 16 GB", "model": "RK3588 OPi 5 Max"},
    "agx_orin64gb": {"name": "NVIDIA Jetson AGX Orin 64 GB", "model": "NVIDIA Jetson AGX Orin Developer Kit"},
}
INPUT_SHA = "85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901"
OBJECTIVE_FIELDS = ("J", "common_rollout_J", "local_QP_J", "verified_local_QP_upper", "solver_nominal_J")
ARRAY_FIELDS = ("queue", "raw_queue", "raw_controls", "states", "nominal_states", "residuals",
                "initial_controls", "initial_refinement_costates")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def array_hash(array):
    """Shape-bound little-endian float64 bytes, including signed zero."""
    a = np.asarray(array, dtype="<f8", order="C")
    return hashlib.sha256(json.dumps(list(a.shape)).encode() + b"\n" + a.tobytes(order="C")).hexdigest()


def array_difference(full, fixed):
    result = {"full_present": full is not None, "fixed_present": fixed is not None}
    if full is None or fixed is None:
        return result | {"both_absent": full is None and fixed is None,
                         "shape_equal": False, "complete_bitwise_equal": False}
    a, b = np.asarray(full, dtype=np.float64), np.asarray(fixed, dtype=np.float64)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    same = a.shape == b.shape
    result |= {"full_shape": list(a.shape), "fixed_shape": list(b.shape), "finite": finite,
               "full_sha256": array_hash(a), "fixed_sha256": array_hash(b), "shape_equal": same,
               "complete_bitwise_equal": bool(same and finite and a.tobytes() == b.tobytes()),
               "full_array_max_abs_error": float(np.max(np.abs(b-a), initial=0.)) if same and finite else None}
    # Different horizons are never padded or truncated for the full-match flag.
    if a.ndim >= 1 and b.ndim == a.ndim and a.shape[1:] == b.shape[1:] and finite:
        n = min(len(a), len(b))
        error = b[:n] - a[:n]
        result["common_prefix_diagnostic"] = {
            "stages": n, "max_abs_error": float(np.max(np.abs(error), initial=0.)),
            "rms_error": float(np.sqrt(np.mean(error * error))) if error.size else 0.,
            "per_coordinate_max_abs_error": np.max(np.abs(error), axis=0).tolist() if n else None,
            "scope": "Overlapping stages only; never a complete-queue identity check"}
        result["unmatched_suffixes"] = {
            "full_stages": len(a)-n, "fixed_stages": len(b)-n,
            "full_sha256": array_hash(a[n:]), "fixed_sha256": array_hash(b[n:]),
            "full_max_abs_command_or_state": float(np.max(np.abs(a[n:]), initial=0.)),
            "fixed_max_abs_command_or_state": float(np.max(np.abs(b[n:]), initial=0.))}
    return result


def fixed_difference(full, fixed, arrival_price):
    scalars = {}
    for key in OBJECTIVE_FIELDS:
        a, b = full.get(key), fixed.get(key)
        both = a is not None and b is not None
        if both:
            require(np.isfinite(a) and np.isfinite(b), "Nonfinite objective")
        scalars[key] = {"full": a, "fixed": b, "both_present": both,
                        "fixed_minus_full": float(b-a) if both else None}
        if key == "J":
            scalars[key]["comparable_semantics"] = False
    # These two scores share a definition. Raw return J does not: fixed's raw J
    # is its nominal SQP score at physical price .05; Full's J is re-priced.
    price = .05
    f = float(full["common_rollout_J"])
    q = float(fixed["common_rollout_J"])
    full_score = f + (arrival_price-price)*int(full["T"])
    fixed_score = q + (arrival_price-price)*int(fixed["T"])
    return {"full_horizon": full["T"], "fixed_horizon": fixed["T"],
        "horizon_equal": full["T"] == fixed["T"], "raw_objectives": scalars,
        "nominal_sqp_score": {"price_per_stage":price,"full":full.get("solver_nominal_J"),
            "fixed":fixed.get("J"),"fixed_minus_full":None if full.get("solver_nominal_J") is None else float(fixed["J"]-full["solver_nominal_J"])},
        "common_physical_rollout_score": {"price_per_stage": price, "full": f, "fixed": q, "fixed_minus_full": q-f},
        "repriced_feasible_rollout_score": {"price_per_stage": arrival_price,
            "full": full_score, "fixed": fixed_score, "fixed_minus_full": fixed_score-full_score},
        "arrays": {key: array_difference(full.get(key), fixed.get(key)) for key in ARRAY_FIELDS},
        "scope": "Raw J has different method semantics. Common physical/repriced rollout scores are same-input predicted costs at each returned horizon, not measured execution cost or a common-horizon optimization oracle."}


def statistics(rows):
    require(rows, "Empty statistics population")
    values = np.asarray([r["wall_ms"] for r in rows], dtype=float)
    require(np.isfinite(values).all() and (values >= 0).all(), "Invalid request clocks")
    timely = sum(r["valid"] and r["wall_ms"] <= 5. for r in rows)
    return {"count": len(rows), "P50_ms": float(np.quantile(values, .5)),
        "P95_ms": float(np.quantile(values, .95)), "P99_ms": float(np.quantile(values, .99)),
        "max_ms": float(np.max(values)), "valid_returns": sum(r["valid"] for r in rows),
        "valid_complete_queue_within_5ms": timely, "valid_complete_queue_within_5ms_rate": timely / len(rows),
        "gc_collection_ms": sum(r["gc_ms"] for r in rows)}


def error_statistics(values):
    a = np.asarray(values, dtype=float)
    require(len(a) and np.isfinite(a).all(), "Missing descriptive errors")
    return {"count": len(a), "min": float(a.min()), "P50": float(np.quantile(a, .5)),
            "P95": float(np.quantile(a, .95)), "max": float(a.max()),
            "max_abs": float(np.max(np.abs(a))), "mean": float(a.mean())}


def score_statistics(records, field):
    """Retain paired deltas; normalize the group means only when nonzero."""
    result = error_statistics([r[field]["fixed_minus_full"] for r in records])
    full_mean = float(np.mean([r[field]["full"] for r in records]))
    fixed_mean = float(np.mean([r[field]["fixed"] for r in records]))
    return result | {"mean_full": full_mean, "mean_fixed": fixed_mean,
        "delta_of_means": fixed_mean-full_mean,
        "relative_delta_ratio_of_means_percent": 100.*(fixed_mean-full_mean)/full_mean if full_mean != 0. else None,
        "relative_definition": "100 * (mean(fixed) - mean(Full)) / mean(Full), not the mean of per-input percentages; null when mean(Full) is zero"}


def analyze(source, *, board="orangepi5max"):
    from experiments.certificate_closed_loop.audit import compare, decision_hash, same_numeric
    from . import replay, worker

    source = Path(source).resolve()
    require(board in BOARDS, "Unknown board: " + board)
    sources = {}

    def record(path):
        path = Path(path)
        require(path.is_file(), "Missing measured artifact: " + str(path))
        label = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        sources[label] = digest(path)
        return path

    def read(name):
        return json.loads(record(source / name).read_text())

    summary, registration, completion = read("summary.json"), read("registration.json"), read("completion.json")
    require(completion["summary_sha256"] == digest(source / "summary.json")
            and completion["verified_within_board"] is True and summary["verified_within_board"] is True
            and summary["protocol_complete"] is True and not summary["check_failures"]
            and summary["checks"] and all(v is True for v in summary["checks"].values()),
            "Numerical acceptance or completion hash failed")
    require(summary["registration_sha256"] == digest(source / "registration.json"), "Registration hash mismatch")
    require(registration["policy"] == replay.policy() and summary["scope"] == replay.policy(), "Policy changed")
    require(registration["sources"] == replay.source_manifest(), "Registered source closure changed")
    for name, sha in registration["sources"].items():
        require(digest(record(ROOT / name)) == sha, "Registered source hash mismatch: " + name)
    require(registration["adapter"] == worker.binding(), "Native adapter binding changed")
    require(digest(record(source / "inputs.json")) == INPUT_SHA, "Frozen input bytes changed")
    samples = read("inputs.json")
    cohorts = ["first" if s["previous_controls"] is None else "later_history_restored" for s in samples]
    require(len(samples) == 144 and Counter(cohorts) == {"first":48, "later_history_restored":96}
            and len({s["input_sha256"] for s in samples}) == 120, "Registered input census changed")
    schedule = list(replay.schedule())
    require(registration["schedule_sha256"] == value_hash([[p,i,list(a)] for p,i,a in schedule]), "Schedule hash mismatch")
    raw_names = [f"pairs-{p:03d}.jsonl.gz" for p in range(6)]
    require(sorted(p.name for p in source.glob("pairs-*.jsonl.gz")) == raw_names, "Wrong raw shard census")
    for name, sha in summary["raw_sha256"].items():
        require(digest(record(source / name)) == sha, "Raw checksum differs: " + name)
    require(set(summary["raw_sha256"]) == set(raw_names) | {"setup.json", "closed.json"}, "Wrong raw hash census")
    setup, closed = read("setup.json"), read("closed.json")
    require(set(setup) == set(closed) == set(ARMS), "Missing setup/close arm")
    for arm in ARMS:
        require(setup[arm]["affinity"] == closed[arm]["affinity"] == registration["affinity"]
                and len(registration["affinity"]) == 1, "Affinity changed")
        require(setup[arm]["gc_enabled"] is True and closed[arm]["gc_enabled"] is True
                and setup[arm]["gc_threshold"] == closed[arm]["gc_threshold"] == setup["full"]["gc_threshold"],
                "Normal GC configuration changed")
        require(setup[arm]["runtime"] == closed[arm]["runtime"], "Runtime attestation changed")

    timing, differences, paired = [], [], []
    stable, order_counts, horizon_counts = defaultdict(set), Counter(), Counter()
    identity_counts, gc_counts = Counter(), {a:[0,0,0] for a in ARMS}
    arrival_price = float(registration["config"]["arrival_price"])
    count = 0
    comparisons_path = record(source / "comparisons.jsonl.gz")
    with gzip.open(comparisons_path, "rt") as diagnostics:
        for name in raw_names:
            with gzip.open(source / name, "rt") as stream:
                for line in stream:
                    require(count < len(schedule), "Extra raw group")
                    row = json.loads(line)
                    p, i, order = schedule[count]
                    require((row["pass"],row["fixture"],row["order"]) == (p,i,list(order))
                            and row["input_sha256"] == samples[i]["input_sha256"] and set(row["outputs"]) == set(ARMS),
                            "Raw order/input/arm mismatch")
                    saved_line = diagnostics.readline()
                    require(bool(saved_line), "Missing numerical diagnostic")
                    saved = json.loads(saved_line)
                    require((saved["pass"],saved["fixture"]) == (p,i) and saved["passed"] is True
                            and all(v is True for v in saved["checks"].values()), "Failed source-bound numerical diagnostic")
                    outputs = row["outputs"]
                    agreement = compare(outputs["full"], outputs["paces"])
                    require(agreement["bitwise"] is True, "Full/PACES complete identity failed")
                    identity_counts["complete_bitwise"] += 1
                    order_counts[i,tuple(order)] += 1
                    difference = fixed_difference(outputs["full"], outputs["fixed_refined"], arrival_price)
                    differences.append({"pass":p,"fixture":i,"input_sha256":samples[i]["input_sha256"],"cohort":cohorts[i],**difference})
                    for arm, plan in outputs.items():
                        valid = "error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True
                        require(valid, "Invalid retained return; campaign cannot be accepted")
                        n = int(plan["T"])
                        require(arm != "fixed_refined" or n == 30, "Fixed horizon changed")
                        for key,shape in {"queue":(n,4),"raw_queue":(n,4),"raw_controls":(n,4),"states":(n+1,12),"nominal_states":(n+1,12),"residuals":(4,)}.items():
                            require(np.shape(plan.get(key)) == shape and np.isfinite(plan[key]).all(), "Incomplete/nonfinite array: " + arm + "/" + key)
                        if arm != "fixed_refined":
                            require(same_numeric(plan["previous_controls"], samples[i]["previous_controls"])
                                    and plan["elapsed_stages"] == samples[i]["elapsed_stages"], "Recorded history changed")
                            require(type(plan.get("certificate_ns")) is int and plan["certificate_ns"] > 0, "Missing certificate accounting")
                            trace = plan["search_trace"][0]
                            require(plan["certificate_ns"] == trace["certificate_ns"] == sum(trace["certificate_components_ns"].values()), "Certificate component sum mismatch")
                            require(plan["certificate_ns"] + trace["native_qp_ns"] <= plan["policy_component_ns"]["search"]
                                    <= plan["backend_wall_ns"] <= plan["wall_ns"], "Certification escaped the complete request timer")
                            cert = plan["certificate_ns"] / 1e6
                        else:
                            require("certificate_ns" not in plan, "Fixed baseline acquired an undeclared certificate workload")
                            cert = None  # not applicable, not a measured zero clock
                        for clock in ("wall_ns","thread_cpu_ns","gc_collection_ns"):
                            require(type(plan.get(clock)) is int and plan[clock] >= 0, "Invalid raw clock")
                        require(len(plan["gc_collections"]) == len(plan["gc_generation_ns"]) == 3
                                and plan["gc_collection_ns"] == sum(plan["gc_generation_ns"]), "Incomplete GC accounting")
                        gc_counts[arm] = [a+b for a,b in zip(gc_counts[arm],plan["gc_collections"])]
                        stable[arm,i].add(decision_hash(plan))
                        horizon_counts[arm,cohorts[i],n] += 1
                        timing.append({"pass":p,"fixture":i,"arm":arm,"cohort":cohorts[i],
                            "wall_ms":plan["wall_ns"]/1e6,"cpu_ms":plan["thread_cpu_ns"]/1e6,
                            "gc_ms":plan["gc_collection_ns"]/1e6,"certificate_ms":cert,
                            "certificate_status":"not_applicable" if cert is None else "measured_in_total", "valid":valid})
                    for arm in ("paces","fixed_refined"):
                        paired.append({"pass":p,"fixture":i,"cohort":cohorts[i],"arm":arm,
                            "delta_wall_ms_vs_full":(outputs[arm]["wall_ns"]-outputs["full"]["wall_ns"])/1e6})
                    count += 1
        require(not diagnostics.readline(), "Extra numerical diagnostic")
    require(count == 864 and len(timing) == 2592 and len(stable) == 432
            and all(len(v)==1 for v in stable.values()) and len(order_counts) == 864
            and set(order_counts.values()) == {1}, "Three-arm census, order balance or repeat identity failed")
    recorded_timing = list(csv.DictReader(record(source / "timing.csv").open()))
    require(len(recorded_timing) == 2592, "Missing timing rows")
    clocks = {(int(r["pass"]),int(r["fixture"]),r["arm"]):r for r in recorded_timing}
    require(len(clocks)==2592, "Duplicate timing rows")
    for row in timing:
        old = clocks[row["pass"],row["fixture"],row["arm"]]
        require(old["cohort"] == row["cohort"] and all(float(old[k]) == row[k] for k in ("wall_ms","cpu_ms","gc_ms")), "CSV/raw timing mismatch")
        if row["certificate_ms"] is not None:
            require(float(old["certificate_ms"]) == row["certificate_ms"], "CSV/raw certification mismatch")
        else:
            require(old["certificate_ms"] == "", "Fixed certification must be not applicable, not a measured zero")
        require(old["valid"] == str(row["valid"]), "CSV/raw validity mismatch")

    rows = [{"arm":a,"cohort":c,**statistics([r for r in timing if (r["arm"],r["cohort"])==(a,c)])} for c in COHORTS for a in ARMS]
    expected = {(r["arm"],r["cohort"]):r for r in summary["aggregate"]}
    require(len(expected)==len(summary["aggregate"])==6, "Wrong aggregate census")
    for row in rows:
        require(row["count"] == (288 if row["cohort"] == "first" else 576), "Wrong denominator")
        require(all(expected[row["arm"],row["cohort"]][k] == v for k,v in row.items()), "Saved aggregate mismatch")
    per_pass = [{"pass":p,"arm":a,"cohort":c,**statistics([r for r in timing if (r["pass"],r["arm"],r["cohort"])==(p,a,c)])} for p in range(6) for c in COHORTS for a in ARMS]
    saved_per_pass = {(r["pass"],r["arm"],r["cohort"]):r for r in summary["per_pass"]}
    require(len(saved_per_pass) == len(summary["per_pass"]) == 36
            and all(saved_per_pass.get((r["pass"],r["arm"],r["cohort"])) == r for r in per_pass), "Per-pass aggregate mismatch")
    contrasts = []
    for c in COHORTS:
        for reference, method in (("full","paces"),("full","fixed_refined"),("fixed_refined","paces")):
            a,b = expected[reference,c],expected[method,c]
            by_arm = {arm:{(r["pass"],r["fixture"]):r["wall_ms"] for r in timing if r["arm"]==arm and r["cohort"]==c} for arm in (reference,method)}
            deltas = [by_arm[method][key]-value for key,value in by_arm[reference].items()]
            contrasts.append({"cohort":c,"reference":reference,"method":method,"pairs":len(deltas),
                "delta_P50_ms":b["P50_ms"]-a["P50_ms"],"delta_P95_ms":b["P95_ms"]-a["P95_ms"],
                "P95_ratio_reference_over_method":a["P95_ms"]/b["P95_ms"],
                "paired_delta_P50_ms":float(np.quantile(deltas,.5)),"paired_delta_P95_ms":float(np.quantile(deltas,.95)),
                "within_5ms_count_delta":b["valid_complete_queue_within_5ms"]-a["valid_complete_queue_within_5ms"]})
    difference_summary = []
    for c in COHORTS:
        selected = [d for d in differences if d["cohort"] == c]
        difference_summary.append({"cohort":c,"comparisons":len(selected),"horizon_matches":sum(d["horizon_equal"] for d in selected),
            "full_horizons":dict(Counter(d["full_horizon"] for d in selected)),
            "fixed_horizons":dict(Counter(d["fixed_horizon"] for d in selected)),
            "common_physical_rollout_score_delta":score_statistics(selected,"common_physical_rollout_score"),
            "repriced_feasible_rollout_score_delta":score_statistics(selected,"repriced_feasible_rollout_score"),
            "commands":{field:{"same_shape":sum(d["arrays"][field]["shape_equal"] for d in selected),
                "complete_bitwise_matches":sum(d["arrays"][field]["complete_bitwise_equal"] for d in selected),
                "max_full_array_error_equal_shape":max((d["arrays"][field]["full_array_max_abs_error"] for d in selected if d["arrays"][field]["shape_equal"]),default=None),
                "max_common_prefix_error":max(d["arrays"][field]["common_prefix_diagnostic"]["max_abs_error"] for d in selected),
                "full_unmatched_suffix_stages_total":sum(d["arrays"][field]["unmatched_suffixes"]["full_stages"] for d in selected),
                "fixed_unmatched_suffix_stages_total":sum(d["arrays"][field]["unmatched_suffixes"]["fixed_stages"] for d in selected)} for field in ("queue","raw_queue","raw_controls")}})
    record(Path(__file__))
    hardware = {}
    for name in ("hardware-before.json","hardware-after.json"):
        p = source / "metadata" / name
        if not p.is_file():
            p = source.parent / "metadata" / name
        if p.is_file():
            hardware[name] = json.loads(record(p).read_text())
            require(hardware[name].get("model") == BOARDS[board]["model"],
                    "Hardware model does not match selected report board: " + board)
    report = {"schema":1,"status":"Measured and verified","board":BOARDS[board]["name"],
        "registered_records":144,"unique_input_hashes":120,"passes":6,"three_arm_groups":count,"returns":len(timing),
        "rows":rows,"per_pass":per_pass,"contrasts":contrasts,
        "full_paces_complete_bitwise_matches":identity_counts["complete_bitwise"],"cross_pass_identity":True,
        "fixed_differences":difference_summary,"selected_horizons":[{"arm":a,"cohort":c,"horizon":n,"returns":k} for (a,c,n),k in sorted(horizon_counts.items())],
        "gc_collections_by_generation_and_arm":gc_counts,"software":registration["software"],"affinity":registration["affinity"],"hardware":hardware,
        "sources":dict(sorted(sources.items())),"definitions":{
            "first":"No previous queue after native/interpreter initialization, not process cold boot",
            "later":"Recorded state and complete history restored independently, not an uninterrupted closed loop",
            "five_ms":"Valid complete planning queue within the service timer, not actuator publication",
            "certificate":"Full/PACES recorded online certification is inside total latency; fixed SQP has no horizon-exclusion certificate workload (not applicable, not a missing time replaced by zero)",
            "timing":registration["policy"]["timing"],"outside_timer":registration["policy"]["outside_timer"],
            "objective":"Raw return J has different method semantics. Common physical rollout and re-priced feasible rollout scores use the same definitions, at each method's returned horizon; neither is executed task cost.",
            "commands":"All complete sequences and shapes are retained. Different-length arrays have no full-array error; separately labeled common-prefix diagnostics and unmatched-suffix hashes never establish whole-queue identity.",
            "statistics":"Linear quantiles include every return and all six repetitions. Repetitions are not independent new inputs; no confidence interval is inferred.",
            "comparison":"Use this interleaved three-arm run for method contrasts. Earlier two-arm board results are a separate historical acquisition."}}
    return report,differences,timing


def latex_table(report):
    lines = [r"% Generated from all measured three-arm replay records.",r"\begin{tabular}{llrrrr}",r"\toprule",
             r"Cohort & Method & Returns & P50 (ms) & P95 (ms) & $\leq 5$ ms \\",r"\midrule"]
    labels = {"full":"Full","paces":"PACES","fixed_refined":r"Fixed $N=30$"}
    for row in report["rows"]:
        c = "First" if row["cohort"] == "first" else "History restored"
        lines.append(f"{c} & {labels[row['arm']]} & {row['count']} & {row['P50_ms']:.3f} & {row['P95_ms']:.3f} & {row['valid_complete_queue_within_5ms']}/{row['count']} " + r"\\")
    return "\n".join(lines + [r"\bottomrule",r"\end{tabular}",""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", choices=tuple(BOARDS), default="orangepi5max",
                        help="Board label and default input/output paths; checked against recorded hardware model")
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    args.source = args.source or HERE / args.board / "results"
    args.out = args.out or HERE / "data" / (args.board + "_20261122")
    report,differences,timing = analyze(args.source, board=args.board)
    outputs = {"report.json":json_text(report),"metrics.csv":csv_text(report["rows"]),"contrasts.csv":csv_text(report["contrasts"]),
               "request_timings.csv":csv_text(timing),"fixed_differences.json":json_text(differences),"latency_table.tex":latex_table(report)}
    require(args.source.resolve() != args.out.resolve(), "Do not overwrite raw results")
    if args.check:
        for name,text in outputs.items():
            require((args.out/name).is_file() and (args.out/name).read_text()==text,"Generated report differs: "+name)
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        for name,text in outputs.items():
            (args.out/name).write_text(text)
    print(json_text({"verified":True,"groups":report["three_arm_groups"],"returns":report["returns"],"rows":report["rows"],"output":str(args.out.resolve())}))


if __name__ == "__main__":
    main()

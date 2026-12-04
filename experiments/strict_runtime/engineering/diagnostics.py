"""Reconstruct paper comparisons and GC overlap from complete, published strict_runtime raw shards."""
import argparse
import ast
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import json
import math

import numpy as np

from experiments.strict_runtime import _reuse
from scripts import check_certificate_closed_loop_statistics as raw

ARMS = raw.MODES
AUDIT_ARMS = ARMS[:3]
PERMUTATIONS = tuple(permutations(AUDIT_ARMS))
GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))


def equal(actual, expected, field):
    if type(actual) is float and type(expected) in (float, int):
        ok = math.isclose(actual, expected, abs_tol=raw.ATOL, rel_tol=raw.RTOL)
    else:
        ok = actual == expected
    if not ok:
        raise ValueError(f"{field} differs: raw={actual!r}, saved={expected!r}")


def percentile_ms(values_ns, q):
    return float(np.percentile(values_ns, q)) * 1e-6 if values_ns else None


def reduction_percent(candidate, baseline):
    return 100 * (candidate / baseline - 1) if baseline else None


def overlap(wall, gc, span):
    """Sharp duration bounds for two subsets of the same single-thread request clock."""
    if span is None:
        return None
    if any(type(x) is not int or not 0 <= x <= wall for x in (gc, span)):
        raise ValueError("Component duration outside enclosing request window")
    return [max(0, gc + span - wall), min(gc, span)]


def gc_event(plan, key):
    # Callback durations are accumulated before wall_ns closes. Each listed phase
    # occupies a subset of this return. Nested phase bounds may never be added.
    wall, gc = plan["wall_ns"], plan["gc_collection_ns"]
    generation = plan["gc_generation_ns"]
    if (type(wall) is not int or wall < 0 or len(generation) != 3
            or any(type(value) is not int or value < 0 for value in generation)
            or sum(generation) != gc):
        raise ValueError("Invalid per-return GC clock")
    backend = plan.get("backend_wall_ns")
    phases = plan.get("policy_component_ns", {})
    trace = (plan.get("search_trace") or [{}])[0]
    spans = {"backend": backend, "outside_backend": None if backend is None else wall - backend,
             "search": phases.get("search"), "free_bootstrap": trace.get("certification_scheduler", {}).get("bootstrap_ns"),
             "refinement": phases.get("refine"), "sqp_solve": plan.get("component_ns", {}).get("solve")}
    return {"key": key, "wall_ns": wall, "gc_ns": gc, "gc_generation_ns": generation,
            "collections": plan["gc_collections"], "reclaimed": plan["gc_collected_objects"],
            "thread_cpu_ns": plan.get("thread_cpu_ns"), "voluntary_switches": plan.get("voluntary_context_switches"),
            "involuntary_switches": plan.get("involuntary_context_switches"), "phase_ns": spans,
            "gc_phase_overlap_ns": {k: overlap(wall, gc, value) for k, value in spans.items()}}


class Tail:
    """First observation in archive order breaks exact ties. Retain the joint timings at both maxima."""
    def __init__(self):
        self.count = 0
        self.positive = []
        self.wall_max = self.gc_max = None

    def add(self, plan, key):
        self.count += 1
        event = gc_event(plan, key)
        if self.wall_max is None or event["wall_ns"] > self.wall_max["wall_ns"]:
            self.wall_max = event
        if self.gc_max is None or event["gc_ns"] > self.gc_max["gc_ns"]:
            self.gc_max = event
        if event["gc_ns"]:
            self.positive.append(event)

    def summary(self):
        return {"attempted": self.count, "positive_gc": len(self.positive),
                "maximum_request": self.wall_max, "maximum_gc": self.gc_max,
                "same_return_at_both_maxima": self.wall_max["key"] == self.gc_max["key"],
                "gc_above_5ms": sum(e["gc_ns"] > 5_000_000 for e in self.positive),
                "generation_2_returns": sum(bool(e["collections"][2]) for e in self.positive),
                # Every positive-duration sample carries its own bound; a missing timer stays null.
                # For omitted zero-GC samples every recorded phase has overlap [0,0].
                "positive_gc_columns": ["key", "wall_ns", "gc_generation_ns",
                                        "phase_durations_ns", "gc_phase_overlap_lower_ns"],
                "phase_columns": list(self.wall_max["phase_ns"]),
                "positive_gc_samples": [[e["key"], e["wall_ns"], e["gc_generation_ns"],
                    list(e["phase_ns"].values()),
                    [None if bounds is None else bounds[0] for bounds in e["gc_phase_overlap_ns"].values()]]
                    for e in self.positive]}


def measured(data, registration, metrics):
    from experiments.bounded_quad.bounded_quad import MAX_MOTOR
    directory = data / "measured"
    manifest = raw.read(directory / "manifest.json")
    registered = registration["schedules"]["measured"]
    equal(manifest["registration_sha256"], raw.digest(data / "registration.json"), "physical registration")
    equal(manifest["expected_episodes"], 768, "formal measured census")
    equal(len(registered), 768, "registered measured census")
    files = {s["file"]: s["sha256"] for s in manifest["archives"]}
    equal(list(files), [f"episodes-{i:03d}.jsonl.gz" for i in range(len(files))], "shard numbering")
    equal(sorted(files), sorted(p.name for p in directory.glob("episodes-*.jsonl.gz")), "measured shard set")
    cursor = 0
    observations, tails = defaultdict(dict), defaultdict(Tail)
    for shard in manifest["archives"]:
        path = raw.child(directory, shard["file"])
        equal(raw.digest(path), shard["sha256"], path.name)
        cases = 0
        for e in raw.rows(path):
            task = registered[cursor]
            equal({k:e[k] for k in task}, task, f"registered episode {cursor}")
            cursor += 1
            cases += 1
            key = e["phase"], e["budget_ms"], e["mode"]
            case = e["case_id"]
            if case in observations[key]:
                raise ValueError("Duplicate closed-loop case")
            observations[key][case] = raw.observe(e, "measured", MAX_MOTOR)
            for plan in e["plans"]:
                if plan["delivery_status"] != "busy":
                    tails[key].add(plan, [case, plan["cycle"]])
        equal(cases, shard["episodes"], path.name + " census")
    equal(cursor, manifest["episodes"], "raw measured census")
    equal(cursor, len(registered), "full measured schedule")
    groups = []
    for phase, budget in GROUPS:
        (saved,) = [g for g in metrics["measured_groups"] if (g["phase"],g["budget_ms"]) == (phase,budget)]
        methods, contrasts = {}, {}
        candidate = observations[phase, budget, "paces"]
        for arm in ARMS:
            pool = observations[phase, budget, arm]
            equal(set(pool), set(candidate), "same closed-loop cases")
            summary = raw.aggregate(list(pool.values()), "measured")
            equal(summary["episodes"], 48, "order/budget/arm flight count")
            methods[arm] = {k: summary[k] for k in (
                "episodes", "requests", "p95_ms", "first_p95_ms", "first_tick", "successes", "completed")}
            for field, value in methods[arm].items():
                equal(value, saved["methods"][arm]["physical_checks"][field], (phase, budget, arm, field))
            tail = tails[phase, budget, arm].summary()
            for field, value in (("requests_max_ms", tail["maximum_request"]["wall_ns"] * 1e-6),
                                 ("gc_collection_ms_max", tail["maximum_gc"]["gc_ns"] * 1e-6)):
                equal(value, saved["methods"][arm]["statistics"][field], (phase,budget,arm,field))
            methods[arm]["tails"] = tail
        for arm in ("previous_paces", "full", "fixed_refined"):
            other = observations[phase,budget,arm]
            complete = sorted(c for c in candidate if candidate[c]["completed"] and other[c]["completed"])
            left = math.fsum(candidate[c]["cost"] for c in complete)
            right = math.fsum(other[c]["cost"] for c in complete)
            cost = reduction_percent(left, right)
            cp, bp = methods["paces"]["p95_ms"], methods[arm]["p95_ms"]
            reference = saved["current_minus_comparator"][arm]
            for key, value in (("paired_complete_cost_cases", len(complete)),
                               ("paired_complete_left_cost_sum", left), ("paired_complete_right_cost_sum", right),
                               ("paired_sum_cost_change_percent", cost), ("paces_minus_p95_ms", cp-bp)):
                equal(value, reference[key], (phase,budget,arm,key))
            first = lambda o: o["first_tick"] is not None and 0 <= o["first_tick"] <= 1
            transitions = Counter((first(candidate[c]), first(other[c])) for c in candidate)
            contrasts[arm] = {"candidate_minus_other_p95_ms": cp-bp, "p95_change_percent": reduction_percent(cp,bp),
                "first_installations_both": transitions[True,True], "candidate_only": transitions[True,False],
                "other_only": transitions[False,True], "neither": transitions[False,False],
                "complete_pairs": len(complete), "excluded_cases": sorted(set(candidate)-set(complete)),
                "candidate_cost_sum": left, "other_cost_sum": right, "paired_cost_change_percent": cost,
                "reported_cost_95ci_percent": [reference["paired_sum_cost_change_percent_"+s] for s in ("low","high")]}
        groups.append({"phase":phase,"budget_ms":budget,"methods":methods,"candidate_minus":contrasts})
    return groups


def matched(directory, metrics, registration_hash):
    inputs, reg = raw.read(directory / "inputs.json"), raw.read(directory / "registration.json")
    saved = raw.read(directory / "summary.json")
    proof = metrics["same_input"]
    equal(raw.digest(directory / "summary.json"), proof["audit_sha256"], "published audit summary")
    equal(saved, proof["summary"], "published audit evidence")
    equal(reg["inputs_sha256"], raw.digest(directory / "inputs.json"), "registered matched inputs")
    equal(reg["provenance"]["campaign_registration_sha256"], registration_hash, "audit registration parent")
    equal(raw.digest(directory / "registration.json"), saved["registration_sha256"], "audit declaration")
    equal(len(inputs), 144, "matched fixture count")
    equal(reg["passes"], 6, "balanced pass count")
    equal(saved["verified"], True, "same-input verdict")
    equal(saved["protocol_complete"], True, "same-input protocol")
    raw_files = {f"pairs-{p:03d}.jsonl.gz" for p in range(6)}
    equal(set(saved["raw_files"]), raw_files, "audit shard declarations")
    equal({p.name for p in directory.glob("pairs*.jsonl.gz")}, raw_files, "audit shards")
    pairs, tails = [], defaultdict(Tail)
    for p in range(6):
        file = directory / f"pairs-{p:03d}.jsonl.gz"
        equal(raw.digest(file), saved["raw_files"][file.name], file.name)
        indices = list(range(len(inputs)))
        if p % 2:
            indices.reverse()
        for i, row in zip(indices, raw.rows(file), strict=True):
            source = inputs[i]
            equal((row["pass"], row["fixture"], tuple(row["order"]), row["input_sha256"]),
                  (p, i, PERMUTATIONS[(p+i)%6], source["input_sha256"]), "audit return input/order")
            results = row["outputs"]
            equal(set(results), set(AUDIT_ARMS), "audit arms")
            if not all(raw.decision_equal(results["paces"], results[arm]) for arm in ("full", "previous_paces")):
                raise ValueError(f"Matched decisions differ in pass {p}, fixture {i}")
            pairs.append((p, i, source["cycle"], source["previous_controls"] is None,
                          {arm: plan["wall_ns"] for arm, plan in results.items()}))
            for arm, plan in results.items():
                tails[arm].add(plan, [p, i, source["case_id"], source["cycle"]])
    saved_rows = {(None,r["arm"],r["cohort"]):r for r in saved["aggregate"]}
    saved_rows.update({(r["pass"],r["arm"],r["cohort"]):r for r in saved["per_pass"]})
    summary = []
    for pass_id in [None, *range(6), "passes_1_to_5"]:
        by_pass = [row for row in pairs if pass_id is None or row[0] == pass_id
                   or pass_id == "passes_1_to_5" and row[0] > 0]
        for cohort, selected in (("all", by_pass), ("first", [r for r in by_pass if r[2]==0]),
            ("later", [r for r in by_pass if r[2]!=0]), ("cold", [r for r in by_pass if r[3]]),
            ("warm", [r for r in by_pass if not r[3]])):
            arm_summary = {}
            for arm in AUDIT_ARMS:
                ns = [r[4][arm] for r in selected]
                arm_summary[arm] = {"median_ms":percentile_ms(ns,50), "p95_ms":percentile_ms(ns,95)}
                if (pass_id,arm,cohort) in saved_rows:
                    ref = saved_rows[pass_id,arm,cohort]
                    equal(len(ns), ref["count"], (pass_id,arm,cohort,"count"))
                    for q in ("median","p95"):
                        equal(arm_summary[arm][q+"_ms"], ref["wall_ms"][q], (pass_id,arm,cohort,q))
            contrasts = {}
            for arm in ("previous_paces","full"):
                dt = [r[4]["paces"] - r[4][arm] for r in selected]
                per_fixture = defaultdict(list)
                for row, d in zip(selected,dt):
                    per_fixture[row[1]].append(d)
                medians = [float(np.median(v)) for v in per_fixture.values()]
                contrasts[arm] = {"paired_median_delta_ms":percentile_ms(dt,50),
                    "median_of_fixture_median_deltas_ms":percentile_ms(medians,50),
                    "faster_pairs":sum(d < 0 for d in dt),
                    "equal_pairs":dt.count(0), "slower_pairs":sum(d > 0 for d in dt),
                    "paired_median_change_percent":float(np.median([
                        reduction_percent(r[4]["paces"],r[4][arm]) for r in selected])) if selected else None,
                    "p95_change_percent":reduction_percent(arm_summary["paces"]["p95_ms"],arm_summary[arm]["p95_ms"])}
            summary.append({"pass":"all" if pass_id is None else pass_id,"cohort":cohort,
                "matched_pairs":len(selected),"arms":arm_summary,"candidate_minus":contrasts})
    return {"groups":summary, "tails":{arm:tails[arm].summary() for arm in AUDIT_ARMS}}


def sampled_replay(path):
    record = raw.read(path)
    probe = _reuse.HERE / "gc_probe.py"
    timer = _reuse.ROOT / "experiments/first_tick/run.py"
    equal(raw.digest(probe), record["probe_sha256"], "engineering GC probe source")
    if record["mode"] != "worker-child":
        raise ValueError("Stack classification requires a worker-child replay")
    func = next(n for n in ast.parse(timer.read_text()).body if getattr(n,"name","") == "timed_request")
    start = next(n.lineno for n in func.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == "began")
    stop = next(n.lineno for n in func.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == "result['wall_ns']")
    samples = []
    collector = record["replay"]["collector"]
    for sample in collector["samples"]:
        stack = sample["frames_inner_first"]
        lines = [frame[2] for frame in stack if frame[:2] == ["experiments.first_tick.run","timed_request"]]
        timing = "unresolved"
        if len(lines) == 1:
            if start < lines[0] < stop:
                timing = "inside_wall_timer"
            elif stop < lines[0] <= func.end_lineno:
                timing = "after_wall_timer"
        samples.append({"phase":sample["phase"],"generation":sample["generation"],
            "duration_ns":sample["duration_ns"],"collected":sample["collected"],"timing":timing,
            "trigger_frame":stack[0][:3],"timed_request_line":lines[0] if len(lines)==1 else None})
    return {"artifact_sha256":raw.digest(path), "timer_source_sha256":raw.digest(timer),
            "complete_output_matches":record["replay"]["complete_output_matches"],
            "unsampled":collector["unsampled"],"observations":collector["observations"],"samples":samples,
            "scope":"Measured stack triggers in the separate engineering replay only."}


def build(campaign, report_path=None, gc_replay=None):
    campaign = Path(campaign)
    data, audit = campaign / "data", campaign / "audit"
    rp = Path(report_path) if report_path else campaign / "report"
    reg = raw.read(data / "registration.json")
    if reg.get("study") != "strict_runtime" or reg.get("engine_bindings") != _reuse.bindings() or reg["smoke"]:
        raise ValueError("Diagnostics require a formal strict_runtime archive")
    pub, metrics = raw.read(rp / "publication.json"), raw.read(rp / "plot_data.json")
    record_sha = raw.digest(data / "registration.json")
    for item in (pub,metrics):
        equal(item["registration_sha256"],record_sha,"report/campaign registration")
        equal(item["study"], reg["study"],"report study")
        equal(item["engine_bindings"],reg["engine_bindings"],"report bindings")
    equal(pub["ready"], True, "publication gate")
    for source in ("experiments/first_tick/run.py", "experiments/certificate_closed_loop/audit.py"):
        equal(raw.digest(_reuse.ROOT/source), reg["sources"][source], "recorded timer/audit source")
    if len(metrics["measured_groups"]) != 4:
        raise ValueError("Expected all four measured order/budget groups")
    equal(raw.digest(rp / "plot_data.json"), pub["files"]["plot_data.json"], "published plot data")
    physical = metrics["physical_verification"]
    equal(physical["route"],"supplemental_predeclared","physical route")
    equal(physical["supplemental"]["summary_sha256"],raw.digest(campaign/"supplemental/summary.json"),"native replay")
    equal(physical["supplemental"]["summary"], raw.read(campaign/"supplemental/summary.json"), "native replay summary")
    equal(physical["supplemental"]["summary"]["verified"], True, "native replay verdict")
    completion = raw.read(data / "completion.json")
    for field in ("run_completed", "sources_unchanged", "runtime_unchanged"):
        equal(completion[field], True, "physical completion " + field)
    equal(completion["error"], None, "physical completion error")
    equal(completion["registration_sha256"],record_sha,"physical completion")
    measured_hash = raw.digest(data / "measured/manifest.json")
    equal(measured_hash,completion["files"]["measured/manifest.json"],"completed measured manifest")
    equal(measured_hash,metrics["component_statistics"]["raw_files"]["measured/manifest.json"],"published measured manifest")
    outcome = {"study":reg["study"], "registration_sha256":record_sha, "publication_sha256":raw.digest(rp/"publication.json"),
        "measured_manifest_sha256":measured_hash, "audit_summary_sha256":metrics["same_input"]["audit_sha256"],
        "diagnostic_source_sha256":raw.digest(__file__), "independent_statistics_source_sha256":raw.digest(raw.__file__),
        "physical_groups":measured(data,reg,metrics), "matched_input":matched(audit,metrics,record_sha),
        "definitions":{"first_and_later":"Source cycles 0 versus 7 and 19. Cold/warm depend on complete prior controls.",
            "pass":"Zero-based. passes_1_to_5 pools the remaining five passes; all pools all six.",
            "paired_median":"Median of candidate minus comparator within each pass and fixture. Fixture-balanced median first takes the within-fixture median of these differences.",
            "cost":"100 times the ratio of paired full-duration cost sums minus 100; intervals copied from the verified paired start-cluster bootstrap.",
            "gc":"Formal GC durations are inside the recorded request timer. phase overlap in ns is bounded by max(0, GC+phase-wall) and min(GC, phase). Overlapping phase bounds must not be added. Outside-backend includes pre/post backend work within the timer. Source lines require a separate stack sample.",
            "sample_keys":"Physical [case, cycle] within order/budget/arm. Audit [pass, fixture, case, source cycle] within arm. Archive order breaks ties."}}
    if gc_replay is not None:
        outcome["engineering_stack_samples"] = sampled_replay(gc_replay)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--report",type=Path,help="Verified report, defaults to CAMPAIGN/report")
    parser.add_argument("--gc-replay",type=Path,help="Optional stack-bearing engineering worker replay")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = build(args.campaign,args.report,args.gc_replay)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result,stream,sort_keys=True,separators=(",",":"),allow_nan=False)
        stream.write("\n")
    print(f"Verified {len(result['physical_groups'])} measured groups and {len(result['matched_input']['groups'])} matched input summaries.")


if __name__ == "__main__":
    main()

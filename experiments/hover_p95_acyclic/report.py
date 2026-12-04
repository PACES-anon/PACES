"""Score each order and budget with all requests from each resampled start kept together."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.hover_free_first.report import ANCHOR, CONDITIONS, cost_pct, costs, latency, number
from experiments.hover_install_tick.compare_cost import GROUPS, digest, interval, read_csv, truth
from experiments.rental_hover_repeat.frozen_inputs import read, write
from experiments.runtime_allocation.diagnostics.latency_bootstrap import start_draws

MODES = ("paces", "second_30", "optimized", "fixed_refined")


def tail_components(records):
    """Attribute the two wall-time ranks defining P95 with their quantile weights."""
    timed = sorted((r for r in records if r["wall_ns"]), key=lambda r: (
        int(r["wall_ns"]),r["case_id"],int(r["cycle"])))
    if not timed:
        return None
    low, weight = divmod(95*(len(timed)-1),100)
    pair = (timed[low], timed[min(low+1,len(timed)-1)])
    keys = ("wall_ns", "thread_cpu_ns", "wall_minus_thread_cpu_ns", "gc_collection_ns",
            "prediction_ns", "certificate_ns", "native_qp_ns", "witness_generation_ns",
            "dual_validation_ns", "face_generation_ns", "upper_validation_ns", "policy_refine_ns", "sqp_solve_ns")
    return {key.removesuffix("_ns"):sum(w*int(r[key]) for w,r in zip((100-weight,weight),pair))/100e6
            for key in keys if all(r[key] for r in pair)}


def monitoring(data, window):
    path = data / "core-stats.csv"
    if not path.exists():
        return None
    rows = defaultdict(list)
    for r in read_csv(path):
        stamp = datetime.fromisoformat(r["utc"]).timestamp()
        if window[0]/1e9 <= stamp <= window[1]/1e9:
            rows[int(r["cpu"])].append(r)
    summary = {}
    for cpu, group in sorted(rows.items()):
        if len(group) < 2:
            continue
        first, last = group[0], group[-1]
        counters = {k:int(last[k])-int(first[k]) for k in
                    ("user","nice","system","idle","iowait","irq","softirq","steal")}
        ticks = sum(counters.values())
        summary[str(cpu)] = dict(samples=len(group), counter_delta=counters,
                                 busy_percent=100*(ticks-counters["idle"]-counters["iowait"])/ticks if ticks else None)
    return dict(sample_sha256=digest(path), cores=summary)


def host_details(data, window):
    """Describe low-frequency host observations without attributing a request."""
    path = data / "host-stats.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    records = [r for r in records if window[0]/1e9 <= datetime.fromisoformat(r["utc"]).timestamp() <= window[1]/1e9]
    frequencies = {}
    for cpu in ("23", "47"):
        values = [int(r["frequency_khz"][cpu]) for r in records if r["frequency_khz"].get(cpu)]
        if values:
            frequencies[cpu] = dict(samples=len(values), minimum=min(values),
                                    median=float(np.median(values)), maximum=max(values))
    groups = {}
    if len(records) > 1:
        first, last = records[0]["cgroup_cpu"], records[-1]["cgroup_cpu"]
        for path_name in sorted(set(first) & set(last)):
            def counters(text):
                return {line.split()[0]: int(line.split()[1]) for line in (text or "").splitlines()}
            a, b = counters(first[path_name]["cpu.stat"]), counters(last[path_name]["cpu.stat"])
            groups[path_name] = dict(counter_delta={k:b[k]-a[k] for k in sorted(set(a) & set(b))},
                                    initial_limits={k:v for k,v in first[path_name].items() if k != "cpu.stat"},
                                    final_limits={k:v for k,v in last[path_name].items() if k != "cpu.stat"})
    return dict(source_sha256=digest(path), samples_in_window=len(records),
                frequency_khz=frequencies, observed_cgroups=groups,
                scope="One-second observer and ancestor-cgroup counters; frequency samples and aggregate accounting cannot uniquely attribute an individual request delay")


def summarize(data):
    paths = {key: data / name for key, name in
             (("registration", "flight-registration.json"), ("manifest", "flight-manifest.json"),
              ("verification", "verification.json"), ("episodes", "episodes.csv"), ("requests", "requests.csv"))}
    hashes = {key: digest(path) for key, path in paths.items()}
    reg, manifest, audit = (read(paths[k]) for k in ("registration", "manifest", "verification"))
    context_path = data / "host-context.json"
    if digest(context_path) != manifest["host_context_sha256"]:
        raise ValueError("Host context differs from the acquisition manifest")
    hashes["host_context"] = digest(context_path)
    starts = sorted(read(ANCHOR)["starts"], key=lambda row: row["start_id"])
    keys = [(s["start_id"], disturbance) for s in starts for disturbance in CONDITIONS]
    draws, _ = start_draws([s | {"index": i} for i, s in enumerate(starts)])
    count = len(keys) * len(MODES) * len(GROUPS)
    if (not audit["verified"] or audit["episodes"] != count or manifest["episodes"] != count
            or len(reg["tasks"]) != count or reg["smoke"] or tuple(reg["modes"]) != MODES
            or reg["policy"] != "actual" or reg["prediction"] is not True
            or reg["protocol_sha256"] != digest(Path(__file__).with_name("PROTOCOL.md"))
            or reg["independent_inputs_sha256"] != digest(ANCHOR)
            or audit["source_sha256"] != digest(Path(__file__).with_name("verify.py"))
            or audit["registration_sha256"] != manifest["registration_sha256"]
            or audit["registration_sha256"] != hashes["registration"] or audit["manifest_sha256"] != hashes["manifest"]
            or audit["requests_csv_sha256"] != hashes["requests"] or audit["episodes_csv_sha256"] != hashes["episodes"]):
        raise ValueError("Unverified or incomplete campaign")
    episodes = read_csv(paths["episodes"])
    requests = defaultdict(list)
    for r in read_csv(paths["requests"]):
        requests[(r["phase"], int(r["budget_ms"]), r["start_id"], r["condition"], r["mode"])].append(r)
    if len(episodes) != count or len(requests) != count:
        raise ValueError("Missing or duplicate flights")
    reports = []
    for phase, budget in GROUPS:
        rows = [r for r in episodes if r["phase"] == phase and int(r["budget_ms"]) == budget]
        methods, samples, costs_by_start, captured = {}, {}, {}, {}
        for mode in MODES:
            selected = {(r["start_id"], r["condition"]): r for r in rows if r["mode"] == mode}
            if set(selected) != set(keys):
                raise ValueError("Unmatched registered starts or disturbances")
            matched = [selected[key] for key in keys]
            timings, samples[mode] = latency(matched, requests, draws)
            cost = costs(matched)
            costs_by_start[mode] = None if cost is None else cost.reshape(len(starts), len(CONDITIONS)).sum(axis=1)
            captured[mode] = np.array([truth(r["success"]) for r in matched])
            misses = []
            for key, ep in zip(keys, matched, strict=True):
                by5 = number(ep, "first_install_tick") == 1
                if by5 != truth(ep["first_by_5ms"]):
                    raise ValueError("First motor tick and delivery flag disagree")
                if not by5:
                    first = next(r for r in requests[(phase, budget, *key, mode)] if int(r["cycle"]) == 0)
                    misses.append(dict(start_id=key[0], disturbance=key[1], status=first["status"],
                                      timers={k:number(first,k) for k in
                                              ("wall_ns","thread_cpu_ns","gc_collection_ns","certificate_ns",
                                               "native_qp_ns","policy_refine_ns","candidate_solves","iterations")}))
            records = [q for key in keys for q in requests[(phase,budget,*key,mode)]]
            valid = [r for r in records if r["wall_ns"]]
            collections = [r for r in valid if int(r["gc_collection_ns"] or 0) > 0]
            gc_summary = dict(requests=len(collections),
                              total_ms=sum(int(r["gc_collection_ns"]) for r in collections)/1e6,
                              maximum_ms=max((int(r["gc_collection_ns"]) for r in collections), default=0)/1e6,
                              pauses_over_5ms=[{k:r[k] for k in ("case_id","cycle","wall_ns","gc_collection_ns")}
                                               for r in collections if int(r["gc_collection_ns"]) > 5000000])
            methods[mode] = dict(at_wall_p95_ms=tail_components(records),
                                 gc=gc_summary, max_wall_ms=max(int(r["wall_ns"]) for r in valid)/1e6,
                                 converged=sum(truth(r["converged"]) for r in valid),
                                 fallback=sum(truth(r["refinement_fallback"]) for r in valid),
                                 first5=len(keys)-len(misses), first_misses=misses, latency=timings,
                                 capture=int(captured[mode].sum()), flights=len(matched),
                                 mean_cost=None if cost is None else float(cost.mean()),
                                 completed=sum(truth(r["completed"]) for r in matched),
                                 second_horizons=dict(Counter(r["second_horizon"] for r in matched)),
                                 **{k:sum(int(r[k]) for r in matched) for k in
                                    ("scheduled","submitted","on_time","raw_violations","applied_violations")})
        contrasts = {}
        for reference in ("second_30", "paces", "fixed_refined"):
            x, y = (costs_by_start[m] for m in ("optimized", reference))
            delta = {}
            if x is not None and y is not None:
                delta.update(cost_percent=float(cost_pct(x,y,0)), cost_ci95_percent=interval(cost_pct(x[draws],y[draws],1)))
            delta["new_capture_failures"] = int((captured[reference] & ~captured["optimized"]).sum())
            for k in ("first","later","pooled"):
                if samples["optimized"][k] is not None and samples[reference][k] is not None:
                    delta[k+"_p95_ms"] = dict(
                        difference=methods["optimized"]["latency"][k]["p95_ms"] - methods[reference]["latency"][k]["p95_ms"],
                        ci95=interval(samples["optimized"][k] - samples[reference][k]))
            contrasts[reference] = delta
        reports.append(dict(order=phase, budget_ms=budget, methods=methods, optimized_minus=contrasts))
    return dict(previous_implementation="experiments.hover_p95.backend",
                optimized_implementation="experiments.hover_p95_acyclic.backend",
                flights=count, starts=len(starts), registered_requests=audit["scheduled_requests"],
                draws=len(draws), holdout_sha256=digest(ANCHOR), input_sha256=hashes,
                source_sha256=digest(Path(__file__)), host_monitor=monitoring(data,manifest["flight_window_unix_ns"]),
                host_detail=host_details(data,manifest["flight_window_unix_ns"]),
                groups=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, summarize(args.data))

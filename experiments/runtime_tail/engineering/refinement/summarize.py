"""Summarize paired recovery and native-phase evidence without rerunning it."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def distribution(values, scale=1.):
    return {f"p{p}":float(np.percentile(values, p))*scale for p in (5, 50, 95, 100)}


def correlation(left, right):
    return float(np.corrcoef(left, right)[0, 1]) if np.std(left) and np.std(right) else None


def main():
    result = {"scope":"Engineering on original eight development starts only; phase timers overlap; no frequency/cache attribution",
              "sources":{}, "plain":[], "diagnostic":{}}
    for kind in ("plain", "diagnostic"):
        path = HERE/kind/"pairs.jsonl.gz"
        result["sources"][kind] = hashlib.sha256(path.read_bytes()).hexdigest()
        records = []
        with gzip.open(path, "rt") as source:
            for line in source:
                row = json.loads(line)
                entry = {k:row[k] for k in ("population", "order", "case_id", "cycle", "mismatches")}
                entry["mode"] = {}
                for mode in ("legacy", "arrays"):
                    observed = row["diagnostics"][mode]
                    item = {"wall_ns":observed["outer_wall_ns"], "cpu_ns":observed["outer_cpu_ns"],
                            "gc_events":observed["gc_events"],
                            "recover_ns":row[mode]["component_ns"]["recover"],
                            "solve_ns":row[mode]["component_ns"]["solve"],
                            "iterations":row[mode]["iterations"], "fallback":row[mode]["refinement_fallback"]}
                    if kind == "diagnostic":
                        calls = observed["native"]["exact"]+observed["native"]["fallback"]
                        item["native_calls"] = len(calls)
                        for field in ("wall_ns", "cpu_ns", "minor_faults", "major_faults",
                                      "voluntary_switches", "involuntary_switches"):
                            item["native_"+field] = sum(c[field] for c in calls)
                        item["phases_s"] = {key:sum(c["phases_s"][key] for c in calls)
                                             for key in calls[0]["phases_s"]}
                    entry["mode"][mode] = item
                records.append(entry)
        if kind == "plain":
            for population in ("explicit", "fixed"):
                for order in ("primary", "reverse"):
                    rows = [r for r in records if r["population"] == population and r["order"] == order]
                    result["plain"].append({"population":population, "order":order, "pairs":len(rows),
                        "recovery_saved_us":distribution([r["mode"]["legacy"]["recover_ns"]-r["mode"]["arrays"]["recover_ns"] for r in rows], .001),
                        "native_solve_delta_arrays_minus_legacy_us":distribution([r["mode"]["arrays"]["solve_ns"]-r["mode"]["legacy"]["solve_ns"] for r in rows], .001)})
            continue
        flat = [m for r in records for m in r["mode"].values()]
        clean = [r for r in records if not any(m["gc_events"] for m in r["mode"].values())]
        delta = lambda key:[r["mode"]["arrays"][key]-r["mode"]["legacy"][key] for r in clean]
        phase_delta = lambda key:[(r["mode"]["arrays"]["phases_s"][key]-r["mode"]["legacy"]["phases_s"][key])*1e9 for r in clean]
        summary = {"pairs":len(records), "mismatches":sum(bool(r["mismatches"]) for r in records),
            "gc_free_pairs":len(clean), "fallback_calls":sum(m["fallback"] for m in flat),
            "native_calls":sum(m["native_calls"] for m in flat),
            "native_totals":{key:sum(m["native_"+key] for m in flat)
                             for key in ("minor_faults", "major_faults", "voluntary_switches", "involuntary_switches")},
            "paired_native_wall_delta_us":distribution(delta("native_wall_ns"), .001),
            "paired_native_cpu_delta_us":distribution(delta("native_cpu_ns"), .001),
            "native_wall_vs_cpu_delta_correlation":correlation(delta("native_wall_ns"), delta("native_cpu_ns")),
            "native_wall_vs_phase_delta_correlation":{key:correlation(delta("native_wall_ns"), phase_delta(key))
                                                      for key in flat[0]["phases_s"]},
            "phase_arrays_minus_legacy_delta_us":{key:distribution(phase_delta(key), .001) for key in flat[0]["phases_s"]}}
        worst = sorted(clean, key=lambda r:r["mode"]["arrays"]["native_wall_ns"]-r["mode"]["legacy"]["native_wall_ns"], reverse=True)[:10]
        summary["largest_paired_native_regressions"] = worst
        # Same observed state/seed is repeated in opposite ordering. This is a
        # native execution variability check, not an attribution to hardware.
        index = {(r["population"], r["case_id"], r["cycle"], r["order"]):r for r in records}
        repeated = []
        for key, primary in index.items():
            if key[-1] != "primary":
                continue
            reverse = index[key[:-1]+("reverse",)]
            for mode in ("legacy", "arrays"):
                a, b = primary["mode"][mode], reverse["mode"][mode]
                repeated.append({"mode":mode, "wall_delta_ns":b["native_wall_ns"]-a["native_wall_ns"],
                                 "cpu_delta_ns":b["native_cpu_ns"]-a["native_cpu_ns"],
                                 "same_iterations":a["iterations"] == b["iterations"]})
        summary["repeat_order"] = {"pairs":len(repeated), "iteration_mismatches":sum(not r["same_iterations"] for r in repeated),
            "native_wall_delta_us":distribution([r["wall_delta_ns"] for r in repeated], .001),
            "native_wall_vs_cpu_delta_correlation":correlation([r["wall_delta_ns"] for r in repeated], [r["cpu_delta_ns"] for r in repeated])}
        result["diagnostic"] = summary
    (HERE/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"plain":result["plain"], "diagnostic":{k:v for k, v in result["diagnostic"].items() if k != "largest_paired_native_regressions"}}, indent=2))


if __name__ == "__main__":
    main()

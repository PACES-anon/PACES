"""Aggregate request timings per paired input before pooling across observations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def summarize(data):
    with (data/"requests.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    with (data/"protocol.json").open() as fp:
        protocol = json.load(fp)
    paired = {}
    for row in rows:
        key = row["group"], row["case"]
        paired.setdefault(key, {}).setdefault(row["method"], []).append(row)
    methods = tuple(protocol["policies"])
    if len(paired) != protocol["domains"]:
        raise ValueError("incomplete case archive")
    per_case = []
    for (group, name), results in paired.items():
        entry = dict(group=group, case=name)
        for m in methods:
            trials = results[m]
            if (len(trials) != protocol["repeats"]
                    or sorted(int(v["slot"]) for v in trials) !=
                    sorted(list(range(1,len(methods)+1))*(len(trials)//len(methods)))):
                raise ValueError(f"unbalanced repetitions for {name}, {m}")
            for key in ("T","K","qps"):
                values = {int(v[key]) for v in trials}
                if len(values) != 1:
                    raise ValueError(f"{name}: inconsistent {key} across repeats")
                entry[f"{m}_{key}"] = values.pop()
            for key in ("latency_ms","bound_ms"):
                entry[f"{m}_{key}"] = float(np.median([float(v[key]) for v in trials]))
        entry["extra_stages_saved"] = entry["paces_K"] - entry["reach_K"]
        entry["paired_ms_saved"] = entry["paces_latency_ms"] - entry["reach_latency_ms"]
        per_case.append(entry)
    per_case.sort(key=lambda row: row["case"])
    with (data/"paired.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=per_case[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_case)
    aggregate = {}
    for group in ("flight", "dock", "moving", "scout", "all"):
        selected = [r for r in per_case if group == "all" or r["group"] == group
                    or (group == "scout" and r["group"] in ("dock","moving"))]
        n = len(selected)
        summary = dict(inputs=n, horizon_matches=sum(r["full_T"] == r["paces_T"] == r["reach_T"]
                                                      for r in selected))
        for m in methods:
            times = [r[f"{m}_latency_ms"] for r in selected]
            summary[m] = dict(total_stages=sum(r[f"{m}_K"] for r in selected),
                              total_qps=sum(r[f"{m}_qps"] for r in selected),
                              latency_p50_ms=float(np.median(times)),
                              latency_p95_ms=float(np.percentile(times,95)),
                              bound_p50_ms=float(np.median([r[f"{m}_bound_ms"] for r in selected])))
        saved = [r["extra_stages_saved"] for r in selected]
        summary["extra_stages_saved"] = sum(saved)
        summary["extra_stages_fraction"] = sum(saved)/summary["paces"]["total_stages"]
        summary["inputs_fewer_stages"] = sum(x>0 for x in saved)
        summary["inputs_lower_latency"] = sum(r["paired_ms_saved"]>0 for r in selected)
        summary["paired_latency_gain_median_ms"] = float(np.median([r["paired_ms_saved"] for r in selected]))
        aggregate[group] = summary
    (data/"summary.json").write_text(json.dumps(aggregate, indent=2)+"\n")
    return aggregate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    summarize(parser.parse_args().data)

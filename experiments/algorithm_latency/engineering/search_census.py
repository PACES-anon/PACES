"""Read-only census of the preceding campaign's search scheduling paths.

This archive identifies code paths, not candidate admission results. It does
not compute proposed bounds, solve candidates or select scheduling parameters.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def run(data):
    counts, groups, inputs, rows = Counter(), defaultdict(Counter), {}, []
    for path in sorted(Path(data).glob("episodes-*.jsonl.gz")):
        inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                if episode["mode"] != "paces":
                    continue
                for plan in episode["plans"]:
                    for trace in plan["search_trace"]:
                        warm = plan["cycle"] > 0
                        key = f"{'warm' if warm else 'first'}_qp{trace['candidate_solves']}_free{trace['free_attempts']}_face{trace['face_attempts']}"
                        counts[key] += 1
                        group = f"{episode['phase']}_{episode['budget_ms']}ms"
                        groups[group][key] += 1
                        rows.append({"source_file": path.name, "group": group,
                            "case_id": episode["case_id"], "cycle": plan["cycle"], "category": key,
                            "candidate_horizons": trace["order"], "selected_horizon": trace["selected_horizon"],
                            "search_cpu_ns": plan["policy_component_cpu_ns"]["search"],
                            "native_qp_ns": trace["native_qp_ns"], "certificate_ns": trace["certificate_ns"]})
    if len(rows) != 3840:
        raise ValueError("Require the complete preceding 3840-request census")
    return {"schema": 1, "scope": __doc__, "sources": inputs, "counts": dict(counts),
            "groups": {k: dict(v) for k, v in groups.items()}, "requests": rows,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("experiments/cpu_latency/data/measured"))
    parser.add_argument("--out", type=Path, default=Path("experiments/algorithm_latency/engineering/search_census.json"))
    args = parser.parse_args()
    result = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"requests": len(result["requests"]), "counts": result["counts"]}, indent=2))

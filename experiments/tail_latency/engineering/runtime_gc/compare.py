"""Verify and summarize the two fresh-process GC engineering interventions."""
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np


def compare(root):
    summaries = {mode:json.loads((root/mode/"summary.json").read_text()) for mode in ("retained","stream")}
    manifests = {mode:json.loads((root/mode/"manifest.json").read_text()) for mode in summaries}
    same = {}
    groups = []
    checked_raw = 0
    for mode, data in summaries.items():
        manifest = manifests[mode]
        if not manifest["sources_unchanged"] or not manifest["gc_enabled"]:
            raise AssertionError("Numerical source or GC policy changed")
        archive=root/mode/"pairs.jsonl.gz"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["archive_sha256"]:
            raise AssertionError("Raw pair archive changed")
        compact={(r["pass"],r["case_id"],r["cycle"],r["mode"]):r for r in data["requests"]}
        seen=set()
        with gzip.open(archive,"rt") as handle:
            for line in handle:
                pair=json.loads(line)
                for arm in ("full","paces"):
                    key=(pair["pass"],pair["sample"]["case_id"],pair["sample"]["cycle"],arm)
                    if key in seen:
                        raise AssertionError("Duplicate raw request")
                    seen.add(key)
                    result=pair[arm]
                    found={"T":result["T"],"J":result["J"],"local_QP_J":result["local_QP_J"],
                        "raw_controls_sha256":hashlib.sha256(np.asarray(result["raw_controls"],dtype=np.float64).tobytes()).hexdigest(),
                        "motor_queue_sha256":hashlib.sha256(np.asarray(result["queue"],dtype=np.float64).tobytes()).hexdigest()}
                    if compact[key]["identity"] != found:
                        raise AssertionError("Compact motor/objective identity differs from raw archive")
                    for field,value in pair["runtime"][arm].items():
                        if compact[key][field] != value:
                            raise AssertionError("Compact runtime record differs from raw archive")
                    if pair["runtime"][arm]["wall_ns"] != result["wall_ns"]:
                        raise AssertionError("Observed wall time differs from original request timer")
                    checked_raw+=1
        if seen != set(compact):
            raise AssertionError("Compact and complete archives cover different requests")
        for row in data["requests"]:
            key=(row["case_id"],row["cycle"])
            if key in same and same[key] != row["identity"]:
                raise AssertionError("T/J/complete raw controls or motor queue changed")
            same[key]=row["identity"]
        for arm in ("full","paces"):
            selected=[r for r in data["requests"] if r["mode"] == arm]
            timed=("wall_ns","thread_cpu_ns","off_cpu_estimate_ns","gc_wall_ns")
            groups.append({"retention":mode,"arm":arm,"requests":len(selected),
                **{key:{"p50_ms":float(np.percentile([r[key] for r in selected],50))/1e6,
                        "p95_ms":float(np.percentile([r[key] for r in selected],95))/1e6,
                        "maximum_ms":max(r[key] for r in selected)/1e6,
                        "total_ms":sum(r[key] for r in selected)/1e6} for key in timed},
                "gc_requests":sum(bool(r["gc_events"]) for r in selected),
                "gc_by_generation":[sum(e["generation"]==g for r in selected for e in r["gc_events"]) for g in range(3)],
                "involuntary_context_switches":sum(r["involuntary_context_switches"] for r in selected),
                "voluntary_context_switches":sum(r["voluntary_context_switches"] for r in selected),
                "proposal_qps":sum(r["proposal_qps"] for r in selected),
                "refinement_qps":sum(r["refinement_qps"] for r in selected)})
    if manifests["retained"]["pid"] == manifests["stream"]["pid"]:
        raise AssertionError("Expected independent fresh processes")
    for key in ("sources","data_sha256","config","script_sha256"):
        if manifests["retained"][key] != manifests["stream"][key]:
            raise AssertionError(f"Intervention mismatch: {key}")
    examples=[]
    source=summaries["retained"]["requests"]
    for r in sorted(source,key=lambda r:r["gc_wall_ns"],reverse=True)[:5]:
        peers=[x for x in source if (x["mode"],x["case_id"],x["cycle"]) == (r["mode"],r["case_id"],r["cycle"]) and not x["gc_events"]]
        examples.append({"case_id":r["case_id"],"cycle":r["cycle"],"mode":r["mode"],"pass":r["pass"],
                         "wall_ms":r["wall_ns"]/1e6,"thread_cpu_ms":r["thread_cpu_ns"]/1e6,
                         "gc_wall_ms":r["gc_wall_ns"]/1e6,"gc_cpu_ms":r["gc_cpu_ns"]/1e6,
                         "no_gc_same_input_peers":len(peers),
                         "no_gc_same_input_wall_median_ms":float(np.median([x["wall_ns"] for x in peers]))/1e6 if peers else None})
    return {"verified":True,"requests_checked":sum(len(v["requests"]) for v in summaries.values()),
            "raw_archive_hashes_and_compact_records_verified":True,"raw_requests_checked":checked_raw,
            "distinct_inputs":len(same),"T_J_full_raw_U_motor_queue_bitwise_identical":True,
            "source_data_config_and_probe_identical":True,"groups":groups,
            "per_pass":{mode:data["groups"] for mode,data in summaries.items()},
            "largest_retained_gc_spans":examples,
            "manifest_sha256":{mode:hashlib.sha256((root/mode/"manifest.json").read_bytes()).hexdigest() for mode in summaries},
            "interpretation":"This fresh-process engineering intervention directly observes in-request GC pauses in the retained-row run and none in the streamed-row run. Streaming does not improve pooled P95 here. Thread CPU explains nearly all measured wall time; observed off-CPU time is small. GC is a demonstrated source of individual latency spikes, not a universal explanation of tail timing, and these transient GC states cannot retrospectively identify causes in the preceding uninstrumented audit."}


if __name__ == "__main__":
    root=Path(__file__).resolve().parent
    result=compare(root)
    (root/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("per_pass","largest_retained_gc_spans")},indent=2))

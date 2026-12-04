"""Read-only diagnosis of archived same-input timings; no tuning inputs."""
import gzip, hashlib, json
from pathlib import Path
import numpy as np


def diagnose():
    source = Path(__file__).resolve().parents[3]/"horizon_policy/data/same_input/pairs.jsonl.gz"
    with gzip.open(source,"rt") as f:
        rows = [json.loads(line) for line in f]
    groups, signatures = {}, {}
    for phase in ("primary", "reverse"):
        selected = [r for r in rows if r["timing_order"] == phase]
        groups[phase] = {}
        signatures[phase] = {}
        for mode in ("full", "paces"):
            plans = [r[mode] for r in selected]
            keys = list(plans[0]["policy_component_ns"])
            groups[phase][mode] = {
                "count":len(plans),
                "wall_p95_ms":float(np.percentile([p["wall_ns"] for p in plans],95))/1e6,
                "certificate_p95_ms":float(np.percentile([p["certificate_ns"] for p in plans],95))/1e6,
                "component_p95_ms":{key:float(np.percentile([p["policy_component_ns"][key] for p in plans],95))/1e6 for key in keys},
                "proposal_qps":sum(p["proposal_qps"] for p in plans),
                "refinement_qps":sum(p["refinement_qps"] for p in plans)}
        top = sorted(selected, key=lambda r:r["paces"]["wall_ns"], reverse=True)[:8]
        groups[phase]["slowest_paces"] = [{
            "case_id":r["sample"]["case_id"], "cycle":r["sample"]["cycle"],
            "wall_ms":r["paces"]["wall_ns"]/1e6,
            "components_ms":{k:v/1e6 for k,v in r["paces"]["policy_component_ns"].items()},
            "bounds":[{"kind":b.get("kind"), "wall_ms":b["wall_ns"]/1e6,
                       "riccati_solves":b["riccati_solves"], "forward_attempts":b["forward_attempts"]}
                      for b in r["paces"]["search_trace"][0]["bound_evaluations"]]}
            for r in top]
        for row in selected:
            p=row["paces"]; trace=p["search_trace"][0]
            signatures[phase][(row["sample"]["case_id"],row["sample"]["cycle"])]=(
                p["T"],p["proposal_qps"],p["refinement_qps"],tuple(trace["order"]),
                tuple((b.get("kind"),tuple(b["horizons"]),b["riccati_solves"],b["forward_attempts"])
                      for b in trace["bound_evaluations"]))
    return {"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
            "scope":"previous-run diagnosis only; retained observations never used as engineering pilot inputs",
            "matched_work_signatures":sum(signatures["primary"][k]==v for k,v in signatures["reverse"].items()),
            "inputs":len(signatures["primary"]), "groups":groups,
            "interpretation":"Algorithmic work is identical across orders, while wall times differ. This alone does not identify preemption, CPU frequency, garbage collection, or any other runtime cause."}


if __name__ == "__main__":
    print(json.dumps(diagnose(),indent=2))

"""Offline feasibility of a canonical-trajectory prefix dual, never a timing arm."""
import ctypes as ct
from dataclasses import replace
import gzip
import hashlib
import json
from math import inf, nextafter
from pathlib import Path

import numpy as np

from experiments.nonlinear_screen import backend, bounds, controller
from experiments.strict_latency.interval_bounds import IntervalBounds
from experiments.strict_runtime.certificate import PairedBounds

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RAW = ROOT / "experiments/agx_arm_cert_20261122/raw/formal/results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    # This existing development library implements the original nonlinear map.
    # Loading it avoids importing a different CasADi generator on the Mac.
    folder = ROOT / "build/nonlinear_screen_kernel/native_93afd7f668ccb2207af4"
    assert (folder / "runtime.c").read_text() == backend._WRAPPER
    native = backend.NativeFlight.__new__(backend.NativeFlight)
    native.lib = ct.CDLL(str(folder / "runtime.dylib"))
    native.lib.ns_rollout.argtypes = [ct.c_int, backend._DP, backend._DP, backend._DP]
    native.lib.ns_rollout.restype = ct.c_int
    native.lib.ns_linearize.argtypes = [ct.c_int, backend._DP, backend._DP, backend._DP, backend._DP, backend._DP]
    native.lib.ns_linearize.restype = ct.c_int
    native.lib.ns_affine.argtypes = [ct.c_int]*3 + [backend._DP]*6
    native.lib.ns_affine.restype = None
    native.case = replace(backend.reference.case_for(30), price=1.)
    generated = ROOT / "build/agx-restore-prefix-probe"
    verifier = PairedBounds(IntervalBounds(generated, variant="neighbors"), generated)
    samples = json.loads((RAW / "inputs.json").read_text())
    registration = json.loads((RAW / "registration.json").read_text())
    assert registration["config"]["arrival_price"] == native.case.price
    for path, digest in registration["sources"].items():
        assert sha(ROOT/path) == digest, path
    records = []
    archive = RAW / "pairs-000.jsonl.gz"
    with gzip.open(archive,"rt") as stream:
        for line in stream:
            row = json.loads(line)
            sample = samples[row["fixture"]]
            if sample["previous_controls"] is None:
                continue
            trace = row["outputs"]["arm_cert_paces"]["search_trace"][0]
            solved = trace["solved"][0]
            assert solved["N"] == 30 and len(trace["solved"]) == 1
            observed = backend.reference.relative(np.asarray(sample["state"])) + backend.reference.GOAL
            model, _ = controller.model_for(native, observed, np.asarray(trace["nominal_controls"]))
            controls = np.asarray(solved["controls"])
            states = native.affine_rollout(model, controls)
            prefix = replace(model, qf=model.prefix_endpoint)
            witness = bounds.adjoint_witness(prefix, states)
            interval = verifier.bind(prefix).lower(prefix, witness)
            incumbent = verifier.bind(model).upper(model, controls)
            assert interval.usable and incumbent.usable
            transported = {str(h):nextafter(interval.lower + nextafter(model.price*(h-30),-inf),-inf)
                           for h in (35,40,45,50,55,60)}
            records.append({"fixture":row["fixture"], "case_id":sample["case_id"], "cycle":sample["cycle"],
                "input_sha256":sample["input_sha256"], "canonical_horizon":30,
                "prefix_lower":interval.lower,"prefix_upper":interval.upper,
                "incumbent_upper":incumbent.upper,"archived_incumbent_upper":solved["verified_cost_upper"],
                "upper_reconstruction_delta":incumbent.upper-solved["verified_cost_upper"],
                "transported_lowers":transported,
                "strict_exclusions":[int(h) for h,v in transported.items() if v > incumbent.upper],
                "margins":{h:v-incumbent.upper for h,v in transported.items()},
                "old_free_attempts":trace["free_attempts"],
                "old_dual_horizons":[e["horizon"] for e in trace["bound_evaluations"] if e["kind"] == "verified_free_dual"]})
    assert len(records) == 96
    summary = {}
    for cycle in (7,19):
        group = [r for r in records if r["cycle"] == cycle]
        assert len(group) == 48
        summary[str(cycle)] = {"inputs":len(group),
            "old_free_batches":sum(r["old_free_attempts"] for r in group),
            "strict_exclusion_counts":{str(h):sum(h in r["strict_exclusions"] for r in group) for h in (35,40,45,50,55,60)},
            "N35_margin_min":min(r["margins"]["35"] for r in group),
            "N35_margin_max":max(r["margins"]["35"] for r in group),
            "N40_margin_min":min(r["margins"]["40"] for r in group),
            "N40_margin_max":max(r["margins"]["40"] for r in group),
            "maximum_upper_reconstruction_difference":max(abs(r["upper_reconstruction_delta"]) for r in group)}
    result = {"role":"offline_development_feasibility_not_AGX_acceptance_or_latency_evidence",
        "proposal":"Canonical N30 controls -> original native affine rollout -> adjoint with terminal min(q,qf) -> original strict lower h30 -> strictly downward-rounded price increments for every N>30",
        "validity_scope":"For the frozen affine input-box model, a prefix endpoint min(q,qf) is pointwise dominated by both running and final state penalties; all omitted costs are nonnegative. A usable strict lower plus downward-rounded added time cost is a lower bound for every longer horizon. A changed witness can weaken, never invalidate, the exact lower evaluator.",
        "source_sha256":{str(p.relative_to(ROOT)):sha(p) for p in (archive,RAW/"inputs.json",RAW/"registration.json",Path(__file__),folder/"runtime.c",folder/"runtime.dylib")},
        "verified_original_sources":len(registration["sources"]),"host":"Mac arm64 development; not AGX",
        "limitations":["The Mac reconstructs models using an existing native library; original feasible-upper comparisons quantify any cross-platform discrepancy.",
            "No planner executes and no candidate QP or SQP is solved. Archived canonical controls are used only to assess a proposed witness.",
            "This does not alter the current numerical-kernel experiment, its search policy, any frozen source, or any certificate audit.",
            "The result rejects this particular cheap adjoint proposal; it does not prove all prefix witnesses are ineffective."],
        "summary":summary,"records":records}
    (HERE/"prefix_feasibility.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    lines=["# Canonical-trajectory prefix-adjoint feasibility", "",
        "**This candidate does not remove the cycle-7 batch.** In the offline Mac development probe, the prefix adjoint constructed directly from the already solved N=30 trajectory excludes horizon 35 on 0/48 cycle-7 inputs. It excludes horizon 35 on 48/48 cycle-19 inputs, which already needed no free batch in the original search.", "",
        "The probe replaces only the certificate model's terminal weights with `min(q,qf)`, constructs an adjoint from the original native affine rollout of archived canonical controls, evaluates the original strict lower at h=30, and transports it with two downward-rounded time-price operations. This is a valid lower-bound construction for the frozen affine input-box family, but this trajectory's adjoint can be a weak witness for the changed endpoint problem.", "",
        "| Cycle | Inputs | Previous free batches | Exclude 35 | Exclude 40 | N35 margin min / max |", "|---|---:|---:|---:|---:|---:|"]
    for c,v in summary.items():
        lines.append(f"| {c} | {v['inputs']} | {v['old_free_batches']} | {v['strict_exclusion_counts']['35']} | {v['strict_exclusion_counts']['40']} | {v['N35_margin_min']:.6f} / {v['N35_margin_max']:.6f} |")
    lines += ["", "At the first cycle-7 record the strict prefix lower is -74.078619 versus incumbent upper 42.591149. Adding the N=35 price increment remains far below the incumbent. The effect is not a rounding-edge ambiguity.", "",
        f"Across all 96 restored inputs, reconstructing the original feasible upper on the Mac differs from the archived AGX upper by at most {max(abs(r['upper_reconstruction_delta']) for r in records):.6g}. The original wrapper source matches the cached native library's companion source; all 775 predecessor sources remain unchanged. These checks support development feasibility assessment, not AGX endpoint acceptance.", "",
        "No timing claim is made. An implementation could reuse canonical states and native adjoint work, but this particular cheap witness has no cycle-7 exclusion benefit and would add work. Keep it out of the current kernel optimization. A different prefix witness would require its own diagnostic, proof/audit extension and registered comparison; do not use fixture identifiers or observed winners as a selection rule.", "",
        "Reproduce on this Mac with:", "", "```sh", "build/multistep/venv/bin/python -B -m experiments.agx_restore_p95_20261122.analysis.prefix_feasibility", "```", ""]
    (HERE/"prefix_feasibility.md").write_text("\n".join(lines))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()

"""Offline same-runtime shared-face diagnosis; no new solve or timing.

Every arm uses the registered AVX runtime. Full/current/previous output and
source-replay comparisons therefore remain strict bitwise checks. The frozen
first-tick helper preserves every tail, paired component, physical tick and
cost window. Complete shared-face work is added from archived raw fields.
"""
import argparse
import json
from pathlib import Path

from experiments.first_tick.engineering import formal_diagnose as previous
from . import publication_metrics as extraction
from . import probe as work_accounting

HERE = Path(__file__).resolve().parent
digest = previous.digest
measured = previous.measured
paired_cost = previous.paired_cost


def same_input(source):
    result = previous.same_input(source)
    mandatory = ("complete_registered_census", "all_runtime_comparisons_bitwise",
                 "independent_complete_identity_hashes_match", "independent_complete_fallback_hashes_match",
                 "within_arm_repeated_work_matches", "within_arm_complete_nontiming_outputs_match")
    if not all(result[key] for key in mandatory):
        raise ValueError("Same-runtime Full/PACES/previous/source identity or repeat contract failed")
    result["comparison_scope"] = "Same registered AVX backend for Full, PACES and previous PACES; no cross-runtime rounding exception"
    result["strict_identity_checks"] = {key: result[key] for key in mandatory}
    return result


def text(result):
    rendered = previous.text(result)
    replacements = {
        "# First-tick formal diagnosis": "# Shared-face formal diagnosis",
        "python -m experiments.first_tick.engineering.formal_diagnose --data experiments/first_tick/data":
            "python -m experiments.shared_face.engineering.formal_diagnose --data experiments/shared_face/data"}
    for old, new in replacements.items():
        if rendered.count(old) != 1:
            raise ValueError("Inherited report changed; review the same-runtime assumptions")
        rendered = rendered.replace(old, new)
    lines = ["## Complete certificate work", "",
        "These sums include every submitted request and every archived shared trial. Matrix stages are the predeclared free-forward + shared-forward + Riccati proxy; adjoint stages and terminal/dual operations are different work and remain separate. Nested fallback counters are not counted twice. Trial/fallback timings overlap and must not be added to end-to-end latency. Unknown exception work remains unknown.", "",
        "| Population | Pass | Budget | Arm | Requests | Unknown work | Free forward | Shared forward | Riccati | Matrix proxy | Free/shared adjoints | Shared trials (ms) | Trials with fallback (ms) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for population, report in result["certificate_work"].items():
        for group in report["groups"]:
            t = group["totals"]
            lines.append(f"| {population} | {group['pass']} | {group.get('budget_ms','—')} | {group['mode']} | "
                f"{group['submitted_requests']} | {group['unknown_work_requests']} | {t['free_forward_stages']} | "
                f"{t['shared_forward_stages']} | {t['riccati_stages']} | {t['matrix_stages']} | "
                f"{t['free_backward_stages']} / {t['shared_backward_stages']} | "
                f"{t['shared_trial_ns']*1e-6:.6f} | {t['shared_trial_with_fallback_ns']*1e-6:.6f} |")
    lines += ["", "The JSON additionally preserves terminal-factor/dual counts, all failed trial durations and their case identifiers. Engineering fixtures are not mixed into these formal populations.", ""]
    return rendered+"\n"+"\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    registered = previous.read(args.data/"registration.json")
    extraction.verify_mode_configs(registered)
    audit = previous.read(args.data/"same_input/summary.json")
    policy = extraction.verify_comparison_policy(registered, audit)
    if not audit["verified"] or not audit["strict_implementation_identity_verified"]:
        raise ValueError("Formal numerical identity must pass before publication diagnosis")
    same = same_input(args.data/"same_input")
    actual, records = measured(args.data/"measured")
    complete_work = {kind: extraction.certificate_work(args.data/kind,
        previous.read(args.data/kind/"manifest.json"), same_input=kind == "same_input")
        for kind in ("same_input", "measured")}
    if (complete_work["same_input"]["submitted_requests"] != same["requests"] or
            complete_work["measured"]["submitted_requests"] != actual["submitted_requests"]):
        raise ValueError("Certificate-work census differs from the complete timing population")
    result = {"scope": __doc__, "script_sha256": digest(__file__),
        "reused_first_tick_helper_sha256": digest(previous.__file__),
        "reused_execution_tail_helper_sha256": digest(previous.previous.__file__),
        "work_extractor_source_sha256": digest(extraction.__file__),
        "bound_work_accounting_source_sha256": digest(work_accounting.__file__),
        "registration_sha256": digest(args.data/"registration.json"), "comparison_policy": policy,
        "same_input": same, "measured": actual, "installation_cost": paired_cost(records),
        "certificate_work": complete_work}
    del records
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"formal_diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (args.output/"formal_diagnosis.md").write_text(text(result))
    print(json.dumps({"same_input_pairs": same["pairs"], "complete_identity": same["independent_complete_identity_hashes_match"],
        "same_input_p95_regressions": [r["order"] for r in same["previous_paces_p95_regressions"]],
        "measured_episodes": actual["episodes"],
        "complete_certificate_work_known": {k: v["all_work_known"] for k, v in complete_work.items()}}, indent=2))


if __name__ == "__main__":
    main()

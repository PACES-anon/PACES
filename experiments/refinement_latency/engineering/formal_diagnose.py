"""Read-only diagnostics of this study's original formal archives.

The frozen first-tick helper performs same-input percentile-support analysis,
actual-installation accounting and paired execution-cost decomposition. Its
execution-tail dependency verifies raw/source hashes. This wrapper changes only
input/output routing, provenance and the rendered title/reproduction command;
it imports no plant or solver and contains no archived outcome constants.
"""
import argparse
import json
from pathlib import Path

from experiments.first_tick.engineering import formal_diagnose as first_tick

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
same_input = first_tick.same_input
measured = first_tick.measured
paired_cost = first_tick.paired_cost
digest = first_tick.digest


def text(result):
    """Preserve all computed statistics and only change study presentation."""
    rendered = first_tick.text(result)
    rendered = rendered.replace("# First-tick formal diagnosis", "# Refinement-latency formal diagnosis", 1)
    rendered = rendered.replace(
        "python -m experiments.first_tick.engineering.formal_diagnose --data experiments/first_tick/data",
        "python -m experiments.refinement_latency.engineering.formal_diagnose --data experiments/refinement_latency/data")
    rendered = rendered.replace(
        "This helper and its reused engineering helper are outside the numerical registry.",
        "This wrapper and both reused engineering helpers are outside the numerical registry; all three hashes are recorded in JSON.")
    return rendered


def diagnose(data, out_dir=HERE):
    """Generate derived reports only after both complete archives verify."""
    data, out_dir = Path(data), Path(out_dir)
    required = (data/"registration.json", data/"same_input/manifest.json", data/"measured/manifest.json")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Formal archives are not complete; no diagnosis generated: "+", ".join(missing))
    registration = first_tick.read(data/"registration.json")
    config = registration.get("config", {})
    if (registration.get("factory") != "experiments.refinement_latency.controller:make_controller" or
            config.get("refinement_codegen") != "native" or
            type(config.get("refinement_qp_warm_start")) is not int or config["refinement_qp_warm_start"] != 0):
        raise ValueError("Expected this study's registered compiler-only archives; preceding outcomes cannot be relabeled")
    same = same_input(data/"same_input")
    actual, records = measured(data/"measured")
    helpers = (Path(first_tick.__file__).resolve(), Path(first_tick.previous.__file__).resolve())
    result = {
        "scope":"Independent offline clock, float64 execution and cost accounting; no numerical computation rerun",
        "study":"refinement_latency", "source_data":str(data.resolve()),
        "script_sha256":digest(__file__),
        "reused_engineering_helpers_sha256":{str(path.relative_to(ROOT)):digest(path) for path in helpers},
        "registration_sha256":digest(data/"registration.json"),
        "same_input":same, "measured":actual, "installation_cost":paired_cost(records)}
    del records
    rendered = text(result)
    serialized = json.dumps(result, indent=2, allow_nan=False)+"\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir/"formal_diagnosis.json").write_text(serialized)
    (out_dir/"formal_diagnosis.md").write_text(rendered)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    result = diagnose(args.data, args.out_dir)
    same, actual, cost = result["same_input"], result["measured"], result["installation_cost"]
    print(json.dumps({"same_input_pairs":same["pairs"],
        "complete_identity":same["independent_complete_identity_hashes_match"],
        "same_input_p95_regressions":[row["order"] for row in same["previous_paces_p95_regressions"]],
        "measured_episodes":actual["episodes"], "paired_cost_episodes":len(cost["pairs"])},indent=2))


if __name__ == "__main__":
    main()

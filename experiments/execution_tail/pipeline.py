"""Fresh-directory development, fixed selection, validation and replay."""
import argparse
import json
from pathlib import Path

from . import run


def reproduce(hop, generated, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh output directory: " + str(out))
    out.mkdir(parents=True)
    inputs = run.HERE / "inputs.json"
    configs = run.registered_configurations()
    config_path=out/"development_base_config.json"
    config_path.write_text(json.dumps(configs[0],indent=2)+"\n")
    development=out/"development"
    run.measure(hop,development,generated,"development",inputs,config_path,
                modes=run.design.DEVELOPMENT_MODES)
    run.verify(hop,development,development/"audit")
    selected=run.select(development,out/"selection.json")
    config_path=out/"selected_config.json"
    config_path.write_text(json.dumps(selected["config"],indent=2)+"\n")
    for kind in ("confirmation","immediate","measured"):
        data=out/kind
        run.measure(hop,data,generated,kind,inputs,config_path,selection=out/"selection.json")
        run.verify(hop,data,data/"audit")
        if kind=="confirmation":
            # A failed competitive gate stays visible and cannot change selection.
            run.confirmation_summary(data,out/"selection.json",data/"confirmation.json")
    from . import audit, report
    result = audit.audit(out / "immediate", out / "same_input", Path(generated) / "audit")
    if not result["verified"]:
        raise ArithmeticError("Same-input Full/PACES control audit failed")
    audit.verify(out / "immediate", out / "same_input")
    report.report(out/"development",out/"development/report")
    report.report(out/"confirmation",out/"confirmation/report")
    for kind in ("immediate", "measured"):
        report.report(out / kind, out / kind / "report", out / "same_input", out / "immediate")
    from .engineering.summarize_publication import extract
    publication=extract(out)
    (out/"publication_metrics.json").write_text(json.dumps(publication,indent=2,allow_nan=False)+"\n")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", required=True, type=Path)
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    reproduce(args.hop, args.generated, args.out)


if __name__ == "__main__":
    main()

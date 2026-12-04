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
    config_paths = []
    for index, config in enumerate(configs):
        path = out / f"development_config_{index:02d}.json"
        path.write_text(json.dumps(config, indent=2) + "\n")
        config_paths.append(path)
    # Both references are measured, with the same frozen task and both orders.
    # They remain distinct from selectable new-method configurations.
    anchors = out / "development" / "anchors"
    run.measure(hop, anchors, generated, "development", inputs, config_paths[0],
                modes=("fixed_refined", "previous_paces"))
    run.verify(hop, anchors, anchors / "audit")
    development = []
    for index, config_path in enumerate(config_paths):
        data = out / "development" / f"candidate_{index:02d}"
        run.measure(hop, data, generated, "development", inputs, config_path,
                    modes=("paces",))
        run.verify(hop, data, data / "audit")
        development.append(data)
    selected = run.select(development, out / "selection.json", anchors)
    config_path = out / "selected_config.json"
    config_path.write_text(json.dumps(selected["config"], indent=2) + "\n")
    for kind in ("immediate", "measured"):
        data = out / kind
        run.measure(hop, data, generated, kind, inputs, config_path,
                    selection=out / "selection.json")
        run.verify(hop, data, data / "audit")
    from . import audit, report
    result = audit.audit(out / "immediate", out / "same_input", Path(generated) / "audit")
    if not result["verified"]:
        raise ArithmeticError("Same-input Full/PACES control audit failed")
    audit.verify(out / "immediate", out / "same_input")
    for kind in ("immediate", "measured"):
        report.report(out / kind, out / kind / "report", out / "same_input", out / "immediate")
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

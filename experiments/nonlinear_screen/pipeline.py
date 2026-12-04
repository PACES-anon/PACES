"""Sequential, fresh-directory reproduction of nonlinear horizon screening."""
import argparse
import json
from pathlib import Path

from . import run


def reproduce(hop, generated, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh output directory: " + str(out))
    out.mkdir(parents=True)
    inputs = run.HERE/"inputs.json"
    development = []
    for strategy in ("joint", "proposal"):
        for n_min in (20, 30):
            config = {"strategy":strategy, "n_min":n_min, "n_max":60,
                      "horizon_step":5, "max_outer":20}
            name = f"{strategy}_{n_min}"
            config_path = out/f"config_{name}.json"
            config_path.write_text(json.dumps(config, indent=2)+"\n")
            data = out/"development"/name
            run.measure(hop, data, generated, "development", inputs, config_path, modes=("paces",))
            run.verify(hop, data, data/"audit")
            development.append(data)
    selected = run.select(development, out/"selection.json")
    config_path = out/"selected_config.json"
    config_path.write_text(json.dumps(selected["config"], indent=2)+"\n")
    for kind in ("immediate", "measured"):
        data = out/kind
        run.measure(hop, data, generated, kind, inputs, config_path,
                    selection=out/"selection.json")
        run.verify(hop, data, data/"audit")
    from . import audit, report
    audit_result = audit.audit(out/"immediate", out/"same_input", Path(generated)/"audit")
    if not audit_result["verified"]:
        raise ArithmeticError("Same-input full/PACES control audit failed")
    audit.verify(out/"immediate", out/"same_input")
    for kind in ("immediate", "measured"):
        report.report(out/kind, out/kind/"report", out/"same_input", out/"immediate")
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

"""Fresh-directory reproduction of one frozen algorithm-latency implementation."""
import argparse
import json
from pathlib import Path

from . import run, selection


def reproduce(hop, generated, out, config_path=None, selection_path=None):
    admitted = selection.verify(selection_path, reconstruct_raw=False)
    from .controller import configuration
    out = Path(out)
    if out.exists():
        raise FileExistsError("Use a fresh output directory: "+str(out))
    config = configuration(admitted["selected_config"] if config_path is None else json.loads(Path(config_path).read_text()))
    out.mkdir(parents=True)
    config_file = out/"frozen_config.json"
    config_file.write_text(json.dumps(config, indent=2, allow_nan=False)+"\n")
    inputs = run.INPUTS
    registered = run.register(config_file, inputs, out/"registration.json", selection_path)
    for kind in ("confirmation", "immediate", "measured"):
        data = out/kind
        run.measure(hop, data, generated, kind, inputs, config_file, registration=out/"registration.json")
        run.verify(hop, data, data/"audit")
        if kind == "confirmation":
            run.confirmation_summary(data, out/"registration.json", data/"confirmation.json")
    from . import audit, report
    proof = audit.audit(out/"immediate", out/"same_input", Path(generated)/"audit")
    audit.verify(out/"immediate", out/"same_input")
    report.report(out/"confirmation", out/"confirmation/report")
    for kind in ("immediate", "measured"):
        report.report(out/kind, out/kind/"report", out/"same_input", out/"immediate")
    # Failure does not suppress any completed physical or repeated-pass report.
    if not proof["verified"]:
        raise ArithmeticError("Registered decision, original acceptance or certificate verification failed")
    return registered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", required=True, type=Path)
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    args = parser.parse_args()
    reproduce(args.hop, args.generated, args.out, args.config, args.selection)

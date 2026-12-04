"""Set the no-gain dispatch threshold from the four archived off-nominal development cases."""
import argparse
import json
from pathlib import Path

from experiments.piper_transfer.fixed_development import CASES
from experiments.piper_transfer.run import ROOT, digest, save_json


DEVELOPMENT = ROOT / "experiments/piper_screening/data/gate_development/selection.json"
PREVIOUS = ROOT / "experiments/piper_screening/data/gate_development/protocol.json"


def select(path):
    source = json.loads(path.read_text())
    case_ids = {case["id"] for case in CASES}
    options = []
    for candidate in source["candidates"]:
        cases = candidate["cases"]
        if cases.keys() != case_ids:
            raise ValueError("Gate table has a different development population")
        complete_bypass = all(case["motion"]["full_scans_bypassed"] == case["motion"]["original_full_scans"]
                              for case in cases.values())
        complete_hold = all(case["hold"]["retained_savings"] == case["hold"]["original_savings"]
                            for case in cases.values())
        options.append(dict(threshold=candidate["threshold"], admissible=complete_bypass and complete_hold,
                            avoided_motion_qps=sum(c["motion"]["retained_savings"] for c in cases.values()),
                            bypassed_unproductive_motion=sum(c["motion"]["full_scans_bypassed"] for c in cases.values()),
                            unproductive_motion=sum(c["motion"]["original_full_scans"] for c in cases.values()),
                            avoided_hold_qps=sum(c["hold"]["retained_savings"] for c in cases.values())))
    selected = max((s for s in options if s["admissible"]),
                   key=lambda s:(s["avoided_motion_qps"], -s["threshold"]))
    return dict(threshold=selected["threshold"], options=options, cases=sorted(case_ids),
                source_sha256=digest(path), design_sha256=digest(PREVIOUS),
                rule="Bypass every unproductive moving input on each of four development trajectories. "
                     "Retain all original hold savings in each case. Maximize total retained motion savings, "
                     "then choose the smaller threshold. The nominal transfer is excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.out,select(args.development))

"""Offline earliest-horizon certificates for two recorded simulation releases.

Run as python -m experiments.theory_audit.robot_checks from the repository root.
The default uses archived binary64 model coefficients and does not need either
simulator. With --from-logs, reconstruct the coefficients before checking them.
"""

import argparse
import gzip
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from reproduction.prefix_lqr import Stage


HERE = Path(__file__).resolve().parent
MODEL_FILE = "robot_models.npz"
WITNESS_FILE = "robot_witnesses.json.gz"
RELEASES = {"flight": 5.0, "scout": 25.2}
STAGE_FIELDS = tuple(field.name for field in fields(Stage))


def load_case(bank, name):
    first, chosen, scanned, cap = map(int, bank[f"{name}_horizons"])
    data = [bank[f"{name}_{field}"] for field in STAGE_FIELDS]
    if any(len(array) != scanned for array in data):
        raise ValueError(f"Incomplete archived prefix for {name}")
    stages = [Stage(*row) for row in zip(*data, strict=True)]
    return bank[f"{name}_x0"], stages, first, float(bank[f"{name}_price"]), chosen, scanned, cap


def record_case(bank, name, case):
    x0, stages, first, price, chosen, scanned, cap = case
    bank[f"{name}_horizons"] = np.array([first, chosen, scanned, cap], dtype="<i8")
    bank[f"{name}_price"] = np.asarray(price, dtype="<f8")
    bank[f"{name}_x0"] = np.asarray(x0, dtype="<f8")
    for field in STAGE_FIELDS:
        bank[f"{name}_{field}"] = np.array(
            [getattr(stage, field) for stage in stages[:scanned]], dtype="<f8"
        )


def main():
    from .robot_witness import certify_local

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("rerun/theory_audit"))
    parser.add_argument("--from-logs", action="store_true",
                        help="Reconstruct the models from simulation records and save the prefixes in --out.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    evidence = {}
    if args.from_logs:
        from . import robot_flight, robot_scout
        bank = {}
        record_case(bank, "flight", robot_flight.case())
        record_case(bank, "scout", robot_scout.case())
        model_path = args.out / MODEL_FILE
        np.savez_compressed(model_path, **bank)
    else:
        model_path = HERE / MODEL_FILE
        with gzip.open(HERE / WITNESS_FILE, "rt", encoding="utf-8") as stream:
            evidence = json.load(stream)

    report = {}
    with np.load(model_path, allow_pickle=False) as bank:
        for name, release in RELEASES.items():
            x0, stages, first, price, chosen, scanned, cap = load_case(bank, name)
            stored = None if args.from_logs else evidence[name]
            certificate = certify_local(
                x0, stages, min_horizon=first, horizon_cap=cap, chosen=chosen,
                scanned=scanned, time_price=price, include_witnesses=args.from_logs,
                witnesses=None if stored is None else stored["witnesses"],
            )
            digest = certificate["prefix_model_sha256"]
            if stored is None:
                evidence[name] = {"prefix_model_sha256": digest,
                                  "witnesses": certificate.pop("witnesses")}
            elif stored["prefix_model_sha256"] != digest:
                raise ValueError(f"The archived {name} witness and model have different hashes")
            report[name] = {"release_s": release, "min_horizon": first, "horizon_cap": cap,
                            **certificate}
            decision = "verified" if certificate["earliest_certified"] else "inconclusive"
            print(f"{name}, {release:g} s, T={chosen}, {scanned} model reads: {decision}")
    if args.from_logs:
        payload = json.dumps(evidence, separators=(",", ":"), allow_nan=False).encode()
        (args.out / WITNESS_FILE).write_bytes(gzip.compress(payload, mtime=0))
    (args.out / "robot_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(item["earliest_certified"] for item in report.values()):
        raise SystemExit("At least one recorded horizon could not be certified.")


if __name__ == "__main__":
    main()

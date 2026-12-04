r"""Offline board preflight: replay one ordered Scout docking capture.

From the repository root, with its experiment dependencies and frozen Scout assets:

    python -m experiments.hardware_closed_loop.scout_shadow capture.jsonl \
        --source-record source.json --compare-full > shadow.json

Provide one uninterrupted episode from its first guidance request. Each JSONL
row uses the Scout archive's fields, e.g.
{"cycle":0,"release_ns":124000000,"observation":[-0.58,0.04,0.10,0.0,0.0]}
Timestamps use one monotonic clock. Mark a skipped release with "status":"busy".
The five values are base x/y (metres) in a right-handed, z-up docking frame
with goal (0,0,0), yaw (radians, CCW from dock +x), then signed left/right rim
speed (m/s, forward positive). Each side averages its front/rear wheel encoders.
Supply the sensor-to-base/dock transforms and wheel scale/sign conventions in
the source record. Convert your capture to these coordinates beforehand.
In JSON source records, set source_kind to simulation, physical_recording or
synthetic_fixture, and capture_sha256 to the SHA-256 of the exact input bytes.

The returned queues are model left/right rim-speed references at 0.1 s stages.
The model uses a 0.98 m effective track, 0.10 s lag, 0.75 m/s rim-speed limits
and 1 m/s² stage acceleration limits. Those values describe the published
simulation calibration. All timings are local replay timings. This command
reads files, runs the solver and prints JSON. It has no robot transport.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


ASSET_HASHES = {
    "scout_mujoco/data/batch1.jsonl.gz": "82acde9c7654f44333ebfe6103f7b272fbd7f26e8ec6fc914fa53b55809dd8ed",
    "scout_return_course/data/prefix.csv": "988e84d0f23c4c0b346b05cc9b25126232a62c66abff9dd5233efd49e7b5eb56",
    "scout_settle/planes.npz": "2d56be74a492ceff4a9f91cc8dbbda4d2d21f4c0410fb9735dd17da4db98a534",
    "scout_tail/capture.npz": "facc5e4b47c3edf2688571fcd9acd31d5efb5880ed7a4b1b762e8749b62c3a2e",
}


def observations(raw):
    records = []
    previous_time = -1
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {number}: expected an observation object")
        cycle, stamp = row.get("cycle"), row.get("release_ns")
        if type(cycle) is not int or cycle != len(records):
            raise ValueError(f"line {number}: expected cycle {len(records)}")
        if type(stamp) is not int or stamp <= previous_time:
            raise ValueError(f"line {number}: release_ns must be nonnegative and strictly increasing")
        values = row.get("observation")
        if (not isinstance(values, list) or len(values) != 5 or
                any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
            raise ValueError(f"line {number}: expected five finite numerical observation values")
        records.append((cycle, stamp, values, row.get("status") == "busy"))
        previous_time = stamp
    if not records:
        raise ValueError("empty observation capture")
    return records


def prepare_controllers(modes, assets):
    from experiments.multistep_reach import scout
    from experiments.scout_fixed_mpc.backend import Controller, make_template
    from experiments.scout_settle import affine
    from experiments.scout_tail import planner as tail

    base = assets or scout.EXPERIMENTS
    for relative, expected in ASSET_HASHES.items():
        if hashlib.sha256((base / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen Scout asset SHA-256 differs: {relative}")
    # The historical setup uses module-relative paths. Redirect only those
    # three paths while constructing controllers in this standalone process.
    original = scout.EXPERIMENTS, affine.PLANES, tail.CAPTURE
    try:
        scout.EXPERIMENTS = base
        affine.PLANES = base / "scout_settle/planes.npz"
        tail.CAPTURE = base / "scout_tail/capture.npz"
        template = make_template()
        return template, {mode: Controller(template, mode) for mode in modes}
    finally:
        scout.EXPERIMENTS, affine.PLANES, tail.CAPTURE = original


def replay(records, compare_full, assets):
    from experiments.scout_fixed_mpc.backend import _same_queue
    from experiments.scout_fixed_mpc.run import SettlingGuidance, request

    modes = ("paces", "full") if compare_full else ("paces",)
    template, controllers = prepare_controllers(modes, assets)
    guidance = {mode: SettlingGuidance() for mode in modes}
    rows = []
    for cycle, stamp, observation, busy in records:
        row = dict(cycle=cycle, release_ns=stamp, observation=observation)
        rows.append(row)
        if busy:
            row["status"] = "source_busy"
            continue
        for mode in modes:
            row[mode] = request(controllers[mode], template, guidance[mode], observation)
        if any("error" in row[mode] for mode in modes):
            row["status"] = "planner_error"
        elif compare_full:
            a, b = row["paces"], row["full"]
            queue_equal, queue_error = _same_queue(a["queue"], b["queue"])
            checks = dict(qp_input=a["requested_x0"] == b["requested_x0"],
                          guidance_phase=a["guidance_phase"] == b["guidance_phase"],
                          T=a["T"] == b["T"], J=a["J"] == b["J"], complete_queue=queue_equal)
            row.update(checks=checks, queue_max_absolute_error_mps=queue_error,
                       status="matched" if all(checks.values()) else "mismatch")
        else:
            row["status"] = "planned"
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--source-record", "--calibration-record", dest="source_record", type=Path, required=True,
                        help="capture provenance, frames, encoder conversion and time base")
    parser.add_argument("--compare-full", action="store_true", help="also run the independent exhaustive scan")
    parser.add_argument("--assets", type=Path,
                        help="alternative experiments directory containing the four original Scout data files")
    args = parser.parse_args()
    try:
        raw = args.capture.read_bytes()
        records = observations(raw)
        calibration = args.source_record.read_bytes()
        if not calibration.strip():
            raise ValueError("empty source record")
        capture_hash = hashlib.sha256(raw).hexdigest()
        source_kind = "unspecified"
        if args.source_record.suffix.lower() == ".json":
            provenance = json.loads(calibration)
            if not isinstance(provenance, dict) or provenance.get("capture_sha256") != capture_hash:
                raise ValueError("expected source record bound to the input file by capture_sha256")
            source_kind = provenance.get("source_kind")
            if source_kind not in ("simulation", "physical_recording", "synthetic_fixture"):
                raise ValueError("unknown source_kind in source record")
        rows = replay(records, args.compare_full, args.assets)
        ok = any(row["status"] in ("planned", "matched") for row in rows) and all(
            row["status"] in ("planned", "matched", "source_busy") for row in rows)
        report = dict(mode="offline_scout_shadow", source_kind=source_kind, capture_sha256=capture_hash,
                      calibration_record_sha256=hashlib.sha256(calibration).hexdigest(),
                      planner="scout_fixed_mpc", frozen_asset_sha256=ASSET_HASHES, compare_full=args.compare_full,
                      processed=len(rows), ok=ok, requests=rows)
        print(json.dumps(report, allow_nan=False))
        return 0 if ok else 1
    except (ImportError, OSError, ArithmeticError, ValueError, RuntimeError) as exc:
        print(f"Scout shadow failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

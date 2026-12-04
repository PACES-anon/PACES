"""Compare independently recorded plans, or solve each frozen problem afresh."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

DATA = Path(__file__).resolve().parent / "data"
CANDIDATES = range(30, 61, 5)


def read_records(name):
    rows = json.loads((DATA / name).read_text())
    if not isinstance(rows, list) or len(rows) != 144:
        raise ValueError(f"{name}: expected 144 records")
    for i, row in enumerate(rows):
        if type(row["id"]) is not int or row["id"] != i:
            raise ValueError(f"{name}: invalid or unordered ID at row {i}")
    return rows


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def vector(row, width):
    return isinstance(row, list) and len(row) == width and all(map(finite, row))


def check_input(row):
    if not vector(row["state"], 12):
        raise ValueError("expected 12 finite state components")
    history = row["previous_controls"]
    shift = row["elapsed_stages"]
    if history is None and shift == 0:
        return
    if not (isinstance(history, list) and len(history) == 30 and shift == 4
            and all(vector(u, 4) for u in history)):
        raise ValueError("invalid recorded history or elapsed-stage shift")


def check_output(row):
    horizon = row["horizon"]
    queue = row["motor_commands"]
    if type(horizon) is not int or horizon not in CANDIDATES or not finite(row["objective"]):
        raise ValueError("invalid horizon or objective")
    if len(queue) != horizon or not all(vector(u, 4) for u in queue):
        raise ValueError("expected a finite horizon-by-four motor queue")


def bits(x):
    return struct.pack(">d", x)


def compare(rows, full, paces, solve, cost_tol, motor_tol):
    failed = []
    scalar_count = exact_horizons = exact_costs = exact_queues = 0
    max_cost = max_motor = 0.0
    for entry in rows:
        i = entry["id"]
        try:
            check_input(entry)
            expected = paces[i]
            result = full[i] if solve is None else solve(
                entry["state"], entry["previous_controls"], entry["elapsed_stages"])
            check_output(result)
            check_output(expected)
            same_horizon = result["horizon"] == expected["horizon"]
            same_cost = bits(result["objective"]) == bits(expected["objective"])
            cost_delta = abs(result["objective"] - expected["objective"])
            max_cost = max(max_cost, cost_delta)
            exact_horizons += same_horizon
            exact_costs += same_cost
            if not same_horizon:
                raise ValueError(f"horizon {result['horizon']} vs {expected['horizon']}; unequal queue lengths")
            pairs = [(a, b) for u, v in zip(result["motor_commands"], expected["motor_commands"])
                     for a, b in zip(u, v)]
            scalar_count += len(pairs)
            same_queue = all(bits(a) == bits(b) for a, b in pairs)
            exact_queues += same_queue
            motor_delta = max(abs(a - b) for a, b in pairs)
            max_motor = max(max_motor, motor_delta)
            if solve is None and not (same_cost and same_queue):
                raise ValueError("recorded values differ in binary64")
            if cost_tol is not None and cost_delta > cost_tol:
                raise ValueError(f"objective difference {cost_delta:.8g} exceeds {cost_tol:g}")
            if motor_tol is not None and motor_delta > motor_tol:
                raise ValueError(f"command difference {motor_delta:.8g} N exceeds {motor_tol:g} N")
        except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError) as exc:
            failed.append((i, str(exc)))

    print(f"Requests checked          {len(rows)}")
    print(f"Matching horizons         {exact_horizons}/{len(rows)}")
    print(f"Bitwise-equal objectives  {exact_costs}/{len(rows)}")
    print(f"Bitwise-equal queues      {exact_queues}/{len(rows)}")
    print(f"Motor scalars compared    {scalar_count:,}")
    print(f"Maximum objective |diff|  {max_cost:.8g}")
    print(f"Maximum command |diff|    {max_motor:.8g} N (equal-length queues)")
    for i, reason in failed:
        print(f"  ID {i}: {reason}")
    print(f"Failed checks             {len(failed)}")
    return 1 if failed else 0


def nonnegative(text):
    val = float(text)
    if not math.isfinite(val) or val < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative tolerance")
    return val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", action="store_true", help="run the portable full scan")
    parser.add_argument("--id", type=int, choices=range(144), metavar="0..143",
                        help="check just one request")
    parser.add_argument("--cost-atol", type=nonnegative, help="fail an independent solve above this absolute cost error")
    parser.add_argument("--motor-atol", type=nonnegative, help="fail an independent solve above this absolute command error (N)")
    args = parser.parse_args()
    if not args.solve and (args.cost_atol is not None or args.motor_atol is not None):
        parser.error("tolerances apply only with --solve; archive comparison is exact")
    solve = None
    if args.solve:
        from baseline import solve
    inputs = read_records("inputs.json")
    rows = inputs if args.id is None else [inputs[args.id]]
    print("Independent full scan vs recorded PACES" if solve else "Recorded Full vs recorded PACES")
    if solve:
        print("Horizon agreement required. Cost and command errors are descriptive unless tolerances are supplied.")
    recorded_full = None if args.solve else read_records("full_outputs.json")
    return compare(rows, recorded_full, read_records("paces_outputs.json"),
                   solve, args.cost_atol, args.motor_atol)


if __name__ == "__main__":
    sys.exit(main())

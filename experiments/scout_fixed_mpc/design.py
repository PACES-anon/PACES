"""Outcome-independent Scout starts and a complete fixed-horizon tuning grid.

The stored JSON is the execution input. Loading regenerates its provenance and
rejects any change; it never substitutes new random starts for the stored ones.
No dynamics, solver, or observed outcome is consulted while building a design.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random


METHODS = ("full", "paces", "fixed")
HORIZONS = tuple(range(3, 61))
BUDGETS = (50, 100)
SPLITS = ("development", "test")
SPEEDS = (0.0, 0.2, 0.4)
DISTANCES = {"near": (0.45, 0.85), "far": (1.4, 2.0)}
BASE_SEED = 2026111401
PERMUTATIONS = tuple(permutations(METHODS))


def _canonical(design):
    return json.dumps(design, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(design):
    """Semantic JSON digest, independent of whitespace in the input file."""
    return hashlib.sha256(_canonical(design).encode()).hexdigest()


def build_design():
    rows = []
    for split_index, split in enumerate(SPLITS):
        repetitions = 2 if split == "development" else 4
        stratum_index = 0
        for distance, (low, high) in DISTANCES.items():
            for side, sign in (("left", 1), ("right", -1)):
                for speed_index, speed in enumerate(SPEEDS):
                    stratum = f"{distance}_{side}_speed{speed_index}"
                    for replicate in range(repetitions):
                        seed = BASE_SEED + split_index * 100_000 + stratum_index * 100 + replicate
                        rng = random.Random(seed)
                        longitudinal = rng.uniform(low, high)
                        lateral_ratio = rng.uniform(0.05, 0.15)
                        heading_offset = rng.uniform(0.35, 0.85)
                        # Target bearing is -sign*atan(lateral_ratio). Thus the
                        # required initial turn has sign without using libm to
                        # generate frozen coordinates. Distance bands describe
                        # |x|; the radial range is slightly larger and disclosed.
                        pose = [-longitudinal, sign * longitudinal * lateral_ratio,
                                -sign * heading_offset]
                        rows.append(dict(
                            case_id=f"{split}_{stratum}_{replicate:02d}",
                            seed=seed, split=split, stratum=stratum,
                            distance=distance, side=side, speed_mps=speed,
                            pose=pose, wheel_speeds_mps=[speed, speed],
                            replicate=replicate,
                        ))
                    stratum_index += 1
    return dict(
        schema=1, study="scout_fixed_mpc", methods=list(METHODS),
        horizon_grid=list(HORIZONS), budgets_ms=list(BUDGETS),
        goal_pose=[0.0, 0.0, 0.0], duration_s=8.0,
        release_s=0.2, queue_step_s=0.1, physics_step_s=0.002,
        success_limits=dict(position_m=0.12, heading_rad=0.15,
                            speed_mps=0.15, yaw_rate_radps=0.15),
        generator=dict(
            algorithm="Python random.Random integer seed; three uniform draws per case",
            base_seed=BASE_SEED, split_seed_stride=100_000,
            stratum_seed_stride=100, lateral_ratio_range=[0.05, 0.15],
            heading_magnitude_rad=[0.35, 0.85],
            longitudinal_distance_m={k: list(v) for k, v in DISTANCES.items()},
            radial_distance_note="hypot(x,y), with y/x magnitude in [0.05,0.15]",
            side_definition="sign of target bearing minus initial heading",
            feasibility_or_outcome_filter=False,
        ),
        tuning=dict(
            split="development", grid=list(HORIZONS),
            varied_parameter="one fixed horizon for every test request and both budgets",
            other_controller_parameters="unchanged across Full, PACES and fixed",
            imposed_delivery_delay_s=0.0, latency_used_for_selection=False,
            test_outcomes_used=False,
        ),
        expected_episodes=dict(development=24 * len(HORIZONS), immediate=48 * 3,
                               measured_primary=48 * 3 * 2,
                               measured_reverse=48 * 3 * 2, measured=48 * 3 * 2 * 2),
        split_counts=dict(development=24, test=48), cases=rows,
    )


def _validate(design):
    # Serialized equality also rejects e.g. True substituted for schema 1;
    # Python dictionary equality alone would accept that substitution.
    if _canonical(design) != _canonical(build_design()):
        raise ValueError("Frozen Scout design differs from the registered generator")


def write_design(path):
    """Write the predeclared cohort once; a previous file is never replaced."""
    path = Path(path)
    result = build_design()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def load_design(path):
    result = json.loads(Path(path).read_text())
    _validate(result)
    return result


def cases(design, split):
    if split not in SPLITS:
        raise ValueError("Split must be development or test")
    _validate(design)
    return deepcopy([row for row in design["cases"] if row["split"] == split])


def _selected_horizon(selection):
    # Full provenance checks (development archive and source fingerprints) are
    # performed by the campaign loader before it invokes this pure scheduler.
    if not isinstance(selection, dict):
        raise ValueError("Supply the development selection document")
    horizon = selection.get("selected_horizon")
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError("Selected horizon must be an integer in the frozen grid")
    return horizon


def schedule(design, phase, selection=None, order="both"):
    """Construct all episodes; order='both' includes both measured orders.

    Development and immediate diagnostics have one primary, imposed-zero-delay
    order. Their budget_ms=0 is a label, never a zero-duration compute deadline.
    Full/PACES horizon=None means their original candidate set remains intact.
    """
    _validate(design)
    if order not in ("primary", "reverse", "both"):
        raise ValueError("Order must be primary, reverse or both")
    if phase == "development":
        if selection is not None or order == "reverse":
            raise ValueError("Development has no selected horizon or reverse campaign")
        result = []
        for index, case in enumerate(cases(design, "development")):
            # Rotation and reversal spread long/short solves across the order;
            # tuning never consumes their wall times.
            shift = (index * 7) % len(HORIZONS)
            grid = HORIZONS[shift:] + HORIZONS[:shift]
            if index % 2:
                grid = grid[::-1]
            result.extend(dict(case_id=case["case_id"], method="fixed", horizon=n,
                               budget_ms=0, order="primary") for n in grid)
        return result
    if phase not in ("immediate", "measured"):
        raise ValueError("Phase must be development, immediate or measured")
    if phase == "immediate" and order == "reverse":
        raise ValueError("Immediate diagnostic has one primary order")
    horizon = _selected_horizon(selection)
    result = []
    for index, case in enumerate(cases(design, "test")):
        budgets = (0,) if phase == "immediate" else (BUDGETS if index % 2 == 0 else BUDGETS[::-1])
        for budget in budgets:
            budget_index = 0 if budget == 0 else BUDGETS.index(budget)
            method_order = PERMUTATIONS[(index + budget_index) % len(PERMUTATIONS)]
            result.extend(dict(case_id=case["case_id"], method=method,
                               horizon=horizon if method == "fixed" else None,
                               budget_ms=budget, order="primary") for method in method_order)
    if phase == "immediate" or order == "primary":
        return result
    reverse = [row | {"order": "reverse"} for row in reversed(result)]
    return reverse if order == "reverse" else result + reverse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen = write_design(args.out)
    print(json.dumps(dict(path=str(args.out), sha256=digest(frozen),
                          cases=dict(Counter(row["split"] for row in frozen["cases"])),
                          expected_episodes=frozen["expected_episodes"])))

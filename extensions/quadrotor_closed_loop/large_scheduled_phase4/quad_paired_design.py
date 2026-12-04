"""Freeze or verify the prospective two-arm Orange Pi hover campaign."""

import argparse
import hashlib
import json
from pathlib import Path
import random

NAMESPACE = "20261123-paces-orangepi-hover-confirmation-48pairs-v1"
FAMILIES = ("registered", "near_hover")
DEADLINES = (50, 100)
TIMINGS = ("release_age", "fixed_activation")
N_STARTS = 12


def seed(label):
    return int.from_bytes(hashlib.sha256(f"{NAMESPACE}/{label}".encode()).digest()[:8], "big")


def starts():
    rows = []
    for family in FAMILIES:
        scale = 1.0 if family == "registered" else 0.02
        for index in range(1, N_STARTS + 1):
            start_id = f"{family}-{index:02d}"
            start_seed = seed(f"initial-state/{start_id}")
            rng = random.Random(start_seed)
            # Displacement domain matches rotor_deadline_feedback/cohort.py.
            # Each near-hover start has an independent draw before scaling.
            displacement = [rng.choice((-1., 1.)) * rng.uniform(1.1, 2.2) for _ in range(2)]
            displacement.append(rng.uniform(1.1, 2.2))
            displacement.extend(rng.uniform(-.3, .3) for _ in range(3))
            displacement.extend(rng.uniform(-.12, .12) for _ in range(3))
            displacement.extend([0.] * 3)
            state = [scale * x for x in displacement]
            state[2] += 1.
            rows.append(dict(start_id=start_id, family=family, seed=start_seed, state=state))
    return rows


def schedule(initial_states):
    cells = [(family, deadline) for family in FAMILIES for deadline in DEADLINES]
    indices, first_arm = {}, {}
    for family, deadline in cells:
        key = (family, deadline)
        indices[key] = [s["start_id"] for s in initial_states if s["family"] == family]
        random.Random(seed(f"start-order/{family}/{deadline}")).shuffle(indices[key])
        first_arm[key] = [0] * (N_STARTS // 2) + [1] * (N_STARTS // 2)
        random.Random(seed(f"arm-order/{family}/{deadline}")).shuffle(first_arm[key])
    schedule_rng = random.Random(seed("cell-order"))
    episodes = []
    for block in range(N_STARTS):
        order = cells.copy()
        schedule_rng.shuffle(order)
        for family, deadline in order:
            key = (family, deadline)
            start_id = indices[key][block]
            pair_id = f"{start_id}-{deadline}ms"
            first = first_arm[key][block]
            for within_pair, timing in enumerate((TIMINGS[first], TIMINGS[1-first])):
                episodes.append(dict(order=len(episodes), block=block, within_pair=within_pair,
                                     episode_id=f"{pair_id}-{timing}", pair_id=pair_id,
                                     start_id=start_id, family=family, deadline_ms=deadline,
                                     queue_timing=timing))
    return episodes


def registration():
    initial_states = starts()
    return {
        "schema_version": 1, "namespace": NAMESPACE, "board": "Orange Pi 5 Max 16 GB",
        "state_source": "PACES board planner with pinned HOP nonlinear software feedback",
        "actuator_output": "in-memory four-motor sink",
        "initial_state_design": {
            "family_reference": "experiments/rotor_deadline_feedback/cohort.py::states (heldout support)",
            "generator": "CPython random.Random, SHA-256-derived independent seeds; frozen literal states are authoritative",
            "registered": "Independent equiprobable x/y signs; horizontal magnitudes and altitude above 1 m uniform [1.1,2.2] m; each linear velocity uniform [-0.3,0.3] m/s; each Euler angle uniform [-0.12,0.12] rad; zero angular velocity.",
            "near_hover": "Independent sample of the same displacements multiplied by 0.02 and added to the 1 m hover goal.",
            "perturbation": "Nominal plant with zero exogenous disturbance in both arms and both deadlines.",
        },
        "cycle": {"duration_s": 4, "model_tick_ms": 5, "horizon_stage_ms": 50,
                  "replan_period_ms": 200, "delivery_deadlines_ms": list(DEADLINES),
                  "planner_cpu": 4, "consumer_cpu": 5},
        "trial_design": "12 independent starts per family, each crossed with both deadlines. The two queue modes share each start/deadline. Twelve time blocks each visit all four cells. Six release_age-first and six fixed_activation-first pairs in each cell. Pair members run consecutively. The eight pilot runs are excluded.",
        "admission": "The original board driver checks numerical motor feasibility and deadline; solver convergence is reported separately. All planner, certificate, handoff and projection costs occur on the board.",
        "analysis": {
            "primary": "Endpoint capture: complete 800 model steps in-domain and satisfy all four final norm limits.",
            "limits_m_mps_rad_radps": [0.10, 0.15, 0.15, 0.25],
            "secondary": "Original task success also requires zero invalid requests and zero applied motor violations. Report convergence of consumed and returned queues, observable 5 ms hits, missed/held ticks, timing and feedback.",
            "paired_endpoint": "Per family x deadline, four outcome counts and difference = (fixed_activation-only minus release_age-only)/12. The four comparisons are descriptive. The same starts are reused across deadlines.",
            "ci": "For each discordant count a,b use equal-tailed 97.5% Clopper-Pearson binomial intervals (each tail 0.0125). Conservative paired 95% CI for the risk difference is [max(-1,L_a-U_b), min(1,U_a-L_b)]. No pooled primary estimate or simultaneous claim across conditions.",
            "dispositions": "Domain exit counts as capture failure. Retain late, busy, skipped, invalid and pending dispositions. Incomplete or unauditable collection is a technical outcome, cannot be scored as capture or ordinary failure, and precludes a complete paired estimate for that condition. No selective replacement of adverse trials.",
        },
        "starts": initial_states, "episodes": schedule(initial_states),
    }


def validate(value):
    # Serialize with sorted keys to distinguish booleans from 0/1 and retain
    # literal state bytes, including signed zero, across validation platforms.
    def canonical(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    if canonical(value) != canonical(registration()):
        raise ValueError("Registration differs from the prospective states, schedule, or protocol")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--freeze", type=Path, help="Write a new registration")
    commands.add_argument("--verify", type=Path, help="Verify saved registration")
    args = parser.parse_args()
    path = args.freeze or args.verify
    if args.freeze:
        record = registration()
        validate(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            json.dump(record, output, indent=2, allow_nan=False)
            output.write("\n")
    validate(json.loads(path.read_bytes()))
    print(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")


if __name__ == "__main__":
    main()

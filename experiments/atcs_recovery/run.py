"""Measure the five ATCS control policies on a reserved host or replay their schedules."""

import argparse
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from ..atcs_quad import run as base
from ..atcs_quad.atcs import AltitudeATCS
from ..atcs_quad.plant import (
    Case,
    Plant,
    BASE_HEIGHT_M,
    COMMAND_MIN_N,
    COMMAND_MAX_N,
    DT,
    G,
    MASS_KG,
)
from .isolation import probe
from .planner import RecoveryATCS


HERE = Path(__file__).resolve().parent
FROZEN_GUSTS = HERE / "data/gusts.npz"


@lru_cache(maxsize=1)
def frozen_cases():
    original = json.loads((HERE.parent / "atcs_quad/data/protocol.json").read_text())
    return tuple(Case(**row) for row in original["cases"])


@lru_cache(maxsize=1)
def gusts():
    with np.load(FROZEN_GUSTS, allow_pickle=False) as archive:
        series = {key: archive[key] for key in archive.files}
    if set(series) != {str(c.seed) for c in frozen_cases()} or any(
        a.shape != (base.TICKS,) or not np.isfinite(a).all() for a in series.values()
    ):
        raise ValueError("Unexpected frozen disturbance programs")
    for a in series.values():
        a.flags.writeable = False
    return series


def flight(case):
    return Plant(case, acceleration_samples=gusts()[str(case.seed)])


METHODS = ("atcs", "paces", "screen", "recover", "reanchored")


def controller(mode):
    if mode in ("paces", "atcs"):
        return AltitudeATCS(**base.MODEL, search=mode)
    return RecoveryATCS(
        **base.MODEL, search="screen_only" if mode == "screen" else "optimized"
    )


def schedule():
    trials = []
    for i, case in enumerate(frozen_cases()):
        budgets = base.BUDGETS if i % 2 == 0 else base.BUDGETS[::-1]
        for j, budget in enumerate(budgets):
            shift = (i + j) % len(METHODS)
            trials.extend(
                (case, arm, budget) for arm in METHODS[shift:] + METHODS[:shift]
            )
    return [
        (order, *trial)
        for order, seq in (("primary", trials), ("reverse", reversed(trials)))
        for trial in seq
    ]


def submit(ctl, plant, case, slot, reset):
    # The original stopwatch includes reset, reading the state, reference assembly,
    # both terminal searches, all certificates and the validated physical queue.
    entry, proposal = base.request(ctl, plant, case, slot, reset)
    previous = ctl._previous
    entry["observation"] = plant.state.tolist()
    entry["history"] = (
        None
        if previous is None
        else dict(
            horizon=previous.horizon,
            objective=previous.objective,
            terminal_generators=previous.terminal_generators.tolist(),
        )
    )
    if proposal is not None:
        entry["unreachable"] = getattr(proposal, "unreachable", 0)
        entry["cost_skips"] = getattr(proposal, "cost_skips", 0)
    return entry, proposal


class Feedback:
    """Reinitialize the nominal feedback trajectory at actual, delayed handover.

    A(tau) propagates the initial offset under the unchanged queued thrusts.
    This is state feedback around the newly installed rollout; there is no
    additional force limit, gain limiter, or plant/disturbance preview.
    """

    def __init__(self, reanchor):
        self.reanchor = reanchor
        self.slot = None
        self.anchor_tick = 0
        self.offset = np.zeros(2)
        self.last_excess = [False, False]
        self.count = dict(
            installs=0,
            updates=0,
            changed_updates=0,
            legacy_events=0,
            legacy_peak_N=0.0,
            delta_peak_N=0.0,
            outward_samples=0,
            anchor_events=0,
        )

    def __call__(self, queue, tick, state):
        original = base.motor_command(queue, tick, state)
        command = original
        if queue is not None:
            age = tick - queue["slot"] * base.PERIOD
            stage, substep = divmod(age, base.PERIOD)
            if stage < queue["horizon"]:
                self.count["updates"] += 1
                nominal = queue["thrusts"][stage]
                if self.slot != queue["slot"]:
                    self.count["installs"] += 1
                    self.slot, self.anchor_tick = queue["slot"], tick
                    h = substep * DT
                    z, v = queue["states"][stage]
                    acc = nominal / MASS_KG - G
                    self.offset = state - np.array(
                        (z + h * v + 0.5 * h * h * acc, v + h * acc)
                    )
                if self.reanchor:
                    tau = (tick - self.anchor_tick) * DT
                    bias = (
                        base.MODEL["gain"][0] * (self.offset[0] + tau * self.offset[1])
                        + base.MODEL["gain"][1] * self.offset[1]
                    )
                    command = original - bias
                if (
                    abs(nominal / 4 - COMMAND_MAX_N) <= base.FORCE_TOL
                    and original > nominal + 4 * base.FORCE_TOL
                ) or (
                    abs(nominal / 4 - COMMAND_MIN_N) <= base.FORCE_TOL
                    and original < nominal - 4 * base.FORCE_TOL
                ):
                    self.count["outward_samples"] += 1
        difference = abs(command - original) / 4
        self.count["delta_peak_N"] = max(self.count["delta_peak_N"], difference)
        self.count["changed_updates"] += int(difference > base.FORCE_TOL)
        for i, (value, key) in enumerate(
            ((original, "legacy_events"), (command, "anchor_events"))
        ):
            excess = max(0.0, value / 4 - COMMAND_MAX_N, COMMAND_MIN_N - value / 4)
            exceeds = excess > base.FORCE_TOL
            self.count[key] += int(exceeds and not self.last_excess[i])
            self.last_excess[i] = exceeds
            if i == 0:
                self.count["legacy_peak_N"] = max(self.count["legacy_peak_N"], excess)
        return command


def episode(case, mode, budget, order, ctl=None, archive=None):
    feedback = Feedback(mode == "reanchored")
    row = base.episode(
        case,
        mode,
        budget,
        order,
        controller=ctl,
        archive=archive,
        dispatch=feedback,
        submit=submit,
        plant_factory=flight,
    )
    row["dispatch_audit"] = feedback.count
    if row["actuator_violations"]["raw"] != feedback.count["anchor_events"]:
        raise AssertionError("Pre-limiter feedback and plant event counts differ")
    return row


def isolated_proof(allocation):
    result = probe(allocation)
    if not result["physical_exclusive"] or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError(
            "The reserved run requires evidence of exclusive allocation and a single fixed logical CPU"
        )
    return result


def measure(folder, allocation):
    folder.mkdir(parents=True, exist_ok=True)
    if any(
        (folder / name).exists()
        for name in ("protocol.json", "episodes.jsonl.gz", "episodes.partial.gz")
    ):
        raise FileExistsError("Measurement needs a fresh output directory")
    pre = isolated_proof(allocation)
    meta = base.protocol()
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                s.partition(":")[2].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    meta.update(
        cases=[asdict(c) for c in frozen_cases()],
        gust_sha256={
            k: hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
            for k, v in gusts().items()
        },
        methods=list(METHODS),
        processor=cpu,
        allocation_start=pre,
        loadavg_at_start=os.getloadavg(),
        source="reserved_workstation_simulation",
        timing_notes="wall clock through the validated nominal queue; dispatch uses the same 5-ms plant clock",
        schedule="rotate the five methods by case and budget; reverse the entire list",
        setup_ms={},
        source_sha256={},
    )
    for path in (
        Path(__file__),
        Path(__file__).with_name("planner.py"),
        Path(__file__).with_name("isolation.py"),
        *[Path(base.__file__).with_name(n) for n in ("plant.py", "atcs.py", "run.py")],
    ):
        key = "/".join(path.parts[-2:])
        meta["source_sha256"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
    ctls = {}
    for arm in METHODS:
        start = perf_counter_ns()
        ctls[arm] = controller(arm)
        meta["setup_ms"][arm] = (perf_counter_ns() - start) / 1e6
        ctls[arm].plan([BASE_HEIGHT_M, 0.0], [BASE_HEIGHT_M, 0.0])
    base.write_json(folder / "protocol.json", meta)
    with gzip.open(folder / "episodes.partial.gz", "wt", encoding="utf8") as stream:
        for i, (order, case, arm, budget) in enumerate(schedule(), 1):
            row = episode(case, arm, budget, order, ctls[arm])
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            if i % 20 == 0:
                print(f"{i}/240", flush=True)
    meta.update(
        allocation_end=isolated_proof(allocation), loadavg_at_end=os.getloadavg()
    )
    base.write_json(folder / "protocol.json", meta)
    os.replace(folder / "episodes.partial.gz", folder / "episodes.jsonl.gz")


def replay(folder):
    with gzip.open(folder / "episodes.jsonl.gz", "rt", encoding="utf8") as stream:
        for (order, case, mode, budget), line in zip(schedule(), stream, strict=True):
            archived = json.loads(line)
            new = episode(case, mode, budget, order, archive=archived)
            if new != archived:
                raise AssertionError(
                    (case.case_id, mode, [k for k in new if new[k] != archived.get(k)])
                )
    print("240/240 episode trajectories, dispatches and violation counts reproduced")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "replay"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--allocation", type=Path)
    args = p.parse_args()
    if args.action == "measure":
        measure(args.data, args.allocation)
    else:
        replay(args.data)

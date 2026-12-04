"""Run and independently replay a fixed-selector Scout turning ablation."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.adaptive_reach import closed_loop as bench  # configures numerical threads
from experiments.adaptive_reach.planner import model_key
from experiments.scout_recovery import loop as recovery
from experiments.scout_screen import loop as screen
from experiments.scout_screen.planner import ScreenPrepared

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = {"baseline": (False, False), "arc": (True, False),
        "capture": (False, True), "arc_capture": (True, True)}
# Four Williams sequences balance positions and first-order carryover.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STARTS = HERE / "starts.json"
PRIOR = ROOT / "experiments/scout_screen/closed_loop_data/protocol.json"
REQUEST_ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


def orders(cohort):
    starts = json.loads(STARTS.read_text())[cohort]
    counts = Counter()
    for row in starts:
        seed, family = row["seed"], row["family"]
        if (family, row["pose"]) != bench.old.scenario(seed):
            raise ValueError(f"Frozen scenario changed for {seed}")
        i = counts[family]
        counts[family] += 1
        side = int(family == "right")
        for budget in (bench.BUDGETS if (i + side) % 2 == 0 else bench.BUDGETS[::-1]):
            sequence = ORDERS[(i + side + 2 * bench.BUDGETS.index(budget)) % len(ORDERS)]
            for j in sequence:
                yield seed, budget, tuple(ARMS)[j]


def sources():
    current = screen.hashes()
    prior = json.loads(PRIOR.read_text())["sources"]
    for name, expected in prior.items():
        # This scheduler now accepts an optional observation-to-QP callback.
        if name != "experiments/adaptive_reach/closed_loop.py" and current[name] != expected:
            raise ValueError(f"Frozen prior Scout code changed: {name}")
    paths = [HERE / name for name in ("predictor.py", "guidance.py", "closed_loop.py", "protocol.md", "starts.json")]
    paths += [ROOT / "experiments" / name for name in (
        "scout_mujoco/planner.py", "scout_mujoco/model/reference_manifest.json",
        "scout_mujoco/data/batch1.jsonl.gz", "scout_return_course/data/prefix.csv")]
    return current | {str(path.relative_to(ROOT)): bench.file_hash(path) for path in paths}


def make_template():
    return next(case for case in bench.scout.cases() if case.umax[0] == 1.)


class Recorder:
    """Forward guidance and screening unchanged; retain the actual state of each attempted QP."""

    def __init__(self, planner, guidance):
        self.planner = planner
        self.guidance = guidance
        self.records = []

    def state(self, observation):
        record = {}
        self.records.append(record)
        try:
            state = self.guidance(observation)
        except REQUEST_ERRORS as exc:
            record["guidance_error"] = repr(exc)
            raise
        record["requested_x0"] = state
        record["phase"] = self.guidance.phase
        return state

    def plan(self, case, method, gate):
        result = self.planner.plan(case, method, gate=gate)
        self.records[-1]["diagnostics"] = tuple(result.get(key) for key in recovery.EXTRA)
        return result

    def attach(self, plans):
        attempted = [p for p in plans if p["status"] != "busy"]
        for plan, extra in zip(attempted, self.records, strict=True):
            if "guidance_error" in extra:
                plan["guidance_error"] = extra["guidance_error"]
            if "requested_x0" in extra:
                plan.update(requested_x0=extra["requested_x0"].tolist(), phase=extra["phase"])
            if "diagnostics" in extra:
                for (key, cast), value in zip(recovery.EXTRA.items(), extra["diagnostics"], strict=True):
                    if value is not None:
                        plan[key] = cast(value)


def prepare(template):
    from .guidance import Guidance
    planners, setup = {}, {}
    for mode, flags in ARMS.items():
        t0 = perf_counter_ns()
        planner = ScreenPrepared(template, bench.scout)
        setup_ms = (perf_counter_ns() - t0) / 1e6
        warm = Recorder(planner, Guidance(*flags))
        times = []
        for obs in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            log = bench.measured_request(warm, template, np.array(obs), "screen", state_fn=warm.state)
            if "error" in log:
                raise RuntimeError(f"Warmup failed for {mode}: {log['error']}")
            times.append(log["wall_ns"] / 1e6)
        planners[mode] = planner
        setup[mode] = {"setup_ms": setup_ms, "warmup_ms": times}
    return planners, setup


def run_episode(robot, planner, template, seed, budget, mode, tick_ns, cohort):
    from .guidance import Guidance
    recorder = Recorder(planner, Guidance(*ARMS[mode]))
    row = bench.episode(robot, recorder, template, seed, budget, "screen", state_fn=recorder.state)
    row.update(mode=mode, cohort=cohort)
    recorder.attach(row["plans"])
    for p, extra in zip(row["plans"], screen.queue_metadata(row["plans"], tick_ns), strict=True):
        p.update(extra)
    return row


def audit_guidance(row):
    from .guidance import Guidance
    guidance = Guidance(*ARMS[row["mode"]])
    total = 0
    for plan in row["plans"]:
        if plan["status"] == "busy":
            if "requested_x0" in plan:
                raise ValueError("Guidance advanced during a busy release")
            continue
        obs = np.array(plan["observation"])
        try:
            state = guidance(obs)
        except REQUEST_ERRORS as exc:
            if (plan["status"] != "error" or repr(exc) != plan.get("guidance_error")
                    or repr(exc) != plan.get("error") or "requested_x0" in plan or "queue" in plan):
                raise ValueError("Replayed guidance error differs from recorded request") from exc
            continue
        if "guidance_error" in plan:
            raise ValueError("Archived guidance error did not recur on replay")
        if not np.allclose(state, plan["requested_x0"], rtol=0, atol=1e-12) or plan["phase"] != guidance.phase:
            raise ValueError("Replayed guidance differs from the actual QP input or phase")
        if row["mode"] == "baseline" and not np.array_equal(state, bench.tracking_state(obs)):
            raise ValueError("Original projection differs from prior screened controller")
        total += 1
    return total


def summarize(rows, out, cohort, tick_ns):
    if (any(r["cohort"] != cohort for r in rows) or
        [(r["seed"], r["budget_ms"], r["mode"]) for r in rows] != list(orders(cohort))):
        raise ValueError("Measured episodes differ from the prespecified factorial order")
    metrics = [screen.per_episode(r, tick_ns) for r in rows]
    recovery.write_csv(out / "per_episode.csv", metrics)


def measure(model, out, cohort):
    import clarabel, mujoco, scipy
    robot, template = bench.make_plant(model), make_template()
    tick_ns = bench.old.physics_tick(robot)
    order = list(orders(cohort))
    out.mkdir(exist_ok=True, parents=True)
    raw = out / bench.RAW
    if raw.exists():
        raise FileExistsError(f"Timing archive already exists: {raw}")
    fingerprints = sources()
    planners, setup = prepare(template)
    rows = []
    with gzip.open(raw, "xt", compresslevel=6) as archive:
        for seed, budget, mode in order:
            row = run_episode(robot, planners[mode], template, seed, budget, mode, tick_ns, cohort)
            archive.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            archive.flush()
            rows.append(row)
            if len(rows) % 8 == 0:
                print(f"{len(rows)}/{len(order)} episodes", flush=True)
    if fingerprints != sources():
        raise RuntimeError("Source files changed during measurement")
    manifest = dict(cohort=cohort, starts=json.loads(STARTS.read_text())[cohort], factors=ARMS,
                    budgets_ms=bench.BUDGETS, sources=fingerprints, prior_protocol_sha256=bench.file_hash(PRIOR),
                    setup_by_mode=setup, frozen_qp_model_key=model_key(template), model_manifest=robot.manifest,
                    physics_tick_ns=tick_ns, archive_sha256=bench.file_hash(raw),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    mujoco=mujoco.__version__, clarabel=clarabel.__version__, platform=platform.platform())
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summarize(rows, out, cohort, tick_ns)


def verify(model, data, out):
    robot = bench.make_plant(model)
    raw, manifest = data / bench.RAW, json.loads((data / "protocol.json").read_text())
    tick_ns = bench.old.physics_tick(robot)
    if (bench.file_hash(raw) != manifest["archive_sha256"] or robot.manifest != manifest["model_manifest"]
            or tick_ns != manifest["physics_tick_ns"] or sources() != manifest["sources"]
            or model_key(make_template()) != manifest["frozen_qp_model_key"]
            or bench.file_hash(PRIOR) != manifest["prior_protocol_sha256"]):
        raise ValueError("Recorded timing archive, sources, model or clock differs from measurement")
    with gzip.open(raw, "rt") as archive:
        rows = list(map(json.loads, archive))
    out.mkdir(exist_ok=True, parents=True)
    summarize(rows, out, manifest["cohort"], tick_ns)
    states = sum(audit_guidance(r) for r in rows)
    err = max(bench.verify_episode(robot, r) for r in rows)
    result = dict(episodes=len(rows), releases=sum(len(r["plans"]) for r in rows),
                  verified_guidance_inputs=states, maximum_physics_replay_error=err,
                  archive_sha256=manifest["archive_sha256"], frozen_qp_model_key=manifest["frozen_qp_model_key"])
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure", "verify"))
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cohort", choices=("heldout", "diagnostic"), help="Default for measurement: heldout")
    cli.add_argument("--data", type=Path, help="Measured archive used for verification; defaults to --out")
    args = cli.parse_args()
    if args.action == "measure":
        if args.data:
            cli.error("--data applies to verify")
        measure(args.model, args.out, args.cohort or "heldout")
    else:
        if args.cohort:
            cli.error("verify reads its cohort from the measured manifest")
        verify(args.model, args.data or args.out, args.out)

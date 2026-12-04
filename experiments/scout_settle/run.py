"""Time, pair and replay the Scout control and search factorial and stress repeat."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns

from experiments.scout_refine import run as previous
from experiments.scout_refine.guidance import RefinedGuidance
from experiments.scout_refine.search import FastPrepared

prior = previous.prior
bench = prior.bench
np = prior.np
HERE = Path(__file__).resolve().parent
STARTS = HERE / "starts.json"
REFERENCE = previous.HERE / "heldout/protocol.json"
ARMS = {"reference": (False, False), "control": (True, False),
        "search": (False, True), "both": (True, True)}
BUDGETS = previous.BUDGETS
REPEAT_ARMS = ("reference", "both")
STRESS_MS = 20


def starts(cohort):
    table = json.loads(STARTS.read_text())
    return table["heldout" if cohort == "repeat" else cohort]


def orders(cohort):
    if cohort == "repeat":
        yield from (r for r in reversed(list(orders("heldout")))
                    if r[1] == STRESS_MS and r[2] in REPEAT_ARMS)
        return
    counts = Counter()
    for start in starts(cohort):
        seed, family = start["seed"], start["family"]
        if (family, start["pose"]) != bench.old.scenario(seed):
            raise ValueError(f"Frozen scenario changed for {seed}")
        rank = counts[family]
        counts[family] += 1
        side = int(family == "right")
        for budget in previous.BUDGET_ORDERS[(rank + 3 * side) % 6]:
            for j in prior.ORDERS[(rank + side + BUDGETS.index(budget)) % 4]:
                yield seed, budget, tuple(ARMS)[j]


def sources():
    inherited = previous.sources()
    if inherited != json.loads(REFERENCE.read_text())["sources"]:
        raise ValueError("Reference controller differs from the published refinement trial")
    paths = [HERE / f for f in ("run.py", "guidance.py", "affine.py", "affine_cuts.py", "planes.npz", "starts.json", "protocol.md")]
    return inherited | {str(p.relative_to(prior.ROOT)): bench.file_hash(p) for p in paths}


def make_guidance(mode):
    if ARMS[mode][0]:
        from .guidance import SettlingGuidance
        return SettlingGuidance()
    return RefinedGuidance()


def make_search(mode, template):
    if ARMS[mode][1]:
        from .affine import AffinePrepared
        return AffinePrepared(template, bench.scout)
    return FastPrepared(template, bench.scout)


def prepare(template, modes):
    solvers, setup = {}, {}
    for mode in modes:
        begin = perf_counter_ns()
        solver = make_search(mode, template)
        elapsed = (perf_counter_ns() - begin) / 1e6
        record = prior.Recorder(solver, make_guidance(mode))
        warm = []
        for obs in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            value = bench.measured_request(record, template, np.array(obs), "screen", state_fn=record.state)
            if "error" in value:
                raise RuntimeError(f"{mode} warmup failed: {value['error']}")
            warm.append(value["wall_ns"] / 1e6)
        solvers[mode] = solver
        setup[mode] = {"setup_ms": elapsed, "warmup_ms": warm}
    return solvers, setup


def episode(robot, solver, template, seed, budget, mode, cohort, tick):
    recorder = prior.Recorder(solver, make_guidance(mode))
    row = bench.episode(robot, recorder, template, seed, budget, "screen", state_fn=recorder.state)
    row.update(mode=mode, cohort=cohort)
    recorder.attach(row["plans"])
    for p, meta in zip(row["plans"], prior.screen.queue_metadata(row["plans"], tick), strict=True):
        p.update(meta)
    return row


def audit_guidance(row):
    control = make_guidance(row["mode"])
    attempted = 0
    for p in row["plans"]:
        if p["status"] == "busy":
            if any(k in p for k in ("requested_x0", "wall_ns", "queue", "phase")):
                raise ValueError("Busy release recorded guidance or a command")
            continue
        if type(p.get("wall_ns")) is not int or p["wall_ns"] <= 0:
            raise ValueError("Attempted request lacks measured elapsed time")
        try:
            state = control(np.array(p["observation"]))
        except prior.REQUEST_ERRORS as exc:
            if (p["status"] != "error" or p.get("guidance_error") != repr(exc)
                    or p.get("error") != repr(exc) or "requested_x0" in p or "queue" in p):
                raise ValueError("Guidance error differs on replay") from exc
            continue
        recorded = np.asarray(p["requested_x0"])
        if (p.get("phase") != control.phase or "guidance_error" in p or recorded.shape != state.shape
                or not np.allclose(recorded, state, rtol=0., atol=1e-12)):
            raise ValueError("Guidance observation-to-QP state or phase differs on replay")
        attempted += 1
    return attempted


def validate_rows(rows, cohort):
    if ([(r["seed"],r["budget_ms"],r["mode"]) for r in rows] != list(orders(cohort))
            or any(r["cohort"] != cohort for r in rows)):
        raise ValueError("Mixed, reordered or incomplete experiment schedule")
    frozen = {p["seed"]: p for p in starts(cohort)}
    for r in rows:
        p = frozen[r["seed"]]
        if r["family"] != p["family"] or r["start"] != p["pose"]:
            raise ValueError("Archive start differs from freeze")


def summarize(rows, out, cohort, tick):
    validate_rows(rows, cohort)
    prior.recovery.write_csv(out / "per_episode.csv", [prior.screen.per_episode(r,tick) for r in rows])
    if cohort == "repeat":
        summary = []
        for mode in REPEAT_ARMS:
            sample = [r for r in rows if r["mode"] == mode]
            plans = [p for r in sample for p in r["plans"]]
            timed = [p["wall_ns"]/1e6 for p in plans if p["status"] != "busy"]
            counts = Counter(p["status"] for p in plans)
            summary.append(dict(mode=mode,budget_ms=STRESS_MS,starts=len(sample),
                successes=sum(r["success"] for r in sample),releases=len(plans),timed_requests=len(timed),
                on_time=counts["on_time"],late=counts["late"],busy=counts["busy"],error=counts["error"],
                position_cm_p50=float(100*np.median([r["ending"]["position_m"] for r in sample])),
                heading_deg_p50=float(math.degrees(np.median([r["ending"]["heading_rad"] for r in sample]))),
                latency_ms_p50=float(np.median(timed)),latency_ms_p95=float(np.percentile(timed,95))))
        prior.recovery.write_csv(out / "summary.csv",summary)
        outcomes = {(r["seed"],r["mode"]):r["success"] for r in rows}
        pairs = [(outcomes[s["seed"],"reference"], outcomes[s["seed"],"both"]) for s in starts(cohort)]
        prior.recovery.write_csv(out / "paired.csv",[dict(starts=len(pairs),
            gained=sum(b and not a for a,b in pairs), lost=sum(a and not b for a,b in pairs))])


def load_manifest(data):
    manifest = json.loads((data/"protocol.json").read_text())
    cohort = manifest["cohort"]
    expected_modes = list(REPEAT_ARMS if cohort == "repeat" else ARMS)
    budgets = [STRESS_MS] if cohort == "repeat" else list(BUDGETS)
    if (cohort not in ("heldout", "diagnostic", "repeat") or manifest["starts"] != starts(cohort)
            or manifest["arms"] != expected_modes or manifest["budgets_ms"] != budgets
            or manifest["factors"] != {m:list(ARMS[m]) for m in expected_modes}
            or manifest["sources"] != sources()
            or manifest["archive_sha256"] != bench.file_hash(data / bench.RAW)
            or manifest["frozen_qp_model_key"] != prior.model_key(prior.make_template())
            or manifest["prior_protocol_sha256"] != bench.file_hash(REFERENCE)):
        raise ValueError("Archive, starts, frozen model or implementation differs")
    return manifest


def primary_manifest(data):
    reference = load_manifest(data)
    if reference["cohort"] != "heldout":
        raise ValueError("The repeat requires the held-out primary archive")
    return reference


def load_archive(data, primary=None):
    manifest = load_manifest(data)
    if manifest["cohort"] == "repeat":
        ref = primary_manifest(primary or HERE/"heldout")
        if (manifest["primary_archive_sha256"] != ref["archive_sha256"]
                or manifest["physics_tick_ns"] != ref["physics_tick_ns"]
                or manifest["model_manifest"] != ref["model_manifest"]):
            raise ValueError("Repeat differs from its primary model or archive")
    with gzip.open(data / bench.RAW, "rt") as fp:
        rows = list(map(json.loads, fp))
    validate_rows(rows, manifest["cohort"])
    return manifest, rows


def load_average():
    return os.getloadavg() if hasattr(os, "getloadavg") else None


def measure(model, out, cohort, primary=None):
    import clarabel, mujoco, scipy
    out.mkdir(parents=True,exist_ok=True)
    raw = out/bench.RAW
    if raw.exists():
        raise FileExistsError(f"Choose a fresh timing directory: {raw}")
    pinned = sources()
    manifest = primary_manifest(primary or HERE/"heldout") if cohort == "repeat" else None
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    template = prior.make_template()
    key = prior.model_key(template)
    if key != json.loads(REFERENCE.read_text())["frozen_qp_model_key"]:
        raise ValueError("Constrained QP differs from the reference controller")
    if manifest and (manifest["physics_tick_ns"] != tick or manifest["model_manifest"] != robot.manifest):
        raise ValueError("Contact plant or clock changed from primary study")
    order = list(orders(cohort))
    modes = REPEAT_ARMS if cohort == "repeat" else tuple(ARMS)
    solvers, setup = prepare(template,modes)
    rows = []
    load_start = load_average()
    with gzip.open(raw,"xt",compresslevel=6) as archive:
        for seed,budget,mode in order:
            row = episode(robot, solvers[mode], template, seed,budget,mode,cohort,tick)
            archive.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
            archive.flush()
            rows.append(row)
            if len(rows)%16 == 0:
                print(f"{len(rows)}/{len(order)} episodes", flush=True)
    load_end = load_average()
    if sources() != pinned:
        raise RuntimeError("Source or asset changed during measurement")
    if manifest and bench.file_hash((primary or HERE/"heldout")/bench.RAW) != manifest["archive_sha256"]:
        raise RuntimeError("Primary archive changed during the timing repeat")
    previous.save_json(out/"protocol.json",dict(cohort=cohort,starts=starts(cohort),arms=modes,
        factors={m:ARMS[m] for m in modes}, budgets_ms=[STRESS_MS] if cohort=="repeat" else BUDGETS,
        setup_by_mode=setup,sources=pinned,frozen_qp_model_key=key,model_manifest=robot.manifest,
        prior_protocol_sha256=bench.file_hash(REFERENCE),physics_tick_ns=tick,
        primary_archive_sha256=manifest["archive_sha256"] if manifest else None,
        archive_sha256=bench.file_hash(raw),logical_cpu_count=os.cpu_count(),load_average_1_5_15min_start=load_start,
        load_average_1_5_15min_end=load_end,platform=platform.platform(),python=platform.python_version(),
        numpy=np.__version__,scipy=scipy.__version__,clarabel=clarabel.__version__,mujoco=mujoco.__version__))
    summarize(rows,out,cohort,tick)


def verify(model,data,out,primary=None):
    manifest, rows = load_archive(data,primary)
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    if robot.manifest != manifest["model_manifest"] or tick != manifest["physics_tick_ns"]:
        raise ValueError("Model assets or physics clock differ on replay")
    out.mkdir(exist_ok=True,parents=True)
    summarize(rows,out,manifest["cohort"],tick)
    states = sum(audit_guidance(r) for r in rows)
    error = max(bench.verify_episode(robot,r) for r in rows)
    result = dict(episodes=len(rows),releases=sum(len(r["plans"]) for r in rows),verified_guidance_inputs=states,
                  maximum_physics_replay_error=error,archive_sha256=manifest["archive_sha256"])
    previous.save_json(out/"verification.json",result)
    print(json.dumps(result))


def compare(data,out,primary=None):
    manifest, rows = load_archive(data,primary)
    template = prior.make_template()
    solvers = [make_search(mode,template) for mode in ("reference","search")]
    checks = []
    for r in rows:
        seed,budget,arm = r["seed"],r["budget_ms"],r["mode"]
        cycle = (seed + tuple(ARMS).index(arm) + BUDGETS.index(budget)) % bench.old.RELEASES
        p = r["plans"][cycle]
        result = dict(seed=seed,family=r["family"],budget_ms=budget,mode=arm,cycle=cycle,status=p["status"],
                      comparison="no_archived_queue", T=p.get("T"), objective_delta=None,queue_delta=None)
        checks.append(result)
        if "queue" not in p:
            continue
        case = replace(template,x0=np.array(p["requested_x0"]))
        try:
            options = [s.plan(case, "screen", gate=bench.gate.enable) for s in solvers]
        except prior.REQUEST_ERRORS:
            result["comparison"] = "solver_error"
            continue
        if any(a["T"] != p["T"] for a in options):
            result["comparison"] = "horizon_mismatch"
            continue
        objective = max(abs(a["J"]-p["J"]) for a in options)
        queue = max(float(np.max(np.abs(a["queue"]-np.asarray(p["queue"])))) for a in options)
        result.update(objective_delta=objective,queue_delta=queue,
                      comparison="matched" if objective == 0 and queue == 0 else "numerical_mismatch")
    counts = Counter(r["comparison"] for r in checks)
    summary = dict(archive_sha256=manifest["archive_sha256"],samples=len(checks),
        checked=len(checks)-counts["no_archived_queue"],matched=counts["matched"],statuses=dict(counts),
        max_abs_objective_delta=max((r["objective_delta"] for r in checks if r["objective_delta"] is not None),default=None),
        max_abs_queue_delta=max((r["queue_delta"] for r in checks if r["queue_delta"] is not None),default=None))
    out.mkdir(exist_ok=True,parents=True)
    prior.recovery.write_csv(out/"same_state.csv",checks)
    previous.save_json(out/"same_state.json",summary)
    print(json.dumps(summary))
    if summary["matched"] != summary["checked"]:
        raise ValueError("Same-state reference and refined searches diverged")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("measure","verify","compare"))
    cli.add_argument("--model",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--primary",type=Path,help="Main archive for a repeat; defaults to the published heldout archive")
    cli.add_argument("--cohort",choices=("heldout","diagnostic","repeat"))
    args = cli.parse_args()
    if args.action in ("measure","verify") and args.model is None:
        cli.error("--model is required for measure and verify")
    if args.action=="measure":
        if args.data or (args.primary and args.cohort != "repeat"):
            cli.error("Measurement requires fresh --out, with optional --primary only for --cohort repeat")
        measure(args.model,args.out,args.cohort or "heldout",args.primary)
    elif args.cohort:
        cli.error("The archive supplies the cohort during verification")
    elif args.action=="verify":
        verify(args.model,args.data or args.out,args.out,args.primary)
    else:
        compare(args.data or args.out,args.out,args.primary)

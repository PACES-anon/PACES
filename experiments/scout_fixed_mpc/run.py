"""Prepare, select, measure and independently replay the Scout horizon study."""
import argparse
from dataclasses import replace
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import time

# Configure the numerical libraries before their first import, identically in
# all three arms. Formal timing runs serially on one declared idle CPU.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from . import design
from .backend import Controller, make_template, audit_input
from .plant import Probe, LIMITS
from experiments.scout_settle.guidance import SettlingGuidance
from experiments.adaptive_reach.closed_loop import advance
from experiments.adaptive_reach.planner import model_key


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = "episodes.jsonl.gz"
ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    packages = ("scout_fixed_mpc", "scout_tail", "scout_settle", "scout_refine",
                "scout_turn", "scout_screen", "scout_recovery", "adaptive_reach",
                "multistep_reach", "scout_mujoco", "bounded_quad")
    files = set()
    for package in packages:
        files.update(p for p in (ROOT/"experiments"/package).rglob("*.py")
                     if not p.name.startswith("test_"))
    files.update((ROOT/"reproduction").glob("*.py"))
    files.update((ROOT/"experiments/scout_settle/planes.npz",
                  ROOT/"experiments/scout_tail/capture.npz",
                  ROOT/"experiments/scout_mujoco/data/batch1.jsonl.gz",
                  ROOT/"experiments/scout_return_course/data/prefix.csv",
                  ROOT/"experiments/scout_mujoco/model/reference_manifest.json",
                  ROOT/"experiments/scout_fixed_mpc/protocol.md"))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def runtime():
    import clarabel, mujoco, scipy
    modules = ("clarabel.clarabel", "numpy._core._multiarray_umath", "scipy.linalg._fblas", "mujoco._functions")
    binaries = {name: digest(importlib.import_module(name).__file__) for name in modules}
    for path in sorted(Path(mujoco.__file__).parent.glob("libmujoco*")):
        if path.is_file():
            binaries[path.name] = digest(path)
    return dict(python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, clarabel=clarabel.__version__,
                mujoco=mujoco.__version__, platform=platform.platform(),
                native_sha256=binaries,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                load=list(os.getloadavg()))


def resource_gate(confirmed, shared_host=False):
    if confirmed and shared_host:
        raise ValueError("Choose exactly one resource declaration")
    if not confirmed and not shared_host:
        raise ValueError("Wait for explicit idle-soar confirmation; pass --idle-confirmed only then")
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Formal development/measurement requires single-CPU Linux affinity")


def request(controller, template, guidance, observation):
    started, cpu = time.perf_counter_ns(), time.process_time_ns()
    row = {}
    try:
        x = guidance(observation)
        row.update(requested_x0=x.tolist(), guidance_phase=guidance.phase)
        result = controller.plan(replace(template, x0=x))
        queue = np.asarray(result["queue"])
        if (queue.shape != (result["T"], 2) or not np.isfinite(queue).all()
                or np.max(np.abs(queue)) > .75+1e-8):
            raise ArithmeticError("Invalid complete wheel queue")
    except ERRORS as exc:
        row.update(error=repr(exc), error_type=f"{type(exc).__module__}.{type(exc).__qualname__}")
        result = None
    # Includes guidance, state construction, candidate solve, shared recovery
    # and complete queue validation; JSON conversion is separately excluded.
    row.update(wall_ns=time.perf_counter_ns()-started, cpu_ns=time.process_time_ns()-cpu)
    if result is not None:
        for key in ("T", "K", "qps", "J", "bound_ms", "latency_ms", "repaired_candidates",
                    "selected_repaired", "max_control_correction", "max_repaired_cost_change"):
            row[key] = result[key]
        row.update(queue=queue.tolist(), raw_queue_excess=max(0.,float(np.max(np.abs(queue)))-.75))
    return row


def episode(probe, controller, template, case, job, *, releases=40, request_fn=request):
    probe.reset(case)
    guidance = SettlingGuidance()
    tick_ns = 2_000_000
    period, slot = 100, 50
    # Identical two-slot pre-existing queue holds the registered starting wheel
    # commands for at most 200 ms, then uses the existing zero-on-exhaustion rule.
    active, source = [case["wheel_speeds_mps"][:]]*2, 0
    busy_ns, plans = 0, []
    failure = None
    real_delay = job["phase"] == "measured"
    for cycle in range(releases):
        release = cycle*period
        log = dict(cycle=cycle, release_ns=release*tick_ns, observation=probe.observe().tolist())
        install = None
        if release*tick_ns < busy_ns:
            log["status"] = "busy"
        else:
            log.update(request_fn(controller, template, guidance, np.array(log["observation"])))
            duration = log["wall_ns"] if real_delay else 0
            busy_ns = release*tick_ns+duration
            log.update(completed_ns=release*tick_ns+log["wall_ns"], effective_duration_ns=duration)
            if "error" in log:
                log["status"] = "error"
            elif real_delay and duration > job["budget_ms"]*1_000_000:
                log["status"] = "late"
            else:
                log["status"] = "on_time"
                install = (busy_ns+tick_ns-1)//tick_ns
                log["installed_tick"] = install
        plans.append(log)
        try:
            active, source = advance(probe, release, release+period, install, log.get("queue"),
                                     release, active, source, slot)
        except FloatingPointError as exc:
            failure = repr(exc)
            break
    planning_ok = all(p["status"] != "error" for p in plans)
    metrics = probe.result(planning_ok)
    complete = failure is None and len(plans) == releases
    good = complete and planning_ok and all(metrics["ending"][k] <= v for k,v in LIMITS.items())
    if not complete:
        metrics.update(settled_s=None, restricted_settle_s=8.)
    return {k: case[k] for k in ("case_id","split","stratum","distance","side","speed_mps")} | job | metrics | dict(
        initial=probe.initial, plans=plans, completed=complete, physics_failure=failure,
        scheduled_releases=releases, success=bool(good), imposed_zero_delay=not real_delay)


def replay(probe, row, case):
    """Integrate an independent sorted event list; no solver or advance() call."""
    if (row["phase"] not in ("development","immediate","measured","smoke")
            or type(row["scheduled_releases"]) is not int or row["scheduled_releases"] <= 0
            or (row["completed"] and len(row["plans"]) != row["scheduled_releases"])):
        raise ValueError("Invalid phase or incomplete release census")
    probe.reset(case)
    if probe.initial != row["initial"]:
        raise ValueError("Initial physical state changed")
    period, slot, tick_ns = 100, 50, 2_000_000
    last = row["scheduled_releases"]*period
    boundaries = set(range(0,last+1,slot))
    arrivals, busy, guidance = {}, 0, SettlingGuidance()
    for i, p in enumerate(row["plans"]):
        now = i*period*tick_ns
        if p["cycle"] != i or p["release_ns"] != now:
            raise ValueError("Release mismatch")
        if now < busy:
            expected = "busy"
        else:
            if type(p.get("wall_ns")) is not int or p["wall_ns"] < 0:
                raise ValueError("Invalid request duration")
            effective = p["wall_ns"] if row["phase"] == "measured" else 0
            busy = now+effective
            if p["effective_duration_ns"] != effective or p["completed_ns"] != now+p["wall_ns"]:
                raise ValueError("Completion timer mismatch")
            try:
                x = guidance(np.array(p["observation"]))
                if not np.array_equal(x, p["requested_x0"]) or guidance.phase != p["guidance_phase"]:
                    raise ValueError("Guidance state differs")
            except ERRORS as exc:
                # A solver error still has a valid guidance state; a genuine
                # guidance failure must recur with the identical exception.
                if "requested_x0" in p or repr(exc) != p.get("error"):
                    raise
            expected = "error" if "error" in p else (
                "late" if row["phase"] == "measured" and effective > row["budget_ms"]*1_000_000 else "on_time")
        if expected != p["status"]:
            raise ValueError("Delivery classification mismatch")
        if expected == "on_time":
            t = (busy+tick_ns-1)//tick_ns
            if p["installed_tick"] != t:
                raise ValueError("Installation tick mismatch")
            arrivals[t] = (i*period,p["queue"])
            boundaries.add(t)
    if not row["completed"]:
        # Failed trajectories are retained, but cannot pass the complete-physics
        # gate and cannot be used as positive performance evidence.
        raise ValueError("Incomplete physics requires diagnosis; archive retained")
    queue, source = [case["wheel_speeds_mps"][:]]*2, 0
    worst = 0.
    timeline = sorted(boundaries)
    for a,b in zip(timeline,timeline[1:]):
        if a % period == 0:
            expected = row["plans"][a//period]["observation"]
            worst = max(worst,float(np.max(abs(probe.observe()-expected))))
        if a in arrivals:
            source, queue = arrivals[a]
        j = (a-source)//slot
        probe.step(queue[j] if j < len(queue) else [0.,0.],b-a)
    metrics = probe.result(all(p["status"] != "error" for p in row["plans"]))
    if any(metrics[k] != row[k] for k in metrics) or worst > 1e-8:
        raise ValueError(f"Independent physical replay mismatch: {worst}")
    expected_success = all(metrics["ending"][k] <= v for k,v in LIMITS.items()) and all(p["status"] != "error" for p in row["plans"])
    if expected_success != row["success"]:
        raise ValueError("Success flag differs")
    return worst


def registry(path, design_path):
    if Path(path).exists():
        raise FileExistsError(path)
    frozen = design.load_design(design_path)
    save(path, dict(schema=1, design_sha256=digest(design_path), design_digest=design.digest(frozen),
                    sources=sources(), model_key=model_key(make_template()), status="prepared_not_measured"))


def check_registration(path, design_path):
    reg = read(path)
    frozen = design.load_design(design_path)
    if (reg["sources"] != sources() or reg["design_sha256"] != digest(design_path)
            or reg["design_digest"] != design.digest(frozen) or reg["model_key"] != model_key(make_template())):
        raise ValueError("Source, model or frozen input registration changed")
    return reg, frozen


def load_archive(data, design_path, registration_path, development_data=None):
    reg, frozen = check_registration(registration_path, design_path)
    meta = read(Path(data)/"protocol.json")
    if (meta["registration_sha256"] != digest(registration_path) or meta["archive_sha256"] != digest(Path(data)/RAW)):
        raise ValueError("Archive lineage mismatch")
    with gzip.open(Path(data)/RAW,"rt") as stream:
        rows = list(map(json.loads,stream))
    selection = meta.get("selection")
    expected = design.schedule(frozen, meta["phase"], selection)
    keys = ("case_id","method","horizon","budget_ms","order")
    if [[r[k] for k in keys] for r in rows] != [[j[k] for k in keys] for j in expected]:
        raise ValueError("Campaign census/order incomplete")
    case_map = {c["case_id"]:c for c in frozen["cases"]}
    for row in rows:
        original = case_map[row["case_id"]]
        if (row["phase"] != meta["phase"] or row["scheduled_releases"] != 40
                or any(row[k] != original[k] for k in ("split","stratum","distance","side","speed_mps"))):
            raise ValueError("Episode phase, population or denominator changed")
    if meta["phase"] != "development":
        validate_selection(selection, registration_path, design_path, development_data)
    return frozen, meta, rows


def validate_selection(selection, registration_path, design_path, development_data=None):
    from .report import select_horizon
    dev = Path(development_data or selection["development_archive"])
    frozen, meta, rows = load_archive(dev, design_path, registration_path)
    audit = read(dev/"verification.json")
    if (meta["phase"] != "development" or not audit["passed"]
            or audit["archive_sha256"] != meta["archive_sha256"]
            or selection["development_archive_sha256"] != meta["archive_sha256"]
            or selection["registration_sha256"] != digest(registration_path)):
        raise ValueError("Fixed horizon lacks verified complete development evidence")
    chosen = select_horizon(rows,frozen)
    if any(selection[k] != v for k,v in chosen.items()):
        raise ValueError("Development selection does not reproduce")
    return selection


def load_selection(path, registration_path, design_path, development_data=None):
    return validate_selection(read(path),registration_path,design_path,development_data)


def measure(args):
    shared_host=getattr(args,"shared_host_confirmed",False)
    resource_gate(args.idle_confirmed, shared_host)
    _, frozen = check_registration(args.registration,args.design)
    selection = None if args.phase == "development" else load_selection(args.selection,args.registration,args.design,args.development_data)
    start_runtime=runtime()
    if selection is not None:
        dev=Path(args.development_data or selection["development_archive"])
        prior_runtime=read(dev/"protocol.json")["runtime_before"]
        if any(start_runtime[k] != prior_runtime[k] for k in
               ("python","numpy","scipy","clarabel","mujoco","native_sha256")):
            raise ValueError("Development and test require the same numerical/physics runtime")
    jobs = design.schedule(frozen,args.phase,selection)
    args.out.mkdir(parents=True,exist_ok=False)
    probe, template = Probe(args.model), make_template()
    cases = {c["case_id"]:c for c in frozen["cases"]}
    controllers, setup = {}, {}
    shared = None
    for job in jobs:
        key=(job["method"],job["horizon"])
        if key not in controllers:
            ctl=Controller(template,*key,prepared=shared if args.phase=="development" else None)
            if args.phase == "development":
                shared=ctl.prepared
            controllers[key]=ctl
            setup[str(key)]=ctl.setup_ms
    with gzip.open(args.out/RAW,"xt") as stream:
        for i,job in enumerate(jobs):
            job=job | dict(phase=args.phase)
            ctl=controllers[(job["method"],job["horizon"])]
            row=episode(probe,ctl,template,cases[job["case_id"]],job)
            stream.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            stream.flush()
            if (i+1)%24==0:
                print(f"{i+1}/{len(jobs)}",flush=True)
    check_registration(args.registration,args.design)
    end_runtime=runtime()
    if start_runtime["native_sha256"] != end_runtime["native_sha256"] or start_runtime["affinity"] != end_runtime["affinity"]:
        raise ValueError("Native runtime or CPU affinity changed during campaign; raw records retained")
    save(args.out/"protocol.json",dict(schema=1,phase=args.phase,selection=selection,
         registration_sha256=digest(args.registration),archive_sha256=digest(args.out/RAW),
         model_manifest=probe.manifest, runtime_before=start_runtime,runtime_after=end_runtime,
         setup_ms=setup, idle_declaration=bool(args.idle_confirmed),shared_host_declaration=shared_host,
         resource_scope=("Operator-authorized shared host; competing tasks present; single CPU affinity; no exclusive-host timing claim"
                         if shared_host else "Operator-declared idle host; single CPU affinity; no OS isolation proof")))


def verify(args):
    frozen,meta,rows=load_archive(args.data,args.design,args.registration,args.development_data)
    probe=Probe(args.model)
    if probe.manifest != meta["model_manifest"]:
        raise ValueError("Physics model differs")
    cases={c["case_id"]:c for c in frozen["cases"]}
    failed=[]
    worst=0.
    for row in rows:
        try:
            worst=max(worst,replay(probe,row,cases[row["case_id"]]))
        except ERRORS as exc:
            failed.append(dict(case_id=row["case_id"],method=row["method"],error=repr(exc)))
    result=dict(passed=not failed,episodes=len(rows),failures=failed,
                maximum_observation_error=worst,archive_sha256=meta["archive_sha256"])
    save(args.data/"verification.json",result)
    if failed:
        raise ValueError(f"{len(failed)} replay failures retained")


def audit(args):
    frozen,meta,rows=load_archive(args.data,args.design,args.registration,args.development_data)
    if meta["phase"] not in ("immediate","measured"):
        raise ValueError("Same-input audit applies after fixed-horizon selection")
    selected=meta["selection"]["selected_horizon"]
    template=make_template()
    controllers={m:Controller(template,m,selected if m=="fixed" else None) for m in design.METHODS}
    failures=[]
    count=0
    statuses={}
    # Every attempted frozen QP input from all three independent trajectories;
    # no selection of only agreeing requests. Audit timers are not performance.
    with gzip.open(args.data/"same_input.jsonl.gz","xt") as stream:
        for episode_row in rows:
            for p in episode_row["plans"]:
                if "requested_x0" not in p:
                    continue
                key={k:episode_row[k] for k in ("case_id","method","budget_ms","order")}
                key["cycle"]=p["cycle"]
                try:
                    r=audit_input(replace(template,x0=np.array(p["requested_x0"])),selected,controllers)
                    current=r[episode_row["method"]]
                    if "error" in p:
                        r["archive_return_equal"] = (current.get("error") == p["error"]
                            and current.get("error_type") == p.get("error_type"))
                    else:
                        r["archive_return_equal"] = ("error" not in current and current["T"]==p["T"]
                            and current["J"]==p["J"] and np.array_equal(current["queue"],p["queue"]))
                    r["passed"] &= r["archive_return_equal"]
                except ERRORS as exc:
                    r=dict(passed=False,error=repr(exc))
                count+=1
                status=r.get("status","audit_error")
                statuses[status]=statuses.get(status,0)+1
                if not r["passed"]:
                    failures.append(key)
                stream.write(json.dumps(key|r,separators=(",",":"),allow_nan=False)+"\n")
    save(args.data/"same_input_check.json",dict(passed=count>0 and not failures,
         audited_requests=count,status_counts=statuses,failures=failures,archive_sha256=meta["archive_sha256"],
         audit_sha256=digest(args.data/"same_input.jsonl.gz")))
    if not count or failures:
        raise ValueError("Same-input failures retained; no positive equivalence claim")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","measure","verify","select","audit","report"))
    parser.add_argument("--design",type=Path,default=HERE/"inputs.json")
    parser.add_argument("--registration",type=Path,default=HERE/"registration.json")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--development-data",type=Path,help="Verified development archive after relocation")
    parser.add_argument("--phase",choices=("development","immediate","measured"))
    parser.add_argument("--idle-confirmed",action="store_true")
    parser.add_argument("--shared-host-confirmed",action="store_true",help="Explicitly authorized shared-host campaign, separately labelled")
    args=parser.parse_args()
    if args.action=="register":
        registry(args.registration,args.design)
    elif args.action=="measure":
        if not args.phase or not args.model or not args.out or (args.phase!="development" and not args.selection):
            parser.error("measure needs --phase --model --out and, after development, --selection")
        measure(args)
    elif args.action in ("verify","audit"):
        if not args.data or (args.action=="verify" and not args.model):
            parser.error("verify/audit needs --data; verify also needs --model")
        (verify if args.action=="verify" else audit)(args)
    else:
        from .report import select_horizon, write_report
        if not args.data or not args.out:
            parser.error("select/report needs --data and --out")
        frozen,meta,rows=load_archive(args.data,args.design,args.registration,args.development_data)
        checked=read(args.data/"verification.json")
        if not checked["passed"] or checked["archive_sha256"] != meta["archive_sha256"]:
            raise ValueError("Replay verification required")
        if args.action=="select":
            if args.out.exists():
                raise FileExistsError(args.out)
            result=select_horizon(rows,frozen)
            save(args.out,result | dict(development_archive=str(args.data.resolve()),
                 development_archive_sha256=meta["archive_sha256"],registration_sha256=digest(args.registration)))
        else:
            if meta["phase"] != "development":
                checked=read(args.data/"same_input_check.json")
                if not checked["passed"] or checked["archive_sha256"] != meta["archive_sha256"] or checked["audit_sha256"] != digest(args.data/"same_input.jsonl.gz"):
                    raise ValueError("Complete same-input audit required for reporting")
            write_report(rows,args.out)


if __name__=="__main__":
    main()

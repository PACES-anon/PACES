"""Repeat two frozen controllers on the primary starts, in reversed order."""
import argparse
from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import platform
from time import perf_counter_ns

from . import run
from experiments.scout_turn.results import LIMITS, write_csv

np = run.np
bench = run.bench
prior = run.prior
ROOT = run.HERE
MODES = ("capture", "both")


def schedule():
    return [(s,b,m) for s,b,m in reversed(list(run.orders("heldout"))) if m in MODES]


def repeat_hashes():
    return {p.name: bench.file_hash(p) for p in (Path(__file__), ROOT / "repeat_protocol.md")}


def primary(data):
    manifest, rows = run.load_archive(data)
    if manifest["cohort"] != "heldout" or manifest["sources"] != run.sources():
        raise ValueError("The primary hardware-independent experiment must have identical frozen sources")
    if [(r["seed"],r["budget_ms"],r["mode"]) for r in rows] != list(run.orders("heldout")):
        raise ValueError("Primary archive differs from its prespecified schedule")
    return manifest, {(r["seed"],r["budget_ms"],r["mode"]):r for r in rows if r["mode"] in MODES}


def prepare(template):
    solvers, setup = {}, {}
    for mode in MODES:
        start = perf_counter_ns()
        solver = run.make_search(mode, template)
        elapsed = (perf_counter_ns()-start)/1e6
        recorder = prior.Recorder(solver, run.make_guidance(mode))
        times = []
        for observation in ((-1.1, .02, 0., 0., 0.), (-.15, 0., 0., .20, .20)):
            warm = bench.measured_request(recorder, template, np.array(observation), "screen", state_fn=recorder.state)
            if "error" in warm:
                raise RuntimeError(f"Warmup failed for {mode}: {warm['error']}")
            times.append(warm["wall_ns"]/1e6)
        setup[mode] = {"setup_ms":elapsed, "warmup_ms":times}
        solvers[mode] = solver
    return solvers, setup


def summarize(rows, primary_index, out, tick_ns):
    keys = [(r["seed"],r["budget_ms"],r["mode"]) for r in rows]
    if keys != schedule() or any(r["cohort"] != "timing_repeat" for r in rows):
        raise ValueError("Incomplete or reordered timing repeat")
    index = dict(zip(keys, rows, strict=True))
    details = []
    for key,row in index.items():
        earlier = primary_index[key]
        if row["family"] != earlier["family"] or row["start"] != earlier["start"]:
            raise ValueError("Timing repeat changed the starting pose")
        details.append(prior.screen.per_episode(row,tick_ns) | {"primary_success":earlier["success"]})
    write_csv(out/"per_episode.csv",details)
    summary, pairs = [], []
    for b in run.BUDGETS:
        for m in MODES:
            sample = [r for r in rows if r["budget_ms"] == b and r["mode"] == m]
            plans = [p for r in sample for p in r["plans"]]
            timed = [p["wall_ns"]/1e6 for p in plans if p["status"] != "busy"]
            count = Counter(p["status"] for p in plans)
            for r in sample:
                stats = r["ending"]
                if bool(all(stats[k]<=bound for k,bound in LIMITS) and all(p["status"]!="error" for p in r["plans"])) != r["success"]:
                    raise ValueError("Repeat success does not match the physical terminal state or request errors")
            before = np.array([primary_index[r["seed"],b,m]["success"] for r in sample],dtype=bool)
            after = np.array([r["success"] for r in sample],dtype=bool)
            summary.append(dict(budget_ms=b,mode=m,starts=len(sample),successes=int(np.sum(after)),
                                successes_primary=int(np.sum(before)),gained_vs_primary=int(np.sum(after & ~before)),
                                lost_vs_primary=int(np.sum(before & ~after)),releases=len(plans),timed_requests=len(timed),
                                on_time=count["on_time"],late=count["late"],busy=count["busy"],error=count["error"],
                                position_cm_p50=float(100*np.median([r["ending"]["position_m"] for r in sample])),
                                heading_deg_p50=float(math.degrees(np.median([r["ending"]["heading_rad"] for r in sample]))),
                                latency_ms_p50=float(np.median(timed)),latency_ms_p95=float(np.percentile(timed,95))))
        paired = [(r["success"],index[r["seed"],b,"both"]["success"]) for r in rows
                  if r["budget_ms"] == b and r["mode"]=="capture"]
        pairs.append(dict(budget_ms=b, starts=len(paired),gained=sum(y and not x for x,y in paired),
                          lost=sum(x and not y for x,y in paired),both_docked=sum(x and y for x,y in paired),
                          neither_docked=sum(not x and not y for x,y in paired)))
    write_csv(out/"summary.csv",summary)
    write_csv(out/"paired.csv",pairs)


def measure(model, reference, out):
    import clarabel, mujoco, scipy
    source, initial = primary(reference)
    repeats = repeat_hashes()
    out.mkdir(parents=True,exist_ok=True)
    raw = out/bench.RAW
    if raw.exists():
        raise FileExistsError(f"Choose a new output directory; {raw} already exists")
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    if robot.manifest != source["model_manifest"] or tick != source["physics_tick_ns"]:
        raise ValueError("Repeat plant or clock differs from the primary batch")
    template = prior.make_template()
    solvers, setup = prepare(template)
    start_load = os.getloadavg() if hasattr(os,"getloadavg") else None
    rows = []
    order = schedule()
    with gzip.open(raw,"xt",compresslevel=6) as archive:
        for seed,budget,mode in order:
            rec = prior.Recorder(solvers[mode],run.make_guidance(mode))
            row = bench.episode(robot, rec, template, seed, budget, "screen", state_fn=rec.state)
            row.update(cohort="timing_repeat",mode=mode)
            rec.attach(row["plans"])
            for p, meta in zip(row["plans"], prior.screen.queue_metadata(row["plans"],tick),strict=True):
                p.update(meta)
            archive.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            archive.flush()
            rows.append(row)
            if len(rows)%12==0:
                print(f"{len(rows)}/{len(order)} repeat episodes",flush=True)
    end_load = os.getloadavg() if hasattr(os,"getloadavg") else None
    if run.sources() != source["sources"] or repeats != repeat_hashes() or bench.file_hash(reference/bench.RAW)!=source["archive_sha256"]:
        raise ValueError("An experiment source or the primary archive changed while measuring")
    manifest = dict(cohort="timing_repeat",starts=source["starts"],arms=MODES,budgets_ms=run.BUDGETS,
                    sources=source["sources"],repeat_sources=repeats,model_manifest=robot.manifest,
                    frozen_qp_model_key=source["frozen_qp_model_key"],primary_archive_sha256=source["archive_sha256"],
                    archive_sha256=bench.file_hash(raw),physics_tick_ns=tick,setup_by_mode=setup,
                    logical_cpu_count=os.cpu_count(),load_average_1_5_15min_start=start_load,
                    load_average_1_5_15min_end=end_load,platform=platform.platform(),
                    python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                    clarabel=clarabel.__version__,mujoco=mujoco.__version__)
    run.save_json(out/"protocol.json",manifest)
    summarize(rows,initial,out,tick)


def verify(model,reference,data,out):
    main, initial = primary(reference)
    manifest = json.loads((data/"protocol.json").read_text())
    raw = data/bench.RAW
    robot = bench.make_plant(model)
    tick = bench.old.physics_tick(robot)
    if (manifest["cohort"] != "timing_repeat" or manifest["arms"] != list(MODES)
            or manifest["budgets_ms"] != list(run.BUDGETS) or manifest["starts"] != main["starts"]
            or manifest["sources"] != main["sources"] or manifest["repeat_sources"] != repeat_hashes()
            or manifest["primary_archive_sha256"] != main["archive_sha256"]
            or manifest["archive_sha256"] != bench.file_hash(raw)
            or manifest["frozen_qp_model_key"] != main["frozen_qp_model_key"]
            or manifest["model_manifest"] != robot.manifest or manifest["physics_tick_ns"] != tick):
        raise ValueError("Repeat archive, frozen sources, model or primary reference changed")
    with gzip.open(raw,"rt") as fp:
        rows=list(map(json.loads,fp))
    out.mkdir(parents=True,exist_ok=True)
    summarize(rows,initial,out,tick)
    states=sum(run.audit_guidance(r) for r in rows)
    discrepancy=max(bench.verify_episode(robot,r) for r in rows)
    result=dict(episodes=len(rows),releases=sum(len(r["plans"]) for r in rows),verified_guidance_inputs=states,
                maximum_physics_replay_error=discrepancy,primary_archive_sha256=main["archive_sha256"],
                archive_sha256=manifest["archive_sha256"])
    run.save_json(out/"verification.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("measure","verify"))
    cli.add_argument("--model",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--data",type=Path,help="Input repeat archive for verification; defaults to --out")
    cli.add_argument("--primary",type=Path,default=ROOT/"heldout",help="Reference primary archive")
    args=cli.parse_args()
    if args.action=="measure":
        if args.data:
            cli.error("--data applies to verification")
        measure(args.model,args.primary,args.out)
    else:
        verify(args.model,args.primary,args.data or args.out,args.out)

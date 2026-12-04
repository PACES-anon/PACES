"""Count actual QP and dual-proposal calls without instrumenting the latency trials."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


from experiments.piper_direct_fallback import frontend, planner as previous
from experiments.piper_gate import frozen, interleaved
from experiments.piper_motion_tail import second
from experiments.piper_screening.benchmark_env import resources
from experiments.piper_screening.frozen import fingerprint, inputs_from, write_lines
from experiments.piper_transfer import fixed_development as development, planner as qp, screening
from experiments.piper_transfer.run import CONTROL_DT, EPISODE_DURATION, PHYSICS_DT, ROOT, digest, freeze_input, save_json
from . import planner


def counted(solve, inputs, detailed=False):
    """Observe the actual calls, independently of the planner's own counters."""
    candidates, proposals = [], []
    original_candidate = qp._solve_horizon
    original_proposal = screening._proposal
    grid = inputs["horizons"]

    def candidate(*args):
        result, commands = original_candidate(*args)
        candidates.append(result)
        return result, commands

    def proposal(e, s, weights):
        k = len(e) // (2 * qp.JOINTS)
        before = grid[len(candidates)]
        y = original_proposal(e, s, weights)
        event = dict(before=before, prefix=k)
        if detailed:
            event["guarded_prefix_floor"] = second._load()[0].prefix(k, e, s, y)
        proposals.append(event)
        return y

    with patch.object(qp, "_solve_horizon", candidate), patch.object(screening, "_proposal", proposal):
        plan, info = solve(inputs)
    if (tuple(candidates) != plan.candidates or info["solved"] != len(candidates)
            or info.get("dual_proposals",len(proposals)) != len(proposals)):
        raise ValueError("Reported QP or proposal count differs from instrumented calls")
    return plan, dict(solved=len(candidates), gate_open=info["gate_open"], stop_before=info["stop_before"],
                      proposals=proposals, proposal_skips=info.get("proposal_skips",0))


def compare(case, i, phase, inputs, registered=False):
    identity = interleaved.input_hash(inputs)
    full = qp.scan(**inputs)
    full_digest = fingerprint(full.horizon, full.objective, full.commands)
    results = {}
    for name, solver in (("previous", previous.solve), ("new", planner.solve)):
        plan, result = counted(solver, inputs, registered)
        if fingerprint(plan.horizon,plan.objective,plan.commands) != full_digest:
            raise ValueError(f"Different selected queue in {case}/{i}/{name}")
        if plan.candidates != full.candidates[:len(plan.candidates)]:
            raise ValueError(f"Different candidate prefix in {case}/{i}/{name}")
        results[name] = result
    if interleaved.input_hash(inputs) != identity:
        raise ValueError("Planner or probe mutated the frozen input")
    row = dict(case=case, release=i, phase=phase, registered=registered, input_sha256=identity,
               decision_sha256=full_digest, horizon=full.horizon, objective=full.objective,
               queue_scalars=full.commands.size, **results)
    if results["new"]["proposal_skips"] or (registered and results["previous"]["proposals"]):
        row["canonical_candidate_scores"] = [[c.horizon,c.objective] for c in full.candidates]
        row["dt_s"], row["time_price"] = inputs["dt"], qp.TIME_PRICE
    return row, full.commands[0]


def summarize(rows):
    out = dict(inputs=len(rows), queue_scalars=sum(r["queue_scalars"] for r in rows))
    for name in ("previous","new"):
        group = [r[name] for r in rows]
        out[name] = dict(candidate_solves=sum(r["solved"] for r in group),
                         paid_proposals=sum(len(r["proposals"]) for r in group),
                         proposal_skips=sum(r["proposal_skips"] for r in group),
                         completed_grid_after_proposal=sum(bool(r["proposals"]) and r["stop_before"] is None for r in group),
                         early_stops=sum(r["stop_before"] is not None for r in group))
    out["changed_candidate_counts"] = sum(r["new"]["solved"] != r["previous"]["solved"] for r in rows)
    return out


def collect(folder):
    environment = resources()
    original, locked = frozen.registered_inputs()
    rows = [compare("nominal", i, "motion" if r["time_s"] < 6 else "hold", inputs_from(r), i in locked)[0]
            for i,r in enumerate(original)]
    stride = round(CONTROL_DT / PHYSICS_DT)
    for case in development.CASES:
        plant = development.DevelopmentPlant(case)
        for i in range(round(EPISODE_DURATION / CONTROL_DT)):
            phase = "motion" if i*CONTROL_DT < plant.duration else "hold"
            obs = freeze_input(plant,i*stride,stride)
            record, commands = compare(case["id"],i,phase,obs)
            rows.append(record)
            for _ in range(stride):
                plant.step(commands)

    cases = ["nominal", *(c["id"] for c in development.CASES)]
    summaries = {c:{p:summarize([r for r in rows if r["case"] == c and r["phase"] == p])
                    for p in ("motion","hold")} for c in cases}
    targeted = [r for r in rows if r["registered"]]
    report = dict(cases=summaries, registered=summarize(targeted),
                  registered_old_paid=[r for r in targeted if r["previous"]["proposals"]],
                  development_skips=[r for r in rows if r["case"] != "nominal" and r["new"]["proposal_skips"]],
                  total_inputs=len(rows), queue_scalars=sum(r["queue_scalars"] for r in rows))
    modules = [Path(m.__file__) for m in (planner,previous,frontend,second,qp,screening,development)]
    sources = {str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),*modules,frontend.SOURCE,second.SOURCE)}
    write_lines(folder/"calls.jsonl.gz",rows)
    save_json(folder/"summary.json",report)
    save_json(folder/"protocol.json",dict(environment=environment, sources=sources,
              frozen_archive_sha256=digest(frozen.ARCHIVE), development=development.CASES,
              numeric_platform="Bitwise comparisons use the local canonical solver for each recorded input.",
              method="Untimed. Instrument canonical QP and SciPy dual proposal entry points. "
                     "The four perturbation traces execute the independently scanned first command each replan."))
    save_json(folder/"sha256.json",{f:digest(folder/f) for f in ("calls.jsonl.gz","summary.json","protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp)/"audit"
        work.mkdir()
        collect(work)
        work.rename(args.out)

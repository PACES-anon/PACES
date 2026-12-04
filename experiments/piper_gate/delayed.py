"""Measured-delay PiPER transfer with six balanced full, PACES and gated PACES orders."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.piper_screening.benchmark_env import check_queue, resources
from experiments.piper_screening.frozen import inputs_from
from experiments.piper_transfer import delayed as loop
from experiments.piper_transfer import planner, screening
from experiments.piper_transfer.audit import OBJECTIVE_ATOL, TORQUE_ATOL, compare
from experiments.piper_transfer.run import ROOT, digest, protocol, save_json


METHODS = ("full", "paces", "gated")
ORDERS = (("full", "paces", "gated"), ("paces", "gated", "full"), ("gated", "full", "paces"),
          ("gated", "paces", "full"), ("paces", "full", "gated"), ("full", "gated", "paces"))
MOVE_TICKS = round(6 / loop.PHYSICS_DT)
SOURCES = ("experiments/piper_gate/delayed.py", "experiments/piper_screening/gated.py",
           "experiments/piper_screening/benchmark_env.py", "experiments/piper_transfer/screening.py",
           "experiments/piper_transfer/delayed.py")


def schedule():
    entries = []
    for r in range(len(ORDERS)):
        budgets = loop.BUDGETS_MS if r % 2 == 0 else tuple(reversed(loop.BUDGETS_MS))
        for budget in budgets:
            order_index = r if budget == loop.BUDGETS_MS[0] else (r + 3) % len(ORDERS)
            for method in ORDERS[order_index]:
                entries.append(dict(round=r+1, budget_ms=budget, method=method,
                                    directory=f"r{r+1:02d}-{budget}-{method}"))
    return entries


def solve_method(method, inputs, solve_gated):
    if method == "gated":
        return solve_gated(inputs)
    return screening.solve(method, inputs)


def measure_episode(entry, solve_gated):
    diagnostics = []

    def solve(method, inputs, *, fixed_horizon):
        # Same bookkeeping within all three clocks; serialization is after the episode.
        diagnostics.append(None)
        plan, details = solve_method(method, inputs, solve_gated)
        diagnostics[-1] = details
        return plan, details

    records, physics, summary = loop.episode(entry["method"], entry["budget_ms"], None, solve, check_queue)
    launched = (r for r in records if r["status"] != "busy")
    for r, details in zip(launched, diagnostics, strict=True):
        if details is not None:
            r["screening"] = {k: v for k, v in details.items() if k not in ("solved", "stop_before", "certificate_ns")}
    return records, physics, summary


def phase_result(releases):
    solved = [r for r in releases if r["status"] != "busy"]
    counts = Counter(r["status"] for r in releases)
    # A numerical failure stays in the timing population as in the reference controller.
    latency = loop.percentiles([r["latency_ns"] / 1e6 for r in solved])
    certificate = loop.percentiles([r["certificate_ns"] / 1e6 for r in solved])
    result = dict(scheduled=len(releases), launched=len(solved),
                  statuses={k: counts[k] for k in loop.STATUSES}, latency_ms=latency,
                  effective_delivery=counts["installed"]/len(releases), certificate_ms=certificate,
                  candidates=sum(r["candidate_solves"] for r in solved),
                  early_stops=sum(r["stop_before"] is not None for r in solved),
                  first_candidate_returns=sum(r["candidate_solves"] == 1 for r in solved))
    gate_times = [r["screening"]["gate_ns"]/1e3 for r in solved if "gate_ns" in r.get("screening", {})]
    if gate_times:
        result["gate_us"] = loop.percentiles(gate_times)
        result["gate_open"] = sum(bool(r["screening"].get("gate_open")) for r in solved if r.get("screening"))
    return result


def phases(releases):
    return {"moving": phase_result([r for r in releases if r["tick"] < MOVE_TICKS]),
            "hold": phase_result([r for r in releases if r["tick"] >= MOVE_TICKS]),
            "all": phase_result(releases)}


def group_summary(folder, entries):
    output = []
    for budget_ms in loop.BUDGETS_MS:
        for method in METHODS:
            rows = [entry for entry in entries if entry["budget_ms"] == budget_ms and entry["method"] == method]
            episodes = []
            requests = []
            round_results = []
            for entry in rows:
                path = folder/entry["directory"]
                episodes.append(json.loads((path/"summary.json").read_text()))
                log = loop.load_log(path)
                requests.extend(log)
                round_results.append(dict(round=entry["round"], **phases(log)))
            def median(field):
                values = [e[field] for e in episodes if e[field] is not None]
                return float(np.median(values)) if values else None
            output.append(dict(method=method, budget_ms=budget_ms, episodes=len(episodes),
                successes=sum(e["success"] for e in episodes), phases=phases(requests),
                first_installed_ms=[e["first_installed_ms"] for e in episodes],
                first_return_ms=[e["first_completion_ms"] for e in episodes],
                confirmed_settle_s_median=median("settle_confirmed_s"), execution_cost_median=median("execution_cost"),
                final_goal_error_m_median=median("final_goal_error_m"),
                any_violation_ticks=sum(e["any_violation_ticks"] for e in episodes),
                violation_ticks={k: sum(e["violation_ticks"][k] for e in episodes) for k in loop.FLAGS},
                round_phases=round_results))
    return output


def measure(folder, cpu):
    from experiments.piper_screening.gated import solve as solve_gated
    env = resources(cpu)
    entries = schedule()
    meta = protocol()
    meta["source_sha256"].update({p:digest(ROOT/p) for p in SOURCES})
    meta.update(protocol_version=3, selection="canonical full scan, original PACES and gated PACES",
                delivery="Measured observation through queue validation/copy; available at the next 2 ms actuator tick. "
                         "Keep original release-relative row indexing. Drop busy releases; hold bias without live rows.",
                phase_definition="Motion if observation tick < 3000 (6 s); hold otherwise. Timing assigned to observation.",
                inference_unit="Six repetitions on one nominal trajectory per method and budget, all six method permutations.",
                measurement="One warm-up per method before measurement. All methods run single-threaded with ordinary GC.",
                environment=env, schedule=entries)
    save_json(folder/"protocol.json", meta)
    plant = loop.Plant()
    frozen = loop.freeze_input(plant, 0, loop.STRIDE)
    for method in METHODS:
        plan, _ = solve_method(method, frozen, solve_gated)
        check_queue(plan, frozen)
    for entry in entries:
        rec, physics, stats = measure_episode(entry, solve_gated)
        loop.store_episode(folder/entry["directory"], rec, physics, stats)
        phase = phases(rec)
        print(f"{entry['directory']}  motion P95 {phase['moving']['latency_ms']['p95']:.3f} ms, "
              f"hold P95 {phase['hold']['latency_ms']['p95']:.3f} ms", flush=True)
        del rec, physics
    save_json(folder/"environment_end.json", resources(cpu))
    save_json(folder/"summary.json", group_summary(folder, entries))
    names = ["protocol.json", "environment_end.json", "summary.json",
             *(e["directory"]+"/sha256.json" for e in entries)]
    save_json(folder/"sha256.json", {name:digest(folder/name) for name in names})


def audit_gated(folder, entry, require_bitwise):
    log = loop.load_log(folder/entry["directory"])
    solved = exact = torques = original_work = gated_work = 0
    score_error = command_error = 0.
    hold_requests = hold_equal = hold_old = hold_new = 0
    for record in log:
        if record["status"] == "busy":
            continue
        inputs = inputs_from(record)
        full = planner.scan(**inputs)
        check_queue(full, inputs)
        if record["error"] is not None or record["horizon"] != full.horizon:
            raise ValueError(f"Mismatched horizon at {entry['directory']}, tick {record['tick']}")
        archived = np.asarray(record["commands"], dtype="<f8")
        sq = compare("complete gated torque queue", full.commands, archived, atol=TORQUE_ATOL)
        sc = compare("gated objective", full.objective, record["objective"], atol=OBJECTIVE_ATOL)
        bitwise = (np.asarray(full.commands, dtype="<f8").tobytes() == archived.tobytes()
                   and np.asarray(full.objective, dtype="<f8").tobytes() == np.asarray(record["objective"], dtype="<f8").tobytes())
        if require_bitwise and not bitwise:
            raise ValueError(f"Non-bitwise gated return at {entry['directory']}, tick {record['tick']}")
        solved += 1
        exact += int(bitwise)
        torques += full.commands.size
        original_work += len(full.candidates)
        gated_work += record["candidate_solves"]
        score_error, command_error = max(score_error, sc), max(command_error, sq)
        if record["tick"] >= MOVE_TICKS:
            original, details = screening.solve("paces", inputs)
            hold_requests += 1
            hold_old += len(original.candidates)
            hold_new += record["candidate_solves"]
            hold_equal += int(len(original.candidates) == record["candidate_solves"]
                              and details["stop_before"] == record["stop_before"])
    return dict(hold_requests=hold_requests, hold_matching_solved_and_stop=hold_equal,
                hold_original_paces_candidates=hold_old, hold_gated_candidates=hold_new, directory=entry["directory"], solved=solved, bitwise=exact, torques=torques,
                full_candidates=original_work, gated_candidates=gated_work,
                max_objective_error=score_error, max_torque_error_nm=command_error)


def verify(folder, require_bitwise):
    loop.check_hashes(folder)
    entries = json.loads((folder/"protocol.json").read_text())["schedule"]
    if entries != schedule():
        raise ValueError("Archive schedule differs from the balanced design")
    audited = []
    for entry in entries:
        loop.verify_episode(folder/entry["directory"], entry)
        if entry["method"] == "gated":
            audited.append(audit_gated(folder, entry, require_bitwise))
    summary = group_summary(folder, entries)
    loop.compare_summary(json.loads((folder/"summary.json").read_text()), summary, "campaign")
    keys = ("solved", "bitwise", "torques", "full_candidates", "gated_candidates",
            "hold_requests", "hold_matching_solved_and_stop", "hold_original_paces_candidates", "hold_gated_candidates")
    return dict(manifest_sha256=digest(folder/"sha256.json"), episodes=len(entries),
                physics_steps=len(entries)*loop.TICKS,
                gated_decision_audit={k:sum(r[k] for r in audited) for k in keys} |
                    dict(max_objective_error=max(r["max_objective_error"] for r in audited),
                         max_torque_error_nm=max(r["max_torque_error_nm"] for r in audited)),
                gated_episodes=audited)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    run = commands.add_parser("run")
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--cpu", type=int)
    replay = commands.add_parser("verify")
    replay.add_argument("--data", required=True, type=Path)
    replay.add_argument("--out", type=Path, help="optional verification JSON")
    replay.add_argument("--require-bitwise", action="store_true", help="require exact full-scan identity on the benchmark host")
    args = parser.parse_args()
    if args.command == "verify":
        report = verify(args.data, args.require_bitwise)
        if args.out is not None:
            save_json(args.out, report)
        print(json.dumps(report, indent=2))
        return
    path = args.out.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        parser.error("Choose a new output directory")
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp)/"campaign"
        stage.mkdir()
        measure(stage, args.cpu)
        stage.rename(path)


if __name__ == "__main__":
    main()

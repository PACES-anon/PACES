"""Count paid proposals on the registered, exact-input, previously opened live subgroup."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.piper_gate import interleaved
from experiments.piper_no_gain import closed_loop as matching
from experiments.piper_screening.frozen import fingerprint, inputs_from
from experiments.piper_transfer import delayed, planner as qp, screening
from experiments.piper_transfer.run import ROOT, digest, save_json
from . import closed_loop, mechanism


def identity(row):
    return fingerprint(row["horizon"],row["objective"],row["commands"])


def select(folder, meta, subgroups):
    by_round = defaultdict(dict)
    for entry in meta["schedule"]:
        by_round[entry["budget_ms"],entry["round"]][entry["method"]] = entry["directory"]
    labels = subgroups["original_ungated_solves_by_input_sha256"]
    rounds = {b["budget_ms"]:b["previous_unproductive_open"]["matched_per_round"] for b in subgroups["budgets"]}
    expected, representative, frequency = {}, {}, defaultdict(Counter)
    for (budget,round_id), dirs in sorted(by_round.items()):
        logs = {}
        for method,directory in dirs.items():
            delayed.check_hashes(folder/directory)
            logs[method] = matching.motion_log(folder/directory)
        n = 0
        for tick,new in logs["optimized"].items():
            key = new["input_sha256"]
            if labels[key] != matching.HORIZON_COUNT or any(
                    tick not in log or log[tick]["input_sha256"] != key for log in logs.values()):
                continue
            old = logs["gated"][tick]
            if not old["screening"]["gate_open"] or old["candidate_solves"] != matching.HORIZON_COUNT:
                continue
            result = identity(new)
            if any(identity(log[tick]) != result for log in logs.values()):
                raise ValueError("Measured planners returned different H/J/U on a matched input")
            values = (result,old["candidate_solves"],new["candidate_solves"],
                      new["screening"]["dual_proposals"],new["screening"]["proposal_skips"])
            if expected.setdefault(key,values) != values:
                raise ValueError("Different decisions or counts across repeated identical inputs")
            representative.setdefault(key,(dirs["optimized"],tick))
            frequency[budget][key] += 1
            n += 1
        if n != rounds[budget][round_id-1]:
            raise ValueError("Membership differs from the registered closed-loop report")
    return expected, representative, frequency


def audit(folder):
    delayed.check_hashes(folder)
    meta = json.loads((folder/"protocol.json").read_text())
    groups = json.loads((folder/"subgroups.json").read_text())
    if (meta["method_entry_points"] != closed_loop.ENTRIES or meta["registration_sha256"] != digest(closed_loop.DESIGN)
            or any(digest(ROOT/name) != h for name,h in meta["source_sha256"].items())
            or meta["certificate_build"] != closed_loop.second.require_native()
            or meta["frontend_build"] != closed_loop.frontend.require_native()):
        raise ValueError("Use the producer's certified backend and recorded planner sources")
    expected, reps, frequency = select(folder,meta,groups)
    selected = defaultdict(dict)
    for key,(directory,tick) in reps.items():
        selected[directory][tick] = key
    per_input = {}
    for directory,ticks in selected.items():
        with TemporaryDirectory() as tmp:
            episode = Path(tmp)/"episode"
            interleaved.expand(folder/directory,episode)
            for row in delayed.load_log(episode):
                tick = row["tick"]
                if tick not in ticks:
                    continue
                key = ticks[tick]
                x = inputs_from(row)
                if interleaved.input_hash(x) != key:
                    raise ValueError("Representative reconstruction differs from measured input")
                result,old_qps,new_qps,paid,skips = expected[key]
                full = qp.scan(**x)
                ungated,_ = screening.solve("paces",x)
                old,previous = mechanism.counted(mechanism.previous.solve,x)
                new,current = mechanism.counted(mechanism.planner.solve,x)
                if (any(fingerprint(p.horizon,p.objective,p.commands) != result for p in (full,ungated,old,new))
                        or len(ungated.candidates) != matching.HORIZON_COUNT or previous["solved"] != old_qps
                        or current["solved"] != new_qps or len(current["proposals"]) != paid
                        or current["proposal_skips"] != skips):
                    raise ValueError("Actual count, no-gain classification or complete queue disagrees with replay")
                per_input[key] = dict(directory=directory, tick=tick, solved_horizon=full.horizon,
                        decision_sha256=result, previous_paid=len(previous["proposals"]), new_paid=paid,
                        new_skips=skips, previous_call_sites=previous["proposals"], new_call_sites=current["proposals"])
    if per_input.keys() != expected.keys():
        raise ValueError("Missing distinct live input")
    totals = {}
    for b in groups["budgets"]:
        budget = b["budget_ms"]
        visits = frequency[budget]
        totals[budget] = dict(selected_releases=sum(visits.values()), distinct_inputs=len(visits),
                previous_paid_calls=sum(n*per_input[h]["previous_paid"] for h,n in visits.items()),
                new_paid_calls=sum(n*per_input[h]["new_paid"] for h,n in visits.items()),
                new_prefix_deferrals=sum(n*per_input[h]["new_skips"] for h,n in visits.items()),
                visits_by_input=visits)
    return dict(manifest_sha256=digest(folder/"sha256.json"), distinct_inputs=len(per_input), budgets=totals,
                sources={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),Path(mechanism.__file__))},
                audited_inputs=per_input)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save_json(args.out,audit(args.data))

"""Read archived candidate scores; do not run solvers, simulations or remote jobs.

The oracle is a canonical numerical score oracle on fixed recorded inputs.
It is not an oracle for the closed-loop cost after changing horizon policies.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
HOVER = Path("experiments/gc_lifetime_confirmation/rental/audit")
SCOUT = Path("experiments/task_value_measured/data")
HOVER_SELECTION = Path("experiments/fixed_nmpc/data/selection.json")
SCOUT_SELECTION = Path("experiments/task_value/data/guard_selection/selection.json")
RANKING = "verified_feasible_cost_upper_then_earliest_horizon"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def valid_queue(queue, horizon, width):
    return (len(queue) == horizon and all(len(u) == width and all(
        type(v) in (int, float) and math.isfinite(v) for v in u) for u in queue))


class Sources:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def add(self, relative, expected=None):
        relative = Path(relative)
        actual = file_hash(self.root / relative)
        if expected is not None:
            require(actual == expected, f"Source checksum differs: {relative}")
        self.hashes[str(relative)] = actual
        return self.root / relative

    def read(self, relative, expected=None):
        return json.loads(self.add(relative, expected).read_text())


def request_record(*, stream, episode, start, disturbance, cycle, input_hash,
                   curve, fixed, full, paces, queue, fixed_queue_hash="",
                   post_refinement_J="", score_field):
    require(all(type(v) in (int, float) and math.isfinite(v) for v in curve.values()),
            "Nonfinite canonical candidate score")
    winner = min(curve, key=lambda n: (curve[n], n))
    require(full == paces == winner and fixed in curve, "Canonical winner or fixed domain differs")
    return dict(stream=stream, episode=episode, start=start, disturbance=disturbance,
                cycle=cycle, input_sha256=input_hash, score_field=score_field,
                canonical_horizon=winner, paces_horizon=paces, fixed_horizon=fixed,
                oracle_score=curve[winner], paces_score=curve[paces], fixed_score=curve[fixed],
                paces_minus_request_oracle=curve[paces]-curve[winner],
                fixed_minus_request_oracle=curve[fixed]-curve[winner],
                candidate_count=len(curve), candidate_scores_sha256=value_hash(curve),
                complete_full_paces_queue_sha256=value_hash(queue),
                complete_fixed_reference_queue_sha256=fixed_queue_hash,
                post_refinement_J_not_oracle_score=post_refinement_J, curve=curve)


def hover_records(sources):
    summary = sources.read(HOVER/"summary.json")
    completion = sources.read(HOVER/"completion.json")
    require(completion["summary_sha256"] == sources.hashes[str(HOVER/"summary.json")]
            and completion["verified"] and completion["protocol_complete"]
            and summary["verified"] and summary["protocol_complete"]
            and all(summary["checks"].values()), "Hover audit was not verified")
    registration = sources.read(HOVER/"registration.json", summary["registration_sha256"])
    inputs = sources.read(HOVER/"inputs.json", registration["inputs_sha256"])
    selection = sources.read(HOVER_SELECTION)
    fixed = selection["selected"]["nmpc_sqp"]
    require(fixed == 30 and len(inputs) == 144 and registration["passes"] == 6,
            "Unexpected hover registered population or development choice")
    records, signatures = [], {}
    comparisons = 0
    for pass_id in range(6):
        relative = HOVER/f"pairs-{pass_id:03d}.jsonl.gz"
        path = sources.add(relative, summary["raw_files"][relative.name])
        seen = set()
        with gzip.open(path, "rt") as stream:
            for line in stream:
                pair = json.loads(line)
                index = pair["fixture"]
                require(pair["pass"] == pass_id and index not in seen, "Repeated hover fixture")
                seen.add(index)
                source = inputs[index]
                require(pair["input_sha256"] == source["input_sha256"], "Hover input changed")
                full = pair["outputs"]["full"]
                require(len(full["search_trace"]) == 1, "Oracle expects one affine search per request")
                trace = full["search_trace"][0]
                solved = trace["solved"]
                candidates = {c["N"]: c for c in solved}
                require(len(solved) == len(candidates) == 7
                        and sorted(candidates) == list(range(30, 61, 5))
                        and trace["ranking"] == RANKING, "Incomplete hover candidate curve")
                curve = {n:c["verified_cost_upper"] for n,c in candidates.items()}
                for n, candidate in candidates.items():
                    require(math.isfinite(candidate["J"])
                            and candidate["verified_cost_lower"] <= candidate["verified_cost_upper"]
                            and valid_queue(candidate["raw_controls"], n, 4)
                            and valid_queue(candidate["controls"], n, 4), "Invalid hover candidate evidence")
                winner = min(curve, key=lambda n: (curve[n], n))
                require(winner == full["T"] == source["source_plan"]["T"]
                        and full["verified_local_QP_upper"] == trace["selected_upper_score"] == curve[winner]
                        and full["local_QP_J"] == candidates[winner]["J"], "Hover score fields disagree")
                for arm in ("full", "previous_paces", "paces"):
                    out = pair["outputs"][arm]
                    require(out["independent_queue_check"] and out["numerical_reference"] == RANKING
                            and all(out[k] == full[k] for k in ("T", "J", "raw_controls", "queue")),
                            "Complete hover return differs")
                    require(valid_queue(out["queue"], out["T"], 4), "Invalid returned hover queue")
                    require(len(out["search_trace"]) == 1
                            and out["search_trace"][0]["selected_upper_score"] == curve[winner],
                            "PACES canonical upper score differs")
                    for candidate in out["search_trace"][0]["solved"]:
                        require(candidate == candidates[candidate["N"]], "Visited hover candidate differs")
                signature = value_hash(dict(candidates=solved, T=full["T"], J=full["J"],
                                            raw_controls=full["raw_controls"], queue=full["queue"]))
                if pass_id:
                    require(signature == signatures[index], "Repeated candidate curves or complete output changed")
                else:
                    signatures[index] = signature
                    records.append(request_record(
                        stream="hover/paces_immediate/sample_0_7_19", episode=source["case_id"], start=source["start_id"],
                        disturbance=source["condition"], cycle=source["cycle"], input_hash=source["input_sha256"],
                        curve=curve, fixed=fixed, full=full["T"], paces=pair["outputs"]["paces"]["T"],
                        queue=full["queue"], post_refinement_J=full["J"],
                        score_field="verified_cost_upper (affine QP; before selected SQP refinement)"))
                comparisons += 1
        require(seen == set(range(144)), "Incomplete hover pass")
    require(comparisons == summary["comparison_groups"] == 864, "Hover repeat count differs")
    return records, dict(registered_records=144, unique_input_hashes=len({r["input_sha256"] for r in records}),
                         repeated_matches_checked=864, replay_passes=6, records_used_per_fixture=1,
                         candidate_horizons=list(range(30,61,5)), fixed_horizon=fixed,
                         sampled_release_cycles=[0,7,19], episodes=48, physical_starts=24,
                         source_input_flow=registration["provenance"]["sampling_rule"]["source"],
                         arrival_price_per_step=registration["provenance"]["config"]["arrival_price"])


def scout_records(sources):
    summary = sources.read(SCOUT/"summary.json")
    verification = summary["verification"]
    protocol = sources.read(SCOUT/"raw/protocol.json", verification["protocol_sha256"])
    lineage = sources.read(SCOUT/"proof/lineage.json")
    require(all(lineage[k] == verification[k] for k in lineage), "Scout proof lineage changed")
    selection = sources.read(SCOUT_SELECTION, verification["selection_sha256"])
    design = sources.read(Path("experiments/scout_fixed_mpc/inputs.json"), verification["design_sha256"])
    model = sources.read(Path("experiments/scout_fixed_mpc/registration.json"))
    cases = {c["case_id"]:c for c in design["cases"] if c["split"] == "test"}
    require(len(cases) == 48 and summary["fixed_horizon"] == selection["selected_horizon"] == 10,
            "Unexpected Scout fixed choice or held-out population")
    raw = sources.add(SCOUT/"raw/episodes.jsonl.gz", verification["raw_sha256"])
    require(protocol["archive_sha256"] == verification["raw_sha256"]
            and protocol["episodes"] == verification["physics_episodes"] == 576,
            "Scout raw archive identity differs")
    expected = {f"{i:04d}.json.gz" for i in range(576)}
    require(set(verification["checkpoints_sha256"]) == expected
            and {p.name for p in (sources.root/SCOUT/"proof/episodes").glob("*.json.gz")} == expected,
            "Scout proof census differs")
    records, seen_episodes, skipped, episode_metadata = [], set(), Counter(), []
    with gzip.open(raw, "rt") as stream:
        for index, line in enumerate(stream):
            episode = json.loads(line)
            require(index < 576 and episode["completed"] and episode["split"] == "test"
                    and episode["scheduled_releases"] == len(episode["plans"]) == 40,
                    "Incomplete Scout recorded episode")
            name = f"{index:04d}.json.gz"
            proof_path = sources.add(SCOUT/"proof/episodes"/name, verification["checkpoints_sha256"][name])
            with gzip.open(proof_path, "rt") as proof_stream:
                proof = json.load(proof_stream)
            physics = proof["physics"]
            key = {k:episode[k] for k in physics["key"]}
            require(key == physics["key"] and physics["index"] == index
                    and physics["passed"] and physics["episode_sha256"] == value_hash(episode)
                    and physics["replay_sha256"] == physics["expected_replay_sha256"]
                    and physics["physics_trace_sha256"] == episode["physics_trace_sha256"]
                    and physics["applied_trace_sha256"] == episode["applied_trace_sha256"],
                    "Scout physical proof does not bind the recorded episode")
            stream_name = f"scout/{episode['method']}/{episode['order']}/{episode['budget_ms']}ms"
            identity = stream_name, episode["case_id"]
            require(identity not in seen_episodes and episode["case_id"] in cases,
                    "Repeated or non-held-out Scout episode")
            seen_episodes.add(identity)
            by_cycle = {q["cycle"]:q for q in proof["requests"]}
            skipped_by_cycle = {s["key"]["cycle"]:s for s in proof["skipped"]}
            require(len(by_cycle) == len(proof["requests"]) and len(skipped_by_cycle) == len(proof["skipped"])
                    and set(by_cycle).isdisjoint(skipped_by_cycle)
                    and set(by_cycle)|set(skipped_by_cycle) == set(range(40)), "Scout request coverage differs")
            for cycle, plan in enumerate(episode["plans"]):
                require(plan["cycle"] == cycle and plan["release_ns"] == cycle*200_000_000,
                        "Scout release clock differs")
                if cycle in skipped_by_cycle:
                    require(plan["status"] == skipped_by_cycle[cycle]["status"] == "busy"
                            and "requested_x0" not in plan, "Unexpected unscored Scout release")
                    skipped[stream_name] += 1
                    continue
                q = by_cycle[cycle]
                require(all(q[k] == v for k,v in key.items()) and q["passed"]
                        and q["status"] == "matched_plans" and all(q["checks"].values())
                        and q["archive_return_equal"] and q["x0"] == plan["requested_x0"]
                        and q["model_key"] == model["model_key"] and q["fixed_horizon"] == 10,
                        "Scout numerical input or verification differs")
                curve = {int(n):v for n,v in q["full_candidate_costs"].items()}
                require(sorted(curve) == list(range(3,61)), "Incomplete Scout exhaustive score curve")
                winner = min(curve, key=lambda n:(curve[n],n))
                require(q["full"]["T"] == winner and q["full"]["J"] == curve[winner]
                        and q["fixed"]["T"] == 10 and q["fixed"]["J"] == curve[10],
                        "Scout winner/fixed score differs")
                for a,b in (("full","paces"),("fixed","fixed_reference")):
                    require(all(q[a][k] == q[b][k] for k in ("T","J","queue"))
                            and valid_queue(q[a]["queue"],q[a]["T"],2), "Complete Scout queue differs")
                require(all(q[episode["method"]][k] == plan[k] for k in ("T","J","queue")),
                        "Scout source-flow return differs from recorded method")
                records.append(request_record(
                    stream=stream_name, episode=episode["case_id"], start=episode["case_id"],
                    disturbance="none", cycle=cycle,
                    input_hash=value_hash(dict(model_key=q["model_key"],x0=q["x0"])),
                    curve=curve, fixed=10, full=q["full"]["T"],paces=q["paces"]["T"],queue=q["full"]["queue"],
                    fixed_queue_hash=value_hash(q["fixed"]["queue"]),
                    score_field="full_candidate_costs / J (guarded recovered candidate score)"))
            episode_metadata.append(dict(stream=stream_name,episode=episode["case_id"],
                                         scored_requests=len(by_cycle),unscored_busy=len(skipped_by_cycle)))
    require(len(seen_episodes) == 576 and len(records) == verification["audited_requests"] == 22892
            and sum(skipped.values()) == verification["busy_releases"] == 148,
            "Scout final request denominator differs")
    require(set(s for s,_ in seen_episodes) == {
        f"scout/{m}/{o}/{b}ms" for m in ("full","paces","fixed")
        for o in ("primary","reverse") for b in (50,100)}, "Scout source flow domain differs")
    return records, dict(episodes=576,unique_starts=48,scored_requests=22892,
                         unscored_busy_releases=148,busy_by_stream=dict(sorted(skipped.items())),
                         candidate_horizons=list(range(3,61)),fixed_horizon=10,
                         episode_census=episode_metadata)


def aggregate(records):
    by_episode = defaultdict(list)
    for row in records:
        by_episode[row["stream"],row["episode"]].append(row)
    episode_rows, candidate_rows = [], []
    for (stream, episode), rows in sorted(by_episode.items()):
        domain = sorted(rows[0]["curve"])
        require(all(sorted(r["curve"]) == domain for r in rows), "Candidate domain changed within flow")
        totals = {n:math.fsum(r["curve"][n] for r in rows) for n in domain}
        static = min(totals,key=lambda n:(totals[n],n))
        dynamic_score = math.fsum(r["oracle_score"] for r in rows)
        paces_score = math.fsum(r["paces_score"] for r in rows)
        fixed = rows[0]["fixed_horizon"]
        require(dynamic_score == paces_score and dynamic_score <= totals[static] <= totals[fixed],
                "Static/dynamic oracle nesting violated")
        episode_rows.append(dict(stream=stream,episode=episode,requests=len(rows),
                                 hindsight_single_horizon=static,development_fixed_horizon=fixed,
                                 request_oracle_score=dynamic_score,hindsight_single_score=totals[static],
                                 development_fixed_score=totals[fixed],paces_score=paces_score))
        candidate_rows.extend(dict(stream=stream,episode=episode,horizon=n,requests=len(rows),
                                   cumulative_candidate_score=totals[n]) for n in domain)
    groups = []
    for stream in sorted({r["stream"] for r in records}):
        rows = [r for r in episode_rows if r["stream"]==stream]
        out = dict(stream=stream,episodes=len(rows),requests=sum(r["requests"] for r in rows),
                   development_fixed_horizon=rows[0]["development_fixed_horizon"],
                   hindsight_horizon_counts=dict(sorted(Counter(r["hindsight_single_horizon"] for r in rows).items())))
        for name in ("request_oracle_score","hindsight_single_score","development_fixed_score","paces_score"):
            out[name] = math.fsum(r[name] for r in rows)
        dynamic, static, fixed, paces = (out[k] for k in (
            "request_oracle_score","hindsight_single_score","development_fixed_score","paces_score"))
        require(dynamic > 0 and static > 0, "Nonpositive percentage denominator")
        for name,a,b in (("fixed_minus_request_oracle",fixed,dynamic),
                         ("static_minus_request_oracle",static,dynamic),
                         ("fixed_minus_static",fixed,static),
                         ("paces_minus_request_oracle",paces,dynamic),
                         ("paces_minus_static",paces,static)):
            out[name] = a-b
            out[name+"_percent"] = 100*(a-b)/b
        groups.append(out)
    return groups, episode_rows, candidate_rows


def csv_text(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out,fieldnames=fields,lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def latex(groups):
    chosen = [r for r in groups if r["stream"].startswith(("hover/","scout/full/"))]
    chosen.sort(key=lambda r: (0, "", 0) if r["stream"].startswith("hover/") else
                (1, r["stream"].split("/")[2], int(r["stream"].split("/")[3][:-2])))
    lines = [r"% Generated by experiments/paper_followup_20261122/oracle.py; score diagnostics only.",
             r"\begin{table}[ht]\centering\footnotesize",
             r"\caption{Canonical planning-score gaps on fixed recorded inputs.}",
             r"\label{tab:canonical-oracle-gap}",r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
             r"Recorded stream & Requests & Fixed--dyn. & Fixed--static & PACES--dyn. & PACES--static\\",
             r" & & (\%) & (\%) & (\%) & (\%)\\\midrule"]
    for row in chosen:
        label = "Hover, 3 releases" if row["stream"].startswith("hover/") else (
            "Scout, " + row["stream"].split("/")[2][0].upper() + "/" + row["stream"].split("/")[3])
        fields = [label,str(row["requests"])] + [f"{row[k]:+.3f}" for k in (
            "fixed_minus_request_oracle_percent","fixed_minus_static_percent",
            "paces_minus_request_oracle_percent","paces_minus_static_percent")]
        lines.append(" & ".join(fields)+r"\\")
    lines += [r"\bottomrule\end{tabular}",r"\par\vspace{3pt}\begin{minipage}{.98\linewidth}\scriptsize",
              r"Scout rows use only the input stream generated by Full. These are not counterfactual closed-loop execution costs.",
              r"Dyn.: sum of per-request minimum canonical scores. Static: sum of each episode's best single horizon in hindsight on that same input sequence. Fixed: development-selected $N=30$ (hover) or $N=10$ (Scout), scored on those inputs. Each percentage is $100(C_A-C_B)/C_B$, using the indicated comparator. Negative PACES--static values quantify per-request adaptation relative to one fixed horizon per episode. Hover uses 144 registered records (120 unique input hashes), validated across six replay passes and counted once, at cycles 0, 7 and 19 of 48 start--disturbance cases. Scout P/R denotes primary/reverse measurement order; busy releases have no numerical input and are counted separately, not assigned zero score. Summaries describe these recorded input streams; independent-start and run-level uncertainty remain unmeasured.",
              r"\end{minipage}\end{table}"]
    return "\n".join(lines)+"\n"


def extract(root):
    sources = Sources(root)
    hover, hover_meta = hover_records(sources)
    scout, scout_meta = scout_records(sources)
    records = sorted(hover+scout,key=lambda r:(r["stream"],r["episode"],r["cycle"]))
    groups, episodes, candidates = aggregate(records)
    scout_task_coverage = {}
    for name in ("development", "validation"):
        path = sources.add(SCOUT_SELECTION.parent/f"{name}.jsonl.gz")
        with gzip.open(path,"rt") as stream:
            task_rows = [json.loads(line) for line in stream]
        by_case = defaultdict(set)
        for row in task_rows:
            by_case[row["case_id"]].add(row["horizon"])
        scout_task_coverage[name] = dict(episodes=len(task_rows),starts=len(by_case),
                                       horizons=sorted({n for ns in by_case.values() for n in ns}),
                                       horizons_per_start=sorted({len(ns) for ns in by_case.values()}))
    require(scout_task_coverage["development"]["horizons_per_start"] == [58]
            and scout_task_coverage["validation"]["horizons"] == [10,12]
            and scout_task_coverage["validation"]["starts"] == 48, "Scout task-grid coverage changed")
    report = dict(schema="paces-canonical-score-oracle-v1",scope="Existing-log analysis only; no solver or simulator invoked.",
                  definitions={
                      "q_i(T)":"The recorded canonical candidate score on a fixed numerical input. Hover: verified_cost_upper of the affine QP before selected-horizon SQP. Scout: guarded recovered numerical candidate J, not an outward-interval certificate or exact J*.",
                      "request_oracle":"D=sum_i min_T q_i(T), with earliest-horizon ties, within each fixed recorded source stream.",
                      "hindsight_single":"S=sum_e min_T sum_{i in episode e} q_i(T); chooses one horizon per recorded episode, after observing its frozen input sequence.",
                      "development_fixed":"F=sum_i q_i(N_dev), N_dev=30 hover or 10 Scout. This rescores that horizon on the recorded flow; it is not the actual independently evolved fixed controller's task cost.",
                      "paces":"P=sum_i q_i(T_PACES,i). Exact zero relative to D is verified, not assumed. P-S can be negative because P may change horizons.",
                      "normalization":"Each percent is 100*(C_A-C_B)/C_B, a ratio of aggregate score differences, not a mean of per-episode percentages.",
                      "overlap":"Receding-horizon objectives overlap and use horizon-dependent terminal costs and the same per-step price within each request; sums are fixed-flow score diagnostics, not disjoint physical cost or a closed-loop performance bound.",
                      "grouping":"Scout source method, measurement order and deadline are separate streams. No arm or order pooling. Hover cases retain each start-disturbance episode; only cycles 0/7/19 are archived here.",
                      "controls":"All selected Full/PACES returned queues are compared elementwise; Scout fixed/reference queues also match. All hover candidate control arrays and repeated candidate records are checked. Scout proofs archive every candidate score but not every unselected candidate queue.",
                  },hover=hover_meta,scout=scout_meta,groups=groups,
                  scout_closed_loop_task_grid_coverage=scout_task_coverage,
                  limitations=["No held-out all-horizon counterfactual closed-loop trajectories are reconstructed.",
                               "Hover native candidate J and post-refinement return J are distinct from its canonical upper-score oracle.",
                               "148 Scout busy slots contain no input/curve and are not imputed as zero; only 22,892 dispatched input records are scored.",
                               "Scout development has 58-horizon task outcomes, but held-out immediate validation runs only N=10 and N=12; these do not supply a held-out task-level all-horizon oracle.",
                               "Changing a horizon changes future states, warm starts and installation times; a frozen-flow score gap cannot establish zero task-level regret or cost-free certification."],
                  sources_sha256=dict(sorted(sources.hashes.items())))
    public_requests = [{k:v for k,v in row.items() if k!="curve"} for row in records]
    group_csv = [{**row,"hindsight_horizon_counts":json.dumps(row["hindsight_horizon_counts"],sort_keys=True)} for row in groups]
    return {"oracle_summary.json":json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",
            "oracle_groups.csv":csv_text(group_csv,list(group_csv[0])),
            "oracle_episodes.csv":csv_text(episodes,list(episodes[0])),
            "oracle_episode_candidate_scores.csv":csv_text(candidates,list(candidates[0])),
            "oracle_requests.csv":csv_text(public_requests,list(public_requests[0])),
            "oracle_table.tex":latex(groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    outputs = extract(args.root)
    directory = HERE/"data"
    if not args.check:
        directory.mkdir(parents=True,exist_ok=True)
    for name,text in outputs.items():
        path = directory/name
        if args.check:
            require(path.read_text()==text,f"Stale oracle output: {path}")
        else:
            path.write_text(text)
    report = json.loads(outputs["oracle_summary.json"])
    print(json.dumps(dict(checked=args.check,hover=report["hover"],
                         scout_scored_requests=report["scout"]["scored_requests"],
                         groups=report["groups"]),indent=2))


if __name__ == "__main__":
    main()

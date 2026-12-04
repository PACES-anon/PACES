"""Audit each returned motor queue, all horizon exclusions and paired wall times."""
import gzip
import hashlib
import json
from pathlib import Path

from experiments.scout_turn.results import write_csv
from . import cohort, run

np = run.np


def replay(row, state, case):
    motors = np.asarray(row["motor_queue"], dtype="<f8")
    if motors.shape != (row["T"], 4) or hashlib.sha256(motors.tobytes()).hexdigest() != row["queue_sha256"]:
        raise ValueError("Invalid motor queue or digest")
    if not np.isfinite(motors).all() or np.any(motors < 0) or np.any(motors > run.flight.flight.MAX_MOTOR):
        raise ValueError("Motor box violation")
    controls = motors - run.flight.flight.MID
    states = np.empty((row["T"]+1,len(state)))
    states[0] = state
    for t,u in enumerate(controls):
        states[t+1] = case.A @ states[t] + case.B @ u
    checked = run.flight.command_queue(case, controls, states)
    if not np.allclose(checked, motors, rtol=0., atol=1e-13):
        raise ValueError("Physical queue disagrees with mixer validation")
    cost = .5 * ((states[:-1]**2).sum(axis=0) @ case.q + (controls**2).sum(axis=0) @ case.r
                 + states[-1]**2 @ case.qf) + row["price"]*row["T"]
    return float(abs(cost-row["J"]))


def summarize(rows, index):
    reports, pairs = [], []
    for family in ("all", "mild", "demanding"):
        first = [r for r in rows if r["repeat"]==1 and
                 (family=="all" or (r["start"] < cohort.N_STARTS//2) == (family=="mild"))]
        elapsed = {}
        for arm in cohort.METHODS:
            observations = [r for r in first if r["mode"]==arm]
            both = np.array([[r["wall_ns"], index[r["start"],r["price"],arm,2]["wall_ns"]]
                             for r in observations])
            # The complete reverse schedule has a different input enumeration.
            elapsed[arm] = {(r["start"],r["price"]):times*1e-6 for r,times in zip(observations,both)}
            per_input = both.mean(axis=1)*1e-6
            reports.append(dict(family=family, mode=arm, inputs=len(observations),
                                qps=sum(r["qps"] for r in observations),
                                candidates=sum(len(r["candidates"]) for r in observations), p50_ms=float(np.median(per_input)),
                                p95_ms=float(np.percentile(per_input,95))))
        for screen in ("actuator","combined"):
            kinds = [run.split_arm(arm)[1] for arm in cohort.METHODS if arm.startswith(screen+"_")]
            for k,kind in enumerate(kinds):
                for other in kinds[k+1:]:
                    base, comparison = screen+"_"+kind, screen+"_"+other
                    keys = sorted(elapsed[base])
                    difference = np.stack([elapsed[base][key]-elapsed[comparison][key] for key in keys])
                    mean_ms = difference.mean(axis=1)
                    unchanged = 0
                    for key in keys:
                        ref = index[*key,base,1]
                        candidate = index[*key,comparison,1]
                        unchanged += ref["candidates"].keys()==candidate["candidates"].keys()
                    pairs.append(dict(family=family, reference=base, comparison=comparison, inputs=len(keys),
                                      same_visited_sets=unchanged, median_saving_ms=float(np.median(mean_ms)),
                                      forward_median_saving_ms=float(np.median(difference[:,0])),
                                      reverse_median_saving_ms=float(np.median(difference[:,1])),
                                      faster_both=int(np.all(difference>0,axis=1).sum()),
                                      slower_both=int(np.all(difference<0,axis=1).sum()),
                                      mixed_or_tied=int(len(keys)-np.all(difference>0,axis=1).sum()
                                                        -np.all(difference<0,axis=1).sum())))
    return reports, pairs


def verify(data: Path, out: Path):
    meta = json.loads((data/"protocol.json").read_text())
    states = cohort.states()
    case = run.flight.cases()[0]
    horizons = list(range(case.first, case.cap+1))
    if (meta["sources"]!=run.sources() or meta["archive_sha256"]!=run.previous.bench.file_hash(data/run.RAW)
            or meta["states"]!=[s.tolist() for s in states] or meta["modes"]!=list(cohort.METHODS)
            or meta["prices"]!=list(cohort.PRICES) or meta["horizons"]!=horizons):
        raise ValueError("Archive checksum, methods or inputs differ from the frozen study")
    with gzip.open(data/run.RAW,"rt") as f:
        rows = list(map(json.loads, f))
    expected = cohort.schedule()
    order = [(r["start"],cohort.PRICES.index(r["price"]),r["mode"]) for r in rows]
    if order!=expected or any(r["repeat"]!=1+(i>=len(rows)//2) for i,r in enumerate(rows)):
        raise ValueError("Incorrect paired order or repetition")
    index = {(r["start"],r["price"],r["mode"],r["repeat"]):r for r in rows}
    if len(index)!=len(rows):
        raise ValueError("Duplicate request")
    audits, failed = [], []
    total_floors = 0
    for r in rows:
        seed, price, mode = r["start"], r["price"], r["mode"]
        ref = index[seed, price, "full", 1]
        exact = {int(k):v for k,v in ref["candidates"].items()}
        visited = {int(k):v for k,v in r["candidates"].items()}
        if (set(exact)!=set(horizons) or not set(visited)<=set(horizons) or r["qps"]!=len(visited)+int(mode=="combined_canonical")
                or r["wall_ns"]<=0 or min(exact,key=lambda h:(exact[h],h))!=ref["T"]
                or min(visited,key=lambda h:(visited[h],h))!=r["T"] or visited[r["T"]]!=r["search_J"]
                or not np.isfinite(list(visited.values())).all()):
            raise ValueError("Malformed incumbent, exhaustive reference or candidate work count")
        if ((mode=="full")!=(r["lower"] is None) or (mode=="full" and set(visited)!=set(horizons))
                or (r["lower"] is not None and len(r["lower"])!=len(horizons))):
            raise ValueError("Missing screen or incomplete exhaustive scan")
        lower = r["lower"] if r["lower"] is not None else []
        bad_floors = bad_exclusions = 0
        if lower:
            for h, bound in zip(horizons, lower, strict=True):
                total_floors += 1
                bad_floors += not np.isfinite(bound) or bound>exact[h]+cohort.COST_RTOL*max(1.,abs(exact[h]))
                bad_exclusions += h not in visited and bound<=r["search_J"]+1e-7*max(1.,abs(r["search_J"]))
        replay_error = replay(r, states[seed], case)
        matches_horizon = r["T"]==ref["T"]
        cost_error = abs(r["J"]-ref["J"])
        motor_error = float(np.max(np.abs(np.asarray(r["motor_queue"])-np.asarray(ref["motor_queue"])))) if matches_horizon else None
        max_candidate_rel = max(abs(v-exact[h])/max(1.,abs(exact[h])) for h,v in visited.items())
        passed = (matches_horizon and cost_error<=cohort.COST_RTOL*max(1.,abs(ref["J"]))
                  and replay_error<=cohort.COST_RTOL*max(1.,abs(r["J"]))
                  and max_candidate_rel<=cohort.COST_RTOL and motor_error<=cohort.QUEUE_ATOL_N
                  and (mode!="combined_canonical" or r["queue_sha256"]==ref["queue_sha256"])
                  and bad_floors==0 and bad_exclusions==0)
        item = dict(start=seed,price=price,mode=mode,repeat=r["repeat"],matches_horizon=matches_horizon,
                    exact_cost=r["J"]==ref["J"],cost_error=cost_error,max_candidate_rel=max_candidate_rel,
                    exact_motor_hash=r["queue_sha256"]==ref["queue_sha256"],queue_max_delta_n=motor_error,
                    replay_cost_error=replay_error,invalid_bounds=bad_floors,invalid_exclusions=bad_exclusions,
                    passed=bool(passed))
        audits.append(item)
        if not passed:
            failed.append(item)
    reports, pairs = summarize(rows,index)
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/"requests_audit.csv",audits)
    write_csv(out/"summary.csv",reports)
    write_csv(out/"paired.csv",pairs)
    by_mode = []
    for arm in cohort.METHODS:
        group = [a for a in audits if a["mode"]==arm]
        comparable = [a["queue_max_delta_n"] for a in group if a["queue_max_delta_n"] is not None]
        by_mode.append(dict(mode=arm, checks=len(group), passing=sum(a["passed"] for a in group),
                            matching_horizons=sum(a["matches_horizon"] for a in group),
                            exact_costs=sum(a["exact_cost"] for a in group),
                            exact_queue_hashes=sum(a["exact_motor_hash"] for a in group),
                            within_queue_tolerance=sum(e<=cohort.QUEUE_ATOL_N for e in comparable),
                            max_cost_delta=max(a["cost_error"] for a in group),
                            max_motor_delta_n=max(comparable,default=None),
                            max_candidate_relative_delta=max(a["max_candidate_rel"] for a in group),
                            invalid_bounds=sum(a["invalid_bounds"] for a in group),
                            invalid_exclusions=sum(a["invalid_exclusions"] for a in group)))
    write_csv(out/"audit_by_mode.csv",by_mode)
    motor_errors = [a["queue_max_delta_n"] for a in audits if a["queue_max_delta_n"] is not None]
    stats = dict(timed_requests=len(rows),distinct_states=len(states),paired_inputs=len(states)*len(cohort.PRICES),
                 matching_horizons=sum(a["matches_horizon"] for a in audits),physical_queues_replayed=len(audits),
                 exact_queue_hashes=sum(a["exact_motor_hash"] for a in audits),exact_costs=sum(a["exact_cost"] for a in audits),
                 individual_bounds_checked=total_floors,candidate_cost_checks=sum(len(r["candidates"]) for r in rows),
                 total_qp_solves=sum(r["qps"] for r in rows),
                 max_motor_delta_n=max(motor_errors),max_cost_delta=max(a["cost_error"] for a in audits),
                 max_candidate_relative_delta=max(a["max_candidate_rel"] for a in audits),
                 max_replay_error=max(a["replay_cost_error"] for a in audits),failed_checks=len(failed))
    (out/"verification.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats))
    if failed:
        raise ArithmeticError(f"{len(failed)} requests failed prespecified audit. See requests_audit.csv")

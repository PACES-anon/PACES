"""Read-only execution-cost decomposition from archived states and motor queues.

No optimizer or plant is run. Delay contrasts include subsequent feedback and
are descriptive accounting, not an identified intervention on planning time.
"""
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT/"experiments/runtime_tail/data"
TICK_NS, PERIOD, SLOT, DT = 5_000_000, 40, 10, .05
MID, PRICE = 9.81/4, .05
Q = np.array([5., 5., 5., 1., 1., 1., 20., 20., 10., 1., 1., 1.])
R, QF = np.full(4, .08/MID**2), np.full(12, 300.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(value):
    return hashlib.sha256(np.asarray(value, dtype=np.float64).tobytes()).hexdigest()


def stats(values):
    return {"count":len(values), "sum":float(np.sum(values)),
            "mean":float(np.mean(values)) if values else None,
            **{f"p{p}":float(np.percentile(values, p)) if values else None for p in (0, 50, 95, 100)}}


def compact(episode):
    states, motors = np.asarray(episode["states"]), np.asarray(episode["motors"])
    assert episode["completed"] and len(motors) == 800 and states.shape == (801, 12)
    error = states.copy()
    error[:, 2] -= 1.
    error[:, 6:9] = (error[:, 6:9]+np.pi) % (2*np.pi)-np.pi
    scale = TICK_NS/1e9/DT
    state_parts = .5*scale*error[:-1]**2*Q
    motor_part = .5*scale*np.sum((motors-MID)**2*R, axis=1)
    tick_cost = state_parts.sum(axis=1)+motor_part
    terminal = float(.5*(error[-1]**2 @ QF))
    time_charge = PRICE*len(motors)*TICK_NS/1e9/DT
    recomputed = float(np.sum(tick_cost))+terminal+time_charge
    np.testing.assert_allclose(np.sum(tick_cost), episode["observed_stage_cost"], rtol=2e-13, atol=2e-8)
    np.testing.assert_allclose(recomputed, episode["observed_cost"], rtol=2e-13, atol=2e-8)
    plans = episode["plans"]
    installed = {v["cycle"]:v["tick"] for v in episode["installed"]}
    active, origin = [], 0
    delays, wall, horizon = [], [], []
    for plan in plans:
        cycle, release = plan["cycle"], plan["release_tick"]
        assert plan["delivery_status"] == "on_time"
        install = installed[cycle]
        expected = release if episode["immediate"] else release+(plan["wall_ns"]+TICK_NS-1)//TICK_NS
        assert install == plan["scheduled_install_tick"] == expected
        delays.append(install-release)
        wall.append(plan["wall_ns"]*1e-6)
        horizon.append(plan["T"])
        for tick in range(release, release+PERIOD):
            if tick == install:
                active, origin = plan["queue"], release
            slot = (tick-origin)//SLOT
            value = active[slot] if slot < len(active) else np.full(4, MID)
            assert np.array_equal(motors[tick], value), "Stored motor differs from installed release-relative queue"
    windows = tick_cost.reshape(20, PERIOD).sum(axis=1)
    categories = {"position":state_parts[:, :3].sum(axis=1), "velocity":state_parts[:, 3:6].sum(axis=1),
                  "attitude":state_parts[:, 6:9].sum(axis=1), "angular_rate":state_parts[:, 9:12].sum(axis=1),
                  "motor":motor_part}
    return {key:episode[key] for key in ("case_id", "start_id", "condition", "phase", "budget_ms", "mode")} | {
        "initial_state_sha256":array_hash(states[0]), "first_controls_sha256":array_hash(plans[0]["raw_controls"]),
        "trajectory_sha256":array_hash(states), "applied_motors_sha256":array_hash(motors),
        "observed_cost":episode["observed_cost"], "terminal_cost":terminal, "time_charge":time_charge,
        "recomputed_cost_error":recomputed-episode["observed_cost"],
        "window_cost":windows.tolist(), "categories":{key:float(values.sum()) for key, values in categories.items()},
        "category_windows":{key:values.reshape(20, PERIOD).sum(axis=1).tolist() for key, values in categories.items()},
        "delay_ticks":delays, "wall_ms":wall, "horizons":horizon,
        "tick_cost":tick_cost.tolist()}


def load(source):
    found, hashes = [], {}
    for path in sorted(source.glob("episodes-*.jsonl.gz")):
        hashes[path.name] = digest(path)
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                if episode["mode"] in ("paces", "fixed_refined", "previous_paces"):
                    found.append(compact(episode))
    hashes["manifest.json"] = digest(source/"manifest.json")
    return found, hashes


def pair(new, fixed, immediate_new, immediate_fixed):
    assert len({v["initial_state_sha256"] for v in (new, fixed, immediate_new, immediate_fixed)}) == 1
    observed = new["observed_cost"]-fixed["observed_cost"]
    immediate = immediate_new["observed_cost"]-immediate_fixed["observed_cost"]
    window = np.asarray(new["window_cost"])-fixed["window_cost"]
    immediate_window = np.asarray(immediate_new["window_cost"])-immediate_fixed["window_cost"]
    delay_window = window-immediate_window
    return {key:new[key] for key in ("case_id", "start_id", "condition", "phase", "budget_ms", "mode")} | {
        "new_cost":new["observed_cost"], "fixed_cost":fixed["observed_cost"],
        "observed_gap":observed, "zero_delay_policy_gap":immediate,
        "delay_related_gap":observed-immediate,
        "new_delay_penalty":new["observed_cost"]-immediate_new["observed_cost"],
        "fixed_delay_penalty":fixed["observed_cost"]-immediate_fixed["observed_cost"],
        "cycle0_delay_pattern":f"{new['delay_ticks'][0]}:{fixed['delay_ticks'][0]}",
        "cycle0_new_fixed_wall_ms":[new["wall_ms"][0], fixed["wall_ms"][0]],
        "new_delay_ticks":new["delay_ticks"], "fixed_delay_ticks":fixed["delay_ticks"],
        "new_horizons":new["horizons"], "fixed_horizons":fixed["horizons"],
        "first_new_controls_match_immediate":new["first_controls_sha256"] == immediate_new["first_controls_sha256"],
        "first_fixed_controls_match_immediate":fixed["first_controls_sha256"] == immediate_fixed["first_controls_sha256"],
        "window_gap":window.tolist(), "zero_delay_window_gap":immediate_window.tolist(),
        "delay_related_window_gap":delay_window.tolist(),
        "terminal_gap":new["terminal_cost"]-fixed["terminal_cost"],
        "zero_delay_terminal_gap":immediate_new["terminal_cost"]-immediate_fixed["terminal_cost"],
        "category_gap":{key:new["categories"][key]-fixed["categories"][key] for key in new["categories"]},
        "delay_related_category_gap":{key:(new["categories"][key]-fixed["categories"][key])-
            (immediate_new["categories"][key]-immediate_fixed["categories"][key]) for key in new["categories"]},
        "category_window_gap":{key:(np.asarray(new["category_windows"][key])-fixed["category_windows"][key]).tolist()
                               for key in new["category_windows"]},
        "delay_related_category_window_gap":{key:((np.asarray(new["category_windows"][key])-fixed["category_windows"][key])-
            (np.asarray(immediate_new["category_windows"][key])-immediate_fixed["category_windows"][key])).tolist()
            for key in new["category_windows"]},
        "first_ten_tick_gap":(np.asarray(new["tick_cost"][:10])-fixed["tick_cost"][:10]).tolist()}


def summary(rows, label):
    new, fixed = sum(r["new_cost"] for r in rows), sum(r["fixed_cost"] for r in rows)
    windows = np.sum([r["window_gap"] for r in rows], axis=0)
    immediate = np.sum([r["zero_delay_window_gap"] for r in rows], axis=0)
    delay = windows-immediate
    profiles = []
    for cycle in range(20):
        dnew = [r["new_delay_ticks"][cycle] for r in rows]
        dfixed = [r["fixed_delay_ticks"][cycle] for r in rows]
        profiles.append({"cycle":cycle, "seconds":[.2*cycle, .2*(cycle+1)],
            "new_delay_ticks":dict(Counter(dnew)), "fixed_delay_ticks":dict(Counter(dfixed)),
            "new_later_requests":sum(a>b for a,b in zip(dnew, dfixed)),
            "new_earlier_requests":sum(a<b for a,b in zip(dnew, dfixed)),
            "extra_install_ticks":sum(a-b for a,b in zip(dnew, dfixed)),
            "observed_gap":float(windows[cycle]), "zero_delay_policy_gap":float(immediate[cycle]),
            "delay_related_gap":float(delay[cycle]), "cumulative_observed_gap":float(windows[:cycle+1].sum()),
            "category_gap":{key:sum(r["category_window_gap"][key][cycle] for r in rows) for key in rows[0]["category_window_gap"]},
            "delay_related_category_gap":{key:sum(r["delay_related_category_window_gap"][key][cycle] for r in rows)
                                           for key in rows[0]["delay_related_category_window_gap"]},
            "cumulative_delay_related_gap":float(delay[:cycle+1].sum())})
    return label | {"pairs":len(rows), "new_cost_sum":new, "fixed_cost_sum":fixed,
        "cost_change_percent":100.*(new/fixed-1.),
        **{key:stats([r[key] for r in rows]) for key in
           ("observed_gap", "zero_delay_policy_gap", "delay_related_gap", "new_delay_penalty", "fixed_delay_penalty", "terminal_gap")},
        "category_gap":{key:sum(r["category_gap"][key] for r in rows) for key in rows[0]["category_gap"]},
        "delay_related_category_gap":{key:sum(r["delay_related_category_gap"][key] for r in rows)
                                      for key in rows[0]["delay_related_category_gap"]},
        "first_ten_tick_gap":np.sum([r["first_ten_tick_gap"] for r in rows], axis=0).tolist(),
        "cycle0_delay_patterns":dict(Counter(r["cycle0_delay_pattern"] for r in rows)),
        "profiles":profiles}


def schedule_matched_repeats(measured):
    full, later = defaultdict(list), defaultdict(list)
    for episode in measured:
        full[(episode["mode"], episode["case_id"], tuple(episode["delay_ticks"]))].append(episode)
        later[(episode["mode"], episode["case_id"], tuple(episode["delay_ticks"][1:]))].append(episode)
    consistency = []
    for (mode, case, delays), rows in full.items():
        if len(rows) < 2:
            continue
        consistency.append({"mode":mode, "case_id":case, "delay_ticks":delays, "repeats":len(rows),
            "identical_trajectories":len({r["trajectory_sha256"] for r in rows}) == 1,
            "identical_applied_motors":len({r["applied_motors_sha256"] for r in rows}) == 1,
            "identical_costs":len({r["observed_cost"] for r in rows}) == 1})
    contrasts = []
    episode_id = lambda row:{key:row[key] for key in ("case_id", "phase", "budget_ms", "mode")}
    for (mode, case, delays), rows in later.items():
        early = [r for r in rows if r["delay_ticks"][0] == 1]
        late = [r for r in rows if r["delay_ticks"][0] == 2]
        if not early or not late:
            continue
        a, b = early[0], late[0]
        assert len({r["first_controls_sha256"] for r in rows}) == 1
        contrasts.append({"mode":mode, "case_id":case, "start_id":a["start_id"],
            "condition":a["condition"], "later_delay_ticks":delays,
            "early_episodes":[episode_id(r) for r in early], "late_episodes":[episode_id(r) for r in late],
            "early_trajectory_sha256":a["trajectory_sha256"], "late_trajectory_sha256":b["trajectory_sha256"],
            "early_cost":a["observed_cost"], "late_cost":b["observed_cost"],
            "late_minus_early_cost":b["observed_cost"]-a["observed_cost"],
            "change_percent":100.*(b["observed_cost"]/a["observed_cost"]-1.),
            "window_difference":(np.asarray(b["window_cost"])-a["window_cost"]).tolist(),
            "terminal_difference":b["terminal_cost"]-a["terminal_cost"]})
    return {"scope":"Actual logged replanned closed loops with the same case, method and all later installation ticks; only cycle-0 installation differs (1 vs 2 ticks). Descriptive within-case evidence, not randomized or a new simulation.",
        "same_complete_schedule_checks":consistency,
        "same_complete_schedule_all_outputs_identical":all(r["identical_trajectories"] and r["identical_applied_motors"] and r["identical_costs"] for r in consistency),
        "startup_contrasts":contrasts,
        "by_method":[{"mode":mode, "case_schedule_groups":len(rows),
                       "unique_cases":len({r["case_id"] for r in rows}),
                       "unique_starts":len({r["start_id"] for r in rows}),
                       "late_minus_early_cost":stats([r["late_minus_early_cost"] for r in rows]),
                       "change_percent":stats([r["change_percent"] for r in rows]),
                       "window_difference_sum":np.sum([r["window_difference"] for r in rows], axis=0).tolist()}
                      for mode in sorted({r["mode"] for r in contrasts})
                      for rows in [[r for r in contrasts if r["mode"] == mode]] ]}


def markdown(result):
    lines = ["# Archived execution-cost accounting", "",
        "No solver or plant is run. Every stored applied motor is checked against the logged queue and actual installation tick; the physical stage and terminal cost are recomputed from stored states. Time charge is identical for complete four-second episodes.", "",
        "The queue time origin is the release tick, not the installation tick. A 5-to-10 ms delivery change alters the initial old/new-queue interval; it does not shift all later control-slot boundaries.", ""]
    new = next(g for g in result["pooled_by_method"] if g["mode"] == "paces")
    lines += [f"Across all four timing/order groups, the actual PACES-minus-fixed cost gap sums to {new['observed_gap']['sum']:.3f}; the matched zero-delay policy gap sums to {new['zero_delay_policy_gap']['sum']:.3f}, leaving a delay-related closed-loop residual of {new['delay_related_gap']['sum']:.3f}. These pooled counts repeat the same 48 case/condition combinations; order/budget groups below remain separate.",
        f"The largest positive delay-related window is release 1 (0.2–0.4 s): {new['profiles'][1]['delay_related_gap']:.3f}. Its contribution is partly offset later. The actual policy-versus-fixed difference is initially negative and crosses to positive later; the added total cost must not be assigned only to the first delayed physical tick.", "",
        "## Paired cost accounting", "",
        "| Order | Budget | Method | N | Executed cost vs fixed | Actual gap sum | Zero-delay policy gap | Delay-related residual | Cycle-0 delay patterns new:fixed |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    for g in result["groups"]:
        lines.append(f"| {g['phase']} | {g['budget_ms']} | {g['mode']} | {g['pairs']} | {g['cost_change_percent']:+.3f}% | {g['observed_gap']['sum']:.3f} | {g['zero_delay_policy_gap']['sum']:.3f} | {g['delay_related_gap']['sum']:.3f} | {g['cycle0_delay_patterns']} |")
    lines += ["", "The delay-related residual is `(measured method − its immediate counterpart) − (measured fixed − immediate fixed)`. It includes all subsequent feedback/state/horizon changes, so it is descriptive accounting rather than a separately identified causal effect of one release's latency.", "",
        "## Same-case repeats with only startup installation differing", "",
        "These are actual replanned closed-loop runs. Within each contrast, the case, method, first queue and all later installation ticks match; cycle 0 installs at tick 1 versus tick 2. Multiple observations of the same case/schedule are not counted as additional independent cases.", "",
        "| Method | Cases / starts | Mean added cost from 10 vs 5 ms | Minimum | Maximum | Mean cost increase |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in result["schedule_matched_repeats"]["by_method"]:
        values = row["late_minus_early_cost"]
        lines.append(f"| {row['mode']} | {row['unique_cases']} / {row['unique_starts']} | {values['mean']:.3f} | {values['p0']:.3f} | {values['p100']:.3f} | {row['change_percent']['mean']:.3f}% |")
    lines += ["", "The JSON lists every early/late episode identifier, trajectory hash and release-window difference. This supports the importance of the 5 ms boundary in these matched cases; it does not allocate the entire method-versus-fixed gap to that boundary.", "",
        "## Where the cost difference is accumulated", "",
        "| Method | Release | Window (s) | Actual gap | Zero-delay gap | Delay-related residual | Cumulative actual gap | Later / earlier installs |",
        "|---|---:|---|---:|---:|---:|---:|---|"]
    for g in result["pooled_by_method"]:
        for row in g["profiles"]:
            lines.append(f"| {g['mode']} | {row['cycle']} | {row['seconds'][0]:.1f}–{row['seconds'][1]:.1f} | {row['observed_gap']:.3f} | {row['zero_delay_policy_gap']:.3f} | {row['delay_related_gap']:.3f} | {row['cumulative_observed_gap']:.3f} | {row['new_later_requests']} / {row['new_earlier_requests']} |")
    lines += ["", "These windows describe when observed costs accumulate, not which earlier intervention caused them. Cases with longer startup delay can also differ in initial difficulty and horizon choice; the startup-pattern groups in JSON must not be read as randomized causal groups.", "",
        "Full paired case records, cost categories, delay patterns, release profiles, and source hashes are in the accompanying JSON. No fixed-queue counterfactual rollout is substituted for a replanned closed loop.", ""]
    return "\n".join(lines)


def main():
    immediate, source_immediate = load(DATA/"immediate")
    measured, source_measured = load(DATA/"measured")
    instant = {(e["case_id"], e["mode"]):e for e in immediate}
    actual = {(e["case_id"], e["phase"], e["budget_ms"], e["mode"]):e for e in measured}
    pairs = []
    for new in measured:
        if new["mode"] == "fixed_refined":
            continue
        fixed = actual[(new["case_id"], new["phase"], new["budget_ms"], "fixed_refined")]
        pairs.append(pair(new, fixed, instant[(new["case_id"], new["mode"])], instant[(new["case_id"], "fixed_refined")]))
    by_group, by_mode, by_pattern = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in pairs:
        by_group[(row["phase"], row["budget_ms"], row["mode"])].append(row)
        by_mode[row["mode"]].append(row)
        by_pattern[(row["mode"], row["cycle0_delay_pattern"])].append(row)
    result = {"scope":"Read-only retained-case execution accounting; not optimization/tuning, a new timing campaign, or causal replan evidence",
        "script_sha256":digest(Path(__file__)), "sources":{"immediate":source_immediate, "measured":source_measured,
            "cost_implementation":{name:digest(ROOT/name) for name in
                ("experiments/fixed_nmpc/run.py", "experiments/fixed_nmpc/design.py", "experiments/bounded_quad/bounded_quad.py", "experiments/rotor_feedback/run.py")}},
        "checked_episodes":len(immediate)+len(measured), "checked_motor_ticks":800*(len(immediate)+len(measured)),
        "maximum_cost_recomputation_error":max(abs(e["recomputed_cost_error"]) for e in immediate+measured),
        "cycle0_controls_match_immediate":{"new":all(r["first_new_controls_match_immediate"] for r in pairs),
                                              "fixed":all(r["first_fixed_controls_match_immediate"] for r in pairs)},
        "groups":[summary(rows, dict(phase=phase, budget_ms=budget, mode=mode)) for (phase, budget, mode), rows in sorted(by_group.items())],
        "pooled_by_method":[summary(rows, {"mode":mode}) for mode, rows in sorted(by_mode.items())],
        "startup_pattern_groups":[summary(rows, {"mode":mode, "cycle0_delay_pattern":pattern}) for (mode, pattern), rows in sorted(by_pattern.items())],
        "schedule_matched_repeats":schedule_matched_repeats(measured),
        "pairs":pairs, "limits":["Immediate comparison is the same frozen policy with zero delivery delay.",
            "Difference-in-differences includes later feedback, changing observations/horizons and queue updates; it is not a per-tick causal effect.",
            "No retained case selects optimization settings.", "No numerical solver, nonlinear plant or counterfactual is invoked."]}
    (HERE/"execution_cost_diagnosis.json").write_text(json.dumps(result, indent=2)+"\n")
    (HERE/"execution_cost_diagnosis.md").write_text(markdown(result))
    print(json.dumps({key:result[key] for key in ("checked_episodes", "checked_motor_ticks", "maximum_cost_recomputation_error", "cycle0_controls_match_immediate")}, indent=2))
    for row in result["groups"]:
        print(row["phase"], row["budget_ms"], row["mode"], row["cost_change_percent"],
              row["observed_gap"]["sum"], row["zero_delay_policy_gap"]["sum"],
              row["delay_related_gap"]["sum"], row["cycle0_delay_patterns"])


if __name__ == "__main__":
    main()

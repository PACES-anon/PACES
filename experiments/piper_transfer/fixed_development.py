"""Select a fixed PiPER horizon on four registered development transfers."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from figure_source.platforms import piper
from . import planner
from .audit import OBJECTIVE_ATOL, verify_prediction
from .plant import DURATION, PHYSICS_DT, Plant
from .run import (CONTROL_DT, EPISODE_DURATION, SETTLING, digest, freeze_input,
                  save_json, summarize)


CASES = [
    dict(id=f"{speed}-{direction}", duration_s=duration, q1_offset_rad=sign*0.035,
         dq1_initial_rad_s=sign*0.08)
    for speed, duration in (("fast", 5.4), ("slow", 6.6))
    for direction, sign in (("negative", -1), ("positive", 1))
]
DATA = Path(__file__).resolve().parents[1] / "piper_screening/data/development"


def protocol():
    return dict(cases=CASES, horizons=list(planner.HORIZONS), control_dt_s=CONTROL_DT,
                physics_dt_s=PHYSICS_DT, episode_duration_s=EPISODE_DURATION, settling=SETTLING,
                terminal_preview_s=CONTROL_DT*planner.HORIZONS[-1],
                delivery="immediate, hold first torque until next release",
                reference="Fig. 1 joint spline and Cartesian arc, time-rescaled by case duration",
                plant="MuJoCo, original dynamics, joint and torque bounds, and solver tolerances",
                test_excluded="Nominal 6 s, zero-offset/zero-rate trace is never used to rank horizons",
                execution_cost="2 ms left-endpoint integral of 80 * squared joint tracking error "
                               "+ 0.45 * squared joint velocity tracking error "
                               "+ 0.003 * squared bias-relative six-axis torque",
                ranking=["maximize successes", "minimize mean confirmed settling tick with "
                         "failures assigned the final episode tick", "minimize mean execution cost",
                         "smallest horizon"],
                validation="At releases 0 and 200, rescore every command by a stage-wise "
                           "rollout and compare the score with the corresponding full-scan candidate.")


class DevelopmentPlant(Plant):
    def __init__(self, case):
        super().__init__()
        self.duration = case["duration_s"]
        self.data.qpos[self.qpos_ids[0]] += case["q1_offset_rad"]
        self.data.qvel[self.dof_ids[0]] = case["dq1_initial_rad_s"]
        mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[self.motor_ids] = self.data.qfrc_bias[self.dof_ids]
        self._hold_background()
        mujoco.mj_forward(self.model, self.data)

    def reference(self, times):
        scale = DURATION/self.duration
        phase = np.clip(np.asarray(times)/self.duration, 0., 1.)
        q, dq = super().reference(phase*DURATION)
        return q, dq*scale

    def sample(self):
        sample = super().sample()
        phase = np.clip(sample["t_s"]/self.duration, 0., 1.)
        target = self.origin + self.frame @ piper.cartesian_target(phase)
        sample["target_world_m"] = target.tolist()
        sample["tracking_error_m"] = float(np.linalg.norm(sample["tcp_world_m"] - target))
        return sample


def run_case(case, n):
    from .delayed import task_cost
    from .screening import solve

    plant = DevelopmentPlant(case)
    stride = round(CONTROL_DT/PHYSICS_DT)
    steps = round(EPISODE_DURATION/PHYSICS_DT)
    samples = [plant.sample()]
    bias = np.empty((steps, planner.JOINTS))
    score_error = rollout_error = 0.
    for tick in range(0, steps, stride):
        inputs = freeze_input(plant, tick, stride)
        plan, _ = solve("fixed", inputs, fixed_horizon=n)
        if plan.horizon != n or plan.commands.shape != (n, planner.JOINTS):
            raise ValueError("Fixed backend returned an unexpected horizon or command shape")
        if tick in (0, steps//2):
            full = planner.scan(**inputs)
            full_score = next(c.objective for c in full.candidates if c.horizon == n)
            score_error = max(score_error, abs(plan.objective-full_score))
            rollout = verify_prediction(**{k:v for k,v in inputs.items() if k != "horizons"},
                                        commands=plan.commands, score=plan.objective)
            rollout_error = max(rollout_error, rollout)
            if score_error > OBJECTIVE_ATOL:
                raise ValueError("Fixed candidate and complete enumeration disagree")
        for k in range(tick, tick+stride):
            bias[k] = plant.data.qfrc_bias[plant.dof_ids]
            samples.append(plant.step(plan.commands[0]))
    physics = {k: np.asarray([s[k] for s in samples]) for k in samples[0]}
    physics["tick"] = np.arange(steps+1)
    releases = steps//stride
    summary = summarize(physics, Counter({n: releases}), releases)
    moving_error = physics["tracking_error_m"][1:1+round(plant.duration/PHYSICS_DT)]
    return dict(case=case["id"], horizon=n, success=summary["success"],
                settle_confirmed_s=summary["settle_confirmed_s"], physics_steps=steps,
                replans=releases, execution_cost=task_cost(plant, physics, bias),
                transfer_tracking_rms_m=float(np.sqrt(np.mean(moving_error**2))),
                final_goal_error_m=summary["final_goal_error_m"],
                violation_ticks=summary["violation_ticks"],
                max_full_candidate_score_error=score_error, max_rollout_score_error=rollout_error)


def rank(records):
    expected = {(c["id"], n) for c in CASES for n in planner.HORIZONS}
    if {(r["case"], r["horizon"]) for r in records} != expected or len(records) != len(expected):
        raise ValueError("Expected exactly one record per registered case and horizon")
    final_tick = round(EPISODE_DURATION/PHYSICS_DT)
    ranking = []
    for n in planner.HORIZONS:
        rows = [r for r in records if r["horizon"] == n]
        confirmed = [round(r["settle_confirmed_s"]/PHYSICS_DT) if r["success"]
                     else final_tick for r in rows]
        ranking.append(dict(horizon=n, successes=sum(r["success"] for r in rows),
                            mean_penalized_settle_tick=float(np.mean(confirmed)),
                            mean_execution_cost=float(np.mean([r["execution_cost"] for r in rows]))))
    ranking.sort(key=lambda r: (-r["successes"], r["mean_penalized_settle_tick"],
                                r["mean_execution_cost"], r["horizon"]))
    return dict(selected_horizon=ranking[0]["horizon"], development_episodes=len(records),
                ranking=ranking)


def selection(folder):
    if json.loads((folder/"protocol.json").read_text()) != protocol():
        raise ValueError("Development protocol differs from the registered design")
    results = folder/"episodes.jsonl"
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    return rank(rows) | dict(episodes_sha256=digest(results), protocol_sha256=digest(folder/"protocol.json"))


def verified_horizon(folder=DATA):
    result = selection(folder)
    if result != json.loads((folder/"selection.json").read_text()):
        raise ValueError("Stored fixed-horizon selection disagrees with the development records")
    return result["selected_horizon"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--register-only", action="store_true", help="freeze the protocol without simulation")
    parser.add_argument("--verify", action="store_true", help="verify the archived selection without simulation")
    args = parser.parse_args()
    if args.verify:
        print(f"Verified fixed N={verified_horizon(args.out)}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    registered = args.out/"protocol.json"
    if registered.exists():
        if json.loads(registered.read_text()) != protocol():
            parser.error("Existing protocol differs from the registered design")
    else:
        save_json(registered, protocol())
    if args.register_only:
        return
    if (args.out/"episodes.jsonl").exists() or (args.out/"selection.json").exists():
        parser.error("Development results already exist; use --verify or a fresh --out")
    with TemporaryDirectory(dir=args.out) as tmp:
        staged = Path(tmp)
        (staged/"protocol.json").write_bytes(registered.read_bytes())
        with (staged/"episodes.jsonl").open("x", encoding="utf-8") as data:
            for case in CASES:
                for n in planner.HORIZONS:
                    row = run_case(case, n)
                    data.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                print(f"Finished {case['id']}", flush=True)
        save_json(staged/"selection.json", selection(staged))
        verified_horizon(staged)
        for name in ("episodes.jsonl", "selection.json"):
            (staged/name).rename(args.out/name)
    print(f"Selected fixed N={verified_horizon(args.out)}")


if __name__ == "__main__":
    main()

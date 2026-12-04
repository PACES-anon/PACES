"""Event-clock checks and optional development-only MuJoCo integration smoke.

Set SCOUT_MODEL to the pinned Scout plant for the short integration checks.
They never select N, use held-out starts, or produce performance evidence.
"""

from copy import deepcopy
import hashlib
import json
import math
import os
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np

from . import design, run
from .backend import Controller, audit_input, make_template
from .plant import Probe


def moving_development_case():
    return next(c for c in design.cases(design.build_design(), "development")
                if c["distance"] == "near" and c["side"] == "left" and c["speed_mps"] == .2)


def job(phase="measured", budget=50, method="fixed"):
    return dict(phase=phase, budget_ms=budget, method=method,
                horizon=24 if method == "fixed" else None, order="primary")


class FakeProbe:
    """Deterministic toy clock with per-tick trace, independent of physics code."""

    def reset(self, case):
        self.state = np.array([*case["pose"], *case["wheel_speeds_mps"]], dtype=float)
        self.initial = dict(observation=self.state.tolist())
        self.tick = 0
        self.commands = []
        self.cost = 0.

    def observe(self):
        return self.state.copy()

    def step(self, command, ticks):
        left, right = map(float, command)
        for _ in range(ticks):
            self.commands.append([left, right])
            velocity, turn = (left+right)/2, (right-left)/.98
            self.state[0] += velocity*math.cos(self.state[2])*.002
            self.state[1] += velocity*math.sin(self.state[2])*.002
            self.state[2] += turn*.002
            self.state[3:] = (left, right)
            self.cost += .002*(self.state[0]**2+self.state[1]**2+left**2+right**2)
            self.tick += 1

    def result(self, planning_ok=True):
        end = dict(position_m=math.hypot(*self.state[:2]),
                   heading_rad=abs(math.remainder(self.state[2], 2*math.pi)),
                   speed_mps=abs(sum(self.state[3:])/2),
                   yaw_rate_radps=abs(self.state[4]-self.state[3])/.98)
        return dict(ending=end, execution_cost=self.cost, settled_s=None,
                    restricted_settle_s=8., physics_ticks=self.tick,
                    last_observation=self.state.tolist(),
                    applied_trace_sha256=hashlib.sha256(
                        np.asarray(self.commands, dtype="<f8").tobytes()).hexdigest())


class ScriptedRequest:
    def __init__(self, durations, queue=None, errors=()):
        self.durations = list(durations)
        self.queue = [[.1, .1], [.3, .3], [.15, .15]] if queue is None else queue
        self.errors = set(errors)
        self.calls = 0

    def __call__(self, controller, template, guidance, observation):
        call = self.calls
        self.calls += 1
        state = guidance(observation)
        duration = self.durations[call]
        result = dict(wall_ns=duration, cpu_ns=duration//2,
                      requested_x0=state.tolist(), guidance_phase=guidance.phase)
        if call in self.errors:
            return result | dict(error="RuntimeError('synthetic unavailable return')")
        return result | dict(queue=deepcopy(self.queue), T=len(self.queue), J=1., qps=1)


class SchedulingTests(TestCase):
    def setUp(self):
        self.case = moving_development_case()

    def test_delayed_install_keeps_initial_queue_then_uses_aged_slot(self):
        probe = FakeProbe()
        requests = ScriptedRequest([5_000_000, 1_000_000], errors=(1,))
        row = run.episode(probe, None, None, self.case, job(), releases=2, request_fn=requests)
        self.assertEqual(row["plans"][0]["installed_tick"], 3)
        self.assertEqual([p["status"] for p in row["plans"]], ["on_time", "error"])
        np.testing.assert_array_equal(probe.commands[:3], [[.2, .2]]*3)
        np.testing.assert_array_equal(probe.commands[3:50], [[.1, .1]]*47)
        np.testing.assert_array_equal(probe.commands[50:100], [[.3, .3]]*50)
        np.testing.assert_array_equal(probe.commands[100:150], [[.15, .15]]*50)
        np.testing.assert_array_equal(probe.commands[150:200], [[0., 0.]]*50)
        self.assertFalse(row["success"])
        self.assertEqual(run.replay(FakeProbe(), row, self.case), 0.)

    def test_immediate_delivery_ignores_wall_delay_for_physics_only(self):
        requests = ScriptedRequest([450_000_000]*3)
        probe = FakeProbe()
        row = run.episode(probe, None, None, self.case, job("immediate", 0),
                          releases=3, request_fn=requests)
        self.assertEqual(requests.calls, 3)
        self.assertEqual([p["status"] for p in row["plans"]], ["on_time"]*3)
        self.assertEqual([p["installed_tick"] for p in row["plans"]], [0, 100, 200])
        self.assertTrue(all(p["wall_ns"] == 450_000_000 for p in row["plans"]))
        self.assertTrue(all(p["effective_duration_ns"] == 0 for p in row["plans"]))
        self.assertEqual(probe.commands[0], [.1, .1])
        self.assertEqual(run.replay(FakeProbe(), row, self.case), 0.)

    def test_late_request_skips_busy_releases_and_expires_initial_queue(self):
        requests = ScriptedRequest([450_000_000, 1_000_000])
        probe = FakeProbe()
        row = run.episode(probe, None, None, self.case, job(), releases=4, request_fn=requests)
        self.assertEqual(requests.calls, 2)
        self.assertEqual([p["status"] for p in row["plans"]], ["late", "busy", "busy", "on_time"])
        self.assertNotIn("wall_ns", row["plans"][1])
        self.assertNotIn("requested_x0", row["plans"][2])
        np.testing.assert_array_equal(probe.commands[:100], [[.2, .2]]*100)
        np.testing.assert_array_equal(probe.commands[100:301], [[0., 0.]]*201)
        self.assertEqual(probe.commands[301], [.1, .1])
        self.assertEqual(run.replay(FakeProbe(), row, self.case), 0.)

    def test_deadline_equality_is_on_time_and_queue_age_is_preserved(self):
        requests = ScriptedRequest([100_000_000], queue=[[.1, .1], [.3, .3]])
        probe = FakeProbe()
        row = run.episode(probe, None, None, self.case, job(budget=100),
                          releases=1, request_fn=requests)
        self.assertEqual(row["plans"][0]["status"], "on_time")
        self.assertEqual(row["plans"][0]["installed_tick"], 50)
        np.testing.assert_array_equal(probe.commands[:50], [[.2, .2]]*50)
        np.testing.assert_array_equal(probe.commands[50:], [[.3, .3]]*50)
        self.assertEqual(run.replay(FakeProbe(), row, self.case), 0.)

    def test_replay_rejects_state_command_and_timer_tampering(self):
        original = run.episode(FakeProbe(), None, None, self.case, job(), releases=2,
                               request_fn=ScriptedRequest([5_000_000]*2))
        mutations = (
            lambda r: r["initial"]["observation"].__setitem__(0, 9.),
            lambda r: r["plans"][0].__setitem__("installed_tick", 4),
            lambda r: r["plans"][0].__setitem__("completed_ns", 9),
            lambda r: r["plans"][0]["queue"][0].__setitem__(0, .2),
            lambda r: r["plans"][1]["observation"].__setitem__(0, 3.),
            lambda r: r.__setitem__("success", not r["success"]),
        )
        for mutate in mutations:
            row = json.loads(json.dumps(original))
            mutate(row)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                run.replay(FakeProbe(), row, self.case)

    def test_request_rejects_out_of_bound_commands_without_clipping(self):
        ctl = Mock()
        ctl.plan.return_value = dict(T=2, queue=np.array([[.76, .1], [.1, .1]]))
        from experiments.scout_settle.guidance import SettlingGuidance
        obs = np.array([*self.case["pose"], *self.case["wheel_speeds_mps"]])
        result = run.request(ctl, make_template(), SettlingGuidance(), obs)
        self.assertIn("error", result)
        self.assertNotIn("queue", result)
        self.assertEqual(ctl.plan.call_count, 1)
        self.assertGreater(result["wall_ns"], 0)

    def test_no_timing_starts_without_explicit_idle_confirmation(self):
        with self.assertRaises(ValueError):
            run.resource_gate(False)


@skipUnless(os.environ.get("SCOUT_MODEL"), "SCOUT_MODEL enables development-only MuJoCo smoke")
class NativeSmokeTests(TestCase):
    def test_initial_candidates_cover_all_development_strata(self):
        from dataclasses import replace
        from experiments.scout_settle.guidance import SettlingGuidance
        template=make_template()
        controllers={m:Controller(template,m,24 if m=="fixed" else None) for m in design.METHODS}
        probe=Probe(os.environ["SCOUT_MODEL"])
        selected=[c for c in design.cases(design.build_design(),"development") if c["replicate"]==0]
        self.assertEqual(len({c["stratum"] for c in selected}),12)
        for case in selected:
            with self.subTest(stratum=case["stratum"]):
                probe.reset(case)
                x=SettlingGuidance()(probe.observe())
                checked=audit_input(replace(template,x0=x),24,controllers)
                self.assertTrue(checked["passed"],checked["checks"])
                self.assertEqual(checked["status"],"matched_plans")

    def test_three_arms_replay_point_six_seconds_from_moving_development_start(self):
        case = moving_development_case()
        self.assertEqual(case["split"], "development")
        self.assertGreater(case["speed_mps"], 0.)
        template = make_template()
        controllers = {m: Controller(template, m, 24 if m == "fixed" else None)
                       for m in design.METHODS}
        probe = Probe(os.environ["SCOUT_MODEL"])
        rows = {}
        for method, ctl in controllers.items():
            row = run.episode(probe, ctl, template, case, job("immediate", 0, method), releases=3)
            self.assertEqual(row["physics_ticks"], 300)
            self.assertTrue(row["completed"], row["physics_failure"])
            self.assertTrue(all(p["status"] == "on_time" for p in row["plans"]))
            np.testing.assert_allclose(row["initial"]["observation"][3:], [.2, .2],
                                       rtol=0, atol=1e-12)
            self.assertEqual(run.replay(probe, json.loads(json.dumps(row)), case), 0.)
            rows[method] = row
        for full, paces in zip(rows["full"]["plans"], rows["paces"]["plans"], strict=True):
            self.assertEqual((full["T"], full["J"]), (paces["T"], paces["J"]))
            self.assertEqual(full["queue"], paces["queue"])
        first = rows["full"]["plans"][0]
        from dataclasses import replace
        checked = audit_input(replace(template, x0=np.array(first["requested_x0"])), 24, controllers)
        self.assertTrue(checked["passed"], checked["checks"])
        self.assertGreater(checked["x0"][2], 0.)

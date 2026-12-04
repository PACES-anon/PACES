"""Independent regression checks for the new execution/scheduling interface."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.scout_actuation import run
from experiments.scout_actuation.plant import Probe, Reference, TICK_NS
from experiments.scout_fixed_mpc.plant import Probe as OriginalProbe
from experiments.scout_fixed_mpc.run import episode as original_episode
from experiments.scout_mujoco import planner


MODEL = Path('build/reviewer-live-deps/scout/plant/model.xml')
CASE = dict(case_id='synthetic', split='development', stratum='synthetic',
            distance='near', side='left', speed_mps=.2,
            pose=[-.5, .2, .1], wheel_speeds_mps=[.2, .2])
JOB = dict(case_id='synthetic', method='fixed', horizon=12, budget_ms=100,
           order='primary', interface='step', phase='immediate')


def synthetic_request(controller, template, guidance, observation):
    x = guidance(observation)
    return dict(requested_x0=x.tolist(), guidance_phase=guidance.phase,
                queue=[[.3, -.1], [.1, -.15], [0., 0.]],
                T=3, J=1., wall_ns=0, cpu_ns=0)


class FakeProbe:
    """Tiny deterministic execution plant; it never stands in for real physics."""
    def __init__(self, control_ns=0):
        self.duration = control_ns
        self.robot = SimpleNamespace(radius=1., _drives=np.arange(4),
                                     data=SimpleNamespace(ctrl=np.zeros(4)))

    def reset(self, case):
        self.tick = 0
        self.robot.data.ctrl[:] = np.repeat(case['wheel_speeds_mps'], 2)
        self.initial = dict(ctrl=self.robot.data.ctrl.tolist())
        self.control_wall_ns, self.control_cpu_ns, self.commands = [], [], []
        self.control_overruns = self.control_skipped = 0

    def observe(self):
        return np.array([-.5, .2, .1, .2, .2])

    def control(self, reference, interface, recorded_ns=None, skip=False):
        elapsed = (self.duration[self.tick] if isinstance(self.duration, dict)
                   and self.tick in self.duration else
                   0 if isinstance(self.duration, dict) else self.duration)
        if skip:
            elapsed = 0
            self.control_skipped += 1
        if recorded_ns is not None:
            elapsed = recorded_ns[0]
        self.control_wall_ns.append(elapsed)
        self.control_cpu_ns.append(elapsed)
        command = np.repeat(reference.command(self.tick, interface), 2)
        return command, elapsed, None

    def physical_step(self, command, prediction=None):
        self.robot.data.ctrl[:] = command
        self.commands.append(list(command))
        self.tick += 1

    def result(self, planning_ok=True):
        return dict(ending={k: 0. for k in run.LIMITS},
                    commands=self.commands, control_overruns=self.control_overruns,
                    control_skipped=self.control_skipped)


class ReferenceTests(unittest.TestCase):
    def test_recovered_knots_and_delayed_installation_age(self):
        wheels = np.array([.2, -.1])
        accelerations = np.array([[.3, -.2], [-.1, .4], [0., -.3]])
        knots = [wheels]
        queue = []
        for a in accelerations:
            queue.append(knots[-1]+planner.DT/(1-planner.RETENTION)*a)
            knots.append(knots[-1]+planner.DT*a)
        reference = Reference(queue, wheels, 17)
        np.testing.assert_allclose(reference.states, knots, atol=1e-16, rtol=0.)
        np.testing.assert_allclose(reference.command(17+49, 'feedback'), knots[1], atol=1e-16)
        np.testing.assert_allclose(reference.command(17+74, 'feedback'),
                                   (knots[1]+knots[2])/2, atol=1e-16)
        np.testing.assert_array_equal(reference.command(17+74, 'step'), queue[1])
        np.testing.assert_array_equal(reference.command(17+150, 'feedback'), [0., 0.])
        with self.assertRaises(ValueError):
            reference.command(16, 'step')

    def test_service_slot_conserves_work_and_records_within_slot_completion(self):
        self.assertEqual(run.service_slot(3_000_000, 500_000, 0),
                         (1_500_000, 0, None))
        self.assertEqual(run.service_slot(1_000_000, 500_000, 0),
                         (0, 0, 1_500_000))
        self.assertEqual(run.service_slot(1_000_000, 5_000_000, 0),
                         (1_000_000, 3_000_000, None))
        self.assertEqual(run.service_slot(1_000_000, 0, 3_000_000),
                         (1_000_000, 1_000_000, None))
        self.assertEqual(run.service_slot(1_000_000, 0, 1_000_000),
                         (0, 0, TICK_NS))
        self.assertEqual(run.service_slot(None, 3_000_000, 0),
                         (None, 1_000_000, None))

    def test_overrun_holds_old_motor_command_and_replay_reuses_exact_timers(self):
        probe = FakeProbe({0: 2_100_000})
        job = JOB | dict(phase='measured')
        with patch.object(run, 'request', side_effect=synthetic_request):
            original = run.episode(probe, None, None, CASE, job, releases=2)
        self.assertEqual(original['control_overruns'], 1)
        self.assertEqual(original['control_skipped'], 1)
        self.assertEqual(original['commands'][0], [.2]*4)
        self.assertEqual(original['commands'][1], [.2]*4)
        self.assertEqual(original['commands'][2], [.3, .3, -.1, -.1])
        replay = run.episode(FakeProbe(999_999_999), None, None, CASE, job,
                             replay_row=original, releases=2)
        self.assertEqual(original, replay)
        modified = deepcopy(original)
        modified['control_wall_ns'][0] = 0
        modified['control_cpu_ns'][0] = 0
        with self.assertRaisesRegex(ValueError, 'replay differs'):
            run.episode(FakeProbe(), None, None, CASE, job, replay_row=modified, releases=2)

    def test_busy_release_follows_remaining_service_and_late_plan_is_not_installed(self):
        def slow_request(*args):
            return synthetic_request(*args) | dict(wall_ns=250_000_000)
        with patch.object(run, 'request', side_effect=slow_request), \
             patch.object(run.time, 'perf_counter_ns', side_effect=[0,250_000_000,400_000_000,650_000_000]):
            row = run.episode(FakeProbe(), None, None, CASE,
                              JOB | dict(phase='measured'), releases=3)
        self.assertEqual([p['status'] for p in row['plans']], ['late', 'busy', 'unfinished'])
        self.assertEqual(row['plans'][0]['modeled_duration_ns'], 250_000_000)
        self.assertTrue(all('installed_tick' not in p for p in row['plans']))
        self.assertTrue(all(c == [0.]*4 for c in row['commands'][100:]))


@unittest.skipUnless(MODEL.exists(), 'prepare the pinned Scout model first')
class PhysicalRegressionTests(unittest.TestCase):
    def test_zero_delay_step_recovers_old_physics_and_cost_exactly(self):
        old_probe, probe = OriginalProbe(MODEL), Probe(MODEL)
        old_job = {k:v for k,v in JOB.items() if k != 'interface'}
        old = original_episode(old_probe, None, None, CASE, old_job,
                               releases=2, request_fn=synthetic_request)
        with patch.object(run, 'request', side_effect=synthetic_request):
            new = run.episode(probe, None, None, CASE, JOB, releases=2)
        fields = ('initial','ending','execution_cost','settled_s','restricted_settle_s',
                  'applied_command_excess','max_wheel_speed_excess','max_wheel_acceleration_excess',
                  'physics_trace_sha256','physics_ticks','last_observation','final_qpos','final_qvel','success')
        for field in fields:
            with self.subTest(field=field):
                self.assertEqual(new[field], old[field])
        for actual, expected in zip(new['plans'], old['plans']):
            for field in ('cycle','release_ns','observation','requested_x0','guidance_phase',
                          'T','J','queue','status','installed_tick'):
                self.assertEqual(actual[field], expected[field])
        # Encoding intentionally changes from 2 to 4 motor coordinates.
        self.assertNotEqual(new['applied_trace_sha256'], old['applied_trace_sha256'])
        repeated = run.episode(Probe(MODEL), None, None, CASE, JOB,
                              replay_row=new, releases=2)
        self.assertEqual(new, repeated)

    def test_four_wheel_cost_penalizes_differential_corrections(self):
        probe = Probe(MODEL)
        probe.reset(CASE)
        before = probe.observe()
        command = np.array([.2, .4, -.1, -.3])
        side = command.reshape(2,2).mean(axis=1)
        expected = probe.dt*(probe.stage_cost(before, side)
                            + .5*.035*(.5*float(command@command)-float(side@side)))
        probe.physical_step(command)
        self.assertEqual(probe.cost, expected)
        self.assertGreater(probe.cost, probe.dt*probe.stage_cost(before, side))


if __name__ == '__main__':
    unittest.main()

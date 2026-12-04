"""Exercise the deadline scheduler's boundary cases with deterministic artificial timings."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np

from . import closed_loop as loop


class TracePlant:
    """Record each physics tick's applied pair of wheel commands."""

    dt = .002

    def reset(self, x, y, yaw):
        self.state = np.array([x, y, yaw, 0., 0.])
        self.commands = []

    def observe(self):
        return self.state.copy()

    def step(self, command, count):
        left, right = command
        self.commands.extend([(left, right)] * count)
        self.state[0] += self.dt * count * (left + right) / 2
        self.state[3:] = command

    def body_speed(self):
        return abs(float(np.mean(self.state[3:])))

    def body_yaw_rate(self):
        return self.state[4] - self.state[3]


class Scheduling(unittest.TestCase):
    def test_release_deadline_busy_age_and_expiry(self):
        for budget in (50, 100):
            with self.subTest(budget=budget):
                deadline = budget * 1_000_000
                first, second = (.1, .2), (.3, .4)
                queue = [first, second]
                # The long late request skips the next release. After the zero-latency
                # delivery, one failed request leaves a fully expired queue in place.
                events = itertools.cycle([
                    dict(wall_ns=deadline, queue=queue),
                    dict(wall_ns=deadline + 1, queue=queue),
                    dict(wall_ns=loop.old.PERIOD_NS + 1, queue=queue),
                    dict(wall_ns=0, queue=queue),
                    dict(wall_ns=5_000_000, error="injected"),
                    dict(wall_ns=1, queue=queue),
                ])
                plant = TracePlant()
                with patch.object(loop, "measured_request", side_effect=events):
                    record = loop.episode(plant, None, None, loop.SEEDS[0], budget, "full")
                logs = record["plans"]
                self.assertEqual([p["status"] for p in logs[:7]],
                                 ["on_time", "late", "late", "busy", "on_time", "error", "on_time"])
                due = deadline // 2_000_000
                self.assertEqual(logs[0]["installed_tick"], due)
                self.assertEqual(logs[4]["installed_tick"], 400)
                self.assertEqual(logs[6]["installed_tick"], 601)
                zero = (0., 0.)
                expected = [zero] * due + [first] * (50 - due) + [second] * 50
                expected += [zero] * 300 + [first] * 50 + [second] * 50
                expected += [zero] * 101 + [first] * 49 + [second] * 50
                self.assertEqual(plant.commands[:700], expected)
                replay = TracePlant()
                self.assertLessEqual(loop.verify_episode(replay, record), 1e-8)
                self.assertEqual(plant.commands, replay.commands)


if __name__ == "__main__":
    unittest.main()

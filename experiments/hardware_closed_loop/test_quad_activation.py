"""Fixed-activation timing, queue origin and audit checks on a deterministic clock."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from . import quad_board_loop as loop
from . import quad_prefix_audit


class Clock:
    def __init__(self):
        self.now = 0
        self.skip_ns = None

    def monotonic_ns(self):
        return self.now

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)
        if self.now == self.skip_ns:
            self.now += loop.design.TICK_NS


class Executor:
    def __init__(self, clock):
        self.clock = clock
        self.count = 0

    def submit(self, function, worker, payload):
        index = self.count
        self.count += 1
        begin = self.clock.now
        elapsed = 110_000_000 if index == 2 else 12_000_000
        ready = begin + elapsed
        motor = loop.model.MID + .01 * (1 + index)
        # Unequal control slots detect advancing a queue from the wrong origin.
        queue = np.stack([motor + .002 * j for j in range(30)])
        record = dict(T=30, queue=queue.tolist(), raw_controls=(queue-loop.model.MID).tolist(),
                      states=[payload["state"]], independent_queue_check=True, wall_ns=elapsed)

        class Future:
            def done(future):
                return self.clock.now >= ready

            def result(future):
                return begin, ready, dict(record=record, rpc_roundtrip_ns=elapsed)
        return Future()


def plant(x, wrench):
    after = x.copy()
    after[2] += .001 * wrench[0]
    return after


class ActivationTest(unittest.TestCase):
    def test_fixed_deadlines_and_held_motor(self):
        for deadline in (50, 100):
            with self.subTest(deadline=deadline):
                clock = Clock()
                # Miss the second switch exactly; the prior queue stays active.
                clock.skip_ns = 100_000_000 + 200_000_000 + deadline * 1_000_000
                with patch.object(loop, "time", clock):
                    result = loop.episode(None, plant, {"state": loop.backend.GOAL},
                                          Executor(clock), deadline, queue_timing="fixed_activation")
                checked = loop.verify(result, plant)
                self.assertTrue(checked["online_loop_observed"])
                self.assertEqual(checked["release_status"], {"consumed": 18, "late": 1, "missed_activation": 1})
                first = result["plans"][0]
                self.assertEqual(first["first_consumed_tick"], deadline // 5)
                self.assertEqual(result["ticks"][deadline // 5]["slot"], 0)
                self.assertNotEqual(first["planner_state"], first["state"])
                # Change the solver record along with its alleged input. Replaying
                # the incumbent from the actually observed state must still fail.
                false_input = deepcopy(result)
                p = false_input["plans"][2]
                p["planner_state"] = np.zeros(12).tolist()
                p["record"]["states"][0] = p["planner_state"]
                with self.assertRaisesRegex(ValueError, "projected planner input"):
                    quad_prefix_audit.audit(false_input, plant)
                false_consumption = deepcopy(result)
                false_consumption["ticks"][deadline // 5]["slot"] = 1
                with self.assertRaisesRegex(ValueError, "incumbent slot"):
                    quad_prefix_audit.audit(false_consumption, plant)


if __name__ == "__main__":
    unittest.main()

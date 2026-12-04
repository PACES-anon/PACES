"""Shared executor intervention, provenance isolation and physical replay."""

import gzip
import hashlib
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from experiments.orbital_fast import design, dispatch_run, run


@contextmanager
def binding(module, name, value):
    previous = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, previous)


class DispatchRunTests(unittest.TestCase):
    def test_fresh_input_is_nominal_and_older_feedback_is_unchanged(self):
        model = design.model()
        x = np.asarray(design.original.X0)
        first = np.array([1.0, -0.9683966770991111, 0.0])
        queue = {
            "slot": 0,
            "horizon": 2,
            "inputs": [first.tolist(), [0.2, 0.1, 0.0]],
            "states": [x.tolist(), (model["A"] @ x + model["B"] @ first).tolist()],
        }
        a, _ = run.transition(model, 0.015)
        actual = a @ x
        original = run.command
        old_fresh, _ = original(model, queue, 0, actual, 0.015)
        old_older, old_kind = original(model, queue, 1, actual, 0.015)
        with dispatch_run.dispatch_context():
            fresh, fresh_kind = run.command(model, queue, 0, actual, 0.015)
            older, kind = run.command(model, queue, 1, actual, 0.015)
            empty, empty_kind = run.command(model, None, 0, actual)
            expired, expired_kind = run.command(model, queue, 2, actual)
        self.assertGreater(old_fresh[0], 1 + run.CONSTRAINT_TOL)
        np.testing.assert_array_equal(fresh, first)
        self.assertGreater(np.linalg.norm(fresh - np.clip(old_fresh, -1, 1)), 1e-4)
        np.testing.assert_array_equal(older, old_older)
        self.assertEqual((fresh_kind, kind), ("fresh_nominal", old_kind))
        self.assertEqual((empty_kind, expired_kind), ("empty", "expired"))
        np.testing.assert_array_equal(empty, np.zeros(3))
        np.testing.assert_array_equal(expired, np.zeros(3))
        self.assertIs(run.command, original)

    def test_nested_bindings_and_exception_restore_functions_and_manifest(self):
        original_command, original_sources = run.command, run.sources
        original_manifest = run.sources()
        path = Path(dispatch_run.__file__).resolve()
        key = str(path.relative_to(path.parents[2]))
        with (
            self.assertRaisesRegex(RuntimeError, "test interruption"),
            dispatch_run.dispatch_context(),
        ):
            outer_command, outer_sources = run.command, run.sources
            expected = {
                **original_manifest,
                key: hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            self.assertEqual(run.sources(), expected)
            with dispatch_run.dispatch_context():
                self.assertEqual(run.sources(), expected)
            self.assertIs(run.command, outer_command)
            self.assertIs(run.sources, outer_sources)
            raise RuntimeError("test interruption")
        self.assertIs(run.command, original_command)
        self.assertIs(run.sources, original_sources)
        self.assertEqual(run.sources(), original_manifest)

    def test_full_validation_schedule_and_observed_stream_label(self):
        metadata = dispatch_run.policy_metadata()
        jobs = run.schedule(design.cases("all"), dispatch_run.METHODS)
        self.assertEqual(len(jobs), 192)
        self.assertEqual(metadata["selected_expected_episodes"], 192)
        self.assertEqual(metadata["full_campaign_expected_episodes"], 192)
        self.assertEqual(len(metadata["validation_case_ids"]), 24)
        self.assertEqual({job[3] for job in jobs}, {50, 100})
        self.assertEqual({job[2] for job in jobs}, {"atcs", "screen"})
        self.assertEqual(
            [job[1:] for job in jobs[:96]], [job[1:] for job in jobs[96:]][::-1]
        )
        self.assertIn("Previously observed", metadata["validation_role"])
        self.assertIn("not an independent holdout", metadata["validation_role"])
        self.assertFalse(metadata["latency_is_injected"])

    def test_measure_records_policy_even_when_frozen_runner_is_interrupted(self):
        old_command, old_sources = run.command, run.sources

        def interrupted(folder, **kwargs):
            self.assertEqual(kwargs["methods"], ("atcs", "screen"))
            self.assertEqual(kwargs["cohort"], "all")
            self.assertIsNot(run.command, old_command)
            self.assertTrue((folder / "execution_policy.json").exists())
            run.write_json(folder / "protocol.json", {"sources_sha256": run.sources()})
            raise RuntimeError("interrupted")

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with (
                binding(run, "measure", interrupted),
                self.assertRaisesRegex(RuntimeError, "interrupted"),
            ):
                dispatch_run.measure(folder)
            protocol = json.loads((folder / "protocol.json").read_text())
            self.assertEqual(protocol["execution_policy"], "fresh_nominal")
            with dispatch_run.dispatch_context():
                self.assertTrue(run.verify_sources(folder)["match"])
            with self.assertRaisesRegex(ValueError, "source/input mismatch"):
                run.verify_sources(folder)
        self.assertIs(run.command, old_command)
        self.assertIs(run.sources, old_sources)

    def test_physical_replay_uses_wrapper_source_and_same_raw_commands(self):
        # A single original stream is an integration fixture, not a timing result.
        # Inject a fixed delay only in the fixture; production measure never does.
        original_propose = run.propose

        def proposal(*args):
            row, plan = original_propose(*args)
            row["elapsed_ns"], row["latency_ms"] = 15_000_000, 15.0
            return row, plan

        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with dispatch_run.dispatch_context():
                with binding(run, "propose", proposal):
                    row = run.episode(
                        design.cases("original")[0],
                        "screen",
                        50,
                        "primary",
                        run.make_planner("screen"),
                    )
                protocol = {
                    **dispatch_run.policy_metadata(),
                    "methods": list(dispatch_run.METHODS),
                    "sources_sha256": run.sources(),
                    "selected_expected_episodes": 1,
                    "integration_fixture": True,
                }
                run.write_json(folder / "protocol.json", protocol)
            with gzip.open(folder / "episodes.jsonl.gz", "wt") as f:
                f.write(json.dumps(row) + "\n")
            replay = dispatch_run.verify(folder)
            self.assertEqual(replay["episodes"], 1)
            self.assertEqual(replay["peak_normalized_state_error"], 0.0)
            self.assertTrue(replay["source_verification"]["match"])
            self.assertEqual(replay["execution_policy"], "fresh_nominal")
            self.assertEqual(row["input_violating_segments"], 0)
            protocol["selected_expected_episodes"] = 8
            run.write_json(folder / "protocol.json", protocol)
            with self.assertRaisesRegex(ValueError, "declared episode count"):
                dispatch_run.verify(folder)


if __name__ == "__main__":
    unittest.main()

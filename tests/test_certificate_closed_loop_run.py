"""Census, failure retention and immutable-factory contracts; no native solving."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.certificate_closed_loop import factory, run


class ScheduleTests(unittest.TestCase):
    def test_formal_and_smoke_census(self):
        inputs = run.read(run.INPUTS)
        immediate = run.tasks_for(inputs, "immediate")
        measured = run.tasks_for(inputs, "measured")
        smoke = run.tasks_for(inputs, "smoke", True)
        self.assertEqual((len(immediate), len(measured), len(smoke)), (192, 768, 32))
        self.assertEqual(sum(map(len, (immediate, measured))) * run.design.RELEASES, 19200)
        self.assertEqual({t["cohort"] for t in immediate + measured}, {"retained"})
        self.assertEqual(len({t["start_id"] for t in immediate}), 24)
        self.assertEqual(len({t["start_id"] for t in smoke}), 2)
        self.assertEqual({t["cohort"] for t in smoke}, {"development"})
        self.assertEqual({t["phase"] for t in smoke}, {"primary"})
        self.assertEqual({t["budget_ms"] for t in smoke}, {50, 100})
        for phase in run.design.PHASES:
            for budget in run.design.BUDGETS:
                for mode in run.MODES:
                    self.assertEqual(sum(t["phase"] == phase and t["budget_ms"] == budget and t["mode"] == mode
                                         for t in measured), 48)

    def test_reverse_preserves_every_case(self):
        rows = run.tasks_for(run.read(run.INPUTS), "measured")
        a = [{k: v for k, v in t.items() if k != "phase"} for t in rows if t["phase"] == "primary"]
        b = [{k: v for k, v in t.items() if k != "phase"} for t in rows if t["phase"] == "reverse"]
        self.assertEqual(a, b[::-1])

    def test_smoke_cannot_be_formal(self):
        with self.assertRaises(ValueError):
            run.tasks_for(run.read(run.INPUTS), "measured", True)


class FactoryTests(unittest.TestCase):
    def test_arm_routes_and_full_declaration(self):
        config = run.declaration()["config"]
        original = deepcopy(config)
        for mode, backend in factory.SEARCH_MODES.items():
            active = SimpleNamespace(metadata={})
            with patch.object(factory.budget, "make_controller", return_value=active) as call:
                self.assertIs(factory.make_controller(mode, config, Path("generated")), active)
                call.assert_called_once_with(backend, config, Path("generated"))
            self.assertEqual(active.metadata["closed_loop_arm"], mode)
            self.assertEqual(active.metadata["closed_loop_config"], original)
        with patch.object(factory.strict, "make_controller", return_value=SimpleNamespace(metadata={})) as call:
            factory.make_controller("fixed_refined", config, Path("generated"))
            call.assert_called_once_with("fixed_refined", original, Path("generated"))
        self.assertEqual(config, original)
        with self.assertRaises(ValueError):
            factory.make_controller("unknown", config, Path("generated"))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.directory = self.root / "immediate"
        self.directory.mkdir()
        run.write(self.root / "registration.json", {"test": True})
        task = {"mode": "paces", "case_id": "test_nominal", "phase": "primary", "budget_ms": 0}
        self.registration = {"schedules": {"immediate": [task]}, "declaration": {"config": {"unchanged": True}}}
        self.episode = task | {"candidate": "paces", "kind": "immediate", "config": {"unchanged": True},
                              "plans": [{"cycle": 0, "release_tick": 0}], "exit": {"reason": "ground"}, "success": False}
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def save(self, rows=None):
        rows = [self.episode] if rows is None else rows
        path = self.directory / "episodes-000.jsonl.gz"
        with gzip.open(path, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        run.write(self.directory / "manifest.json", {
            "archives": [{"file": path.name, "episodes": len(rows), "sha256": run.digest(path)}],
            "episodes": len(rows), "expected_episodes": 1,
            "registration_sha256": run.digest(self.root / "registration.json")})

    def test_failed_episode_keeps_full_scheduled_denominator(self):
        result = run.check_episode_census(self.directory, self.registration)
        self.assertTrue(result["complete"])
        self.assertEqual(result["scheduled_releases"], 20)
        self.assertEqual(result["observed_releases"], 1)
        self.assertEqual(result["unissued_after_exit"], 19)

    def test_missing_release_without_exit_rejected(self):
        self.episode["exit"] = None
        self.save()
        with self.assertRaises(ValueError):
            run.check_episode_census(self.directory, self.registration)

    def test_extra_missing_or_modified_shards_rejected(self):
        extra = self.directory / "episodes-001.jsonl.gz"
        extra.write_bytes(b"unused")
        with self.assertRaises(ValueError):
            list(run.load_episodes(self.directory))
        extra.unlink()
        path = self.directory / "episodes-000.jsonl.gz"
        original = path.read_bytes()
        path.write_bytes(original + b"modified")
        with self.assertRaises(ValueError):
            list(run.load_episodes(self.directory))
        path.unlink()
        with self.assertRaises(ValueError):
            list(run.load_episodes(self.directory))

    def test_duplicate_episode_and_changed_clock_rejected(self):
        self.save([self.episode, self.episode])
        with self.assertRaises(ValueError):
            run.check_episode_census(self.directory, self.registration)
        self.episode["plans"][0]["release_tick"] = 1
        self.save()
        with self.assertRaises(ValueError):
            run.check_episode_census(self.directory, self.registration)

    def test_config_changed_rejected(self):
        self.episode["config"] = {"unchanged": False}
        self.save()
        with self.assertRaises(ValueError):
            run.check_episode_census(self.directory, self.registration)


class ReplayTests(unittest.TestCase):
    def test_read_only_replay_uses_same_function_without_global_mutation(self):
        calls = []
        # A minimal stand-in with the same final-write pattern as the frozen verifier.
        scope = {"write": lambda path, value: calls.append((path, value))}
        exec("def verify(hop, out):\n value={'verified':True,'complete':True}\n write(out/'verification.json',value)\n return value\n", scope)
        original = scope["write"]
        with patch.object(run.development, "verify", scope["verify"]):
            result = run.replay_cohort(Path("hop"), Path("data"), save=False)
            self.assertEqual(result, {"verified": True, "complete": True})
            self.assertEqual(calls, [])
            self.assertIs(scope["write"], original)
            run.replay_cohort(Path("hop"), Path("data"))
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()

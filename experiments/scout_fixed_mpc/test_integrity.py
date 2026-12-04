"""Reject changed sources, incomplete cohorts and unsupported selection claims.

All archives here are synthetic temporary contract fixtures, deleted after each
test. No planner, simulator, performance run or robot command is executed.
"""

from contextlib import ExitStack
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import design, report, run


class ArchiveIntegrityTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.design_path = self.root / "inputs.json"
        self.registration = self.root / "registration.json"
        self.frozen = design.write_design(self.design_path)
        self.case_map = {row["case_id"]: row for row in self.frozen["cases"]}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, "sources", return_value={"fixture.py": "frozen-source"}))
        stack.enter_context(patch.object(run, "make_template", return_value=object()))
        stack.enter_context(patch.object(run, "model_key", return_value="frozen-model"))
        run.registry(self.registration, self.design_path)

    def rows(self, phase, selection=None):
        rows = []
        for job in design.schedule(self.frozen, phase, selection):
            case = self.case_map[job["case_id"]]
            horizon = job["horizon"] or 17
            rows.append(job | {key: case[key] for key in (
                "split", "stratum", "distance", "side", "speed_mps")}
                | dict(phase=phase, scheduled_releases=40, success=True,
                       completed=True, settled_s=1.0 + abs(horizon-17)*.01,
                       restricted_settle_s=1.0 + abs(horizon-17)*.01,
                       execution_cost=2.0 + abs(horizon-17)*.02))
        return rows

    def archive(self, name, phase, rows, selection=None):
        path = self.root / name
        path.mkdir(exist_ok=True)
        with gzip.open(path / run.RAW, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        meta = dict(phase=phase, selection=selection,
                    registration_sha256=run.digest(self.registration),
                    archive_sha256=run.digest(path / run.RAW))
        run.save(path / "protocol.json", meta)
        # This fixture stands in for a successful physics audit; the tests
        # exercise downstream binding, not the correctness of the fake metrics.
        run.save(path / "verification.json", dict(passed=True,
                 archive_sha256=meta["archive_sha256"]))
        return path

    def selected_fixture(self):
        development_rows = self.rows("development")
        development = self.archive("development", "development", development_rows)
        selected = report.select_horizon(development_rows, self.frozen)
        self.assertEqual(selected["selected_horizon"], 17)
        selected.update(development_archive=str(development),
                        development_archive_sha256=run.digest(development/run.RAW),
                        registration_sha256=run.digest(self.registration))
        test = self.archive("immediate", "immediate", self.rows("immediate", selected), selected)
        return development_rows, development, selected, test

    def test_changed_source_is_rejected_before_archive_use(self):
        run.check_registration(self.registration, self.design_path)
        with patch.object(run, "sources", return_value={"fixture.py": "changed-source"}):
            with self.assertRaisesRegex(ValueError, "registration changed"):
                run.check_registration(self.registration, self.design_path)

    def test_metadata_changes_are_rejected_even_with_refreshed_raw_hash(self):
        original = self.rows("development")
        for field, value in (("phase", "measured"), ("split", "test"),
                             ("stratum", "unregistered"), ("distance", "far"),
                             ("side", "right"), ("speed_mps", 0.4),
                             ("scheduled_releases", 39)):
            with self.subTest(field=field):
                rows = deepcopy(original)
                self.assertNotEqual(rows[0][field], value)
                rows[0][field] = value
                path = self.archive("metadata", "development", rows)
                with self.assertRaisesRegex(ValueError, "phase, population or denominator"):
                    run.load_archive(path, self.design_path, self.registration)

    def test_missing_or_reordered_episode_cannot_be_a_complete_campaign(self):
        rows = self.rows("development")
        for changed in (rows[:-1], [rows[1], rows[0], *rows[2:]]):
            path = self.archive("census", "development", changed)
            with self.assertRaisesRegex(ValueError, "census/order"):
                run.load_archive(path, self.design_path, self.registration)

    def test_embedded_selection_rechecks_actual_development_archive(self):
        rows, development, selection, test = self.selected_fixture()
        run.load_archive(test, self.design_path, self.registration)
        # Preserve cohort metadata and refresh both declared dev hashes; the
        # test selection must still reject a different actual development log.
        rows[0]["execution_cost"] += .1
        self.archive("development", "development", rows)
        with self.assertRaisesRegex(ValueError, "development evidence"):
            run.load_archive(test, self.design_path, self.registration)

    def test_selected_horizon_must_reproduce_even_when_test_schedule_agrees(self):
        _, _, selection, _ = self.selected_fixture()
        selection["selected_horizon"] = 27
        path = self.archive("changed-choice", "immediate", self.rows("immediate", selection), selection)
        with self.assertRaisesRegex(ValueError, "selection does not reproduce"):
            run.load_archive(path, self.design_path, self.registration)

    def test_changed_frontier_and_failed_development_audit_are_rejected(self):
        _, development, selection, _ = self.selected_fixture()
        changed = deepcopy(selection)
        changed["frontier"][0]["successes"] = 0
        path = self.archive("changed-frontier", "immediate", self.rows("immediate", changed), changed)
        with self.assertRaisesRegex(ValueError, "selection does not reproduce"):
            run.load_archive(path, self.design_path, self.registration)
        run.save(development / "verification.json", dict(
            passed=False, archive_sha256=run.digest(development/run.RAW)))
        path = self.archive("failed-audit", "immediate", self.rows("immediate", selection), selection)
        with self.assertRaisesRegex(ValueError, "development evidence"):
            run.load_archive(path, self.design_path, self.registration)

    def test_portable_development_override_keeps_hash_and_selection_checks(self):
        _, development, selection, test = self.selected_fixture()
        relocated = self.root / "relocated"
        shutil.copytree(development, relocated)
        shutil.rmtree(development)
        _, _, rows = run.load_archive(test, self.design_path, self.registration,
                                     development_data=relocated)
        self.assertEqual(len(rows), 144)
        self.assertEqual(selection["selected_horizon"], 17)

    def test_changed_native_runtime_stops_before_output_or_simulation(self):
        _, development, selection, _ = self.selected_fixture()
        numerical = {name: "registered" for name in (
            "python", "numpy", "scipy", "clarabel", "mujoco")}
        numerical["native_sha256"] = {"clarabel.clarabel": "frozen-binary"}
        metadata = run.read(development / "protocol.json")
        metadata["runtime_before"] = numerical
        run.save(development / "protocol.json", metadata)
        selected_path = self.root / "selected.json"
        run.save(selected_path, selection)
        output = self.root / "must-not-start"
        args = SimpleNamespace(
            idle_confirmed=True, registration=self.registration,
            design=self.design_path, phase="measured", selection=selected_path,
            development_data=None, model=self.root / "unused-model", out=output,
        )
        for change in ("numpy", "native_sha256"):
            current = deepcopy(numerical)
            current[change] = "changed" if change == "numpy" else {"clarabel.clarabel": "changed-binary"}
            with self.subTest(change=change), \
                    patch.object(run.os, "sched_getaffinity", return_value={23}, create=True), \
                    patch.object(run, "runtime", return_value=current), \
                    patch.object(run, "Probe") as plant, \
                    patch.object(run, "Controller") as controller, \
                    patch.object(run, "episode") as episode:
                with self.assertRaisesRegex(ValueError, "same numerical/physics runtime"):
                    run.measure(args)
                plant.assert_not_called()
                controller.assert_not_called()
                episode.assert_not_called()
                self.assertFalse(output.exists())

    def test_formal_report_refuses_unverified_physics_before_writing(self):
        rows = self.rows("development")
        data = self.archive("development", "development", rows)
        run.save(data / "verification.json", dict(passed=False,
                 archive_sha256=run.digest(data/run.RAW)))
        output = self.root / "report"
        argv = ["scout-study", "report", "--design", str(self.design_path),
                "--registration", str(self.registration), "--data", str(data),
                "--out", str(output)]
        with patch.object(sys, "argv", argv), patch.object(report, "write_report") as writer:
            with self.assertRaisesRegex(ValueError, "Replay verification required"):
                run.main()
            writer.assert_not_called()
        self.assertFalse(output.exists())

    def test_raw_report_cli_is_not_an_unguarded_publication_entry(self):
        output = self.root / "unguarded-report"
        result = subprocess.run(
            [sys.executable, "-m", "experiments.scout_fixed_mpc.report",
             "--data", str(self.root / "absent.jsonl.gz"), "--out", str(output)],
            cwd=run.ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("scout_fixed_mpc.run report", result.stderr)
        self.assertFalse(output.exists())


class ResourceGateTests(TestCase):
    def test_shared_host_is_explicit_and_does_not_claim_idle(self):
        with patch.object(run.os,"sched_getaffinity",return_value={23},create=True):
            run.resource_gate(False,True)
            with self.assertRaisesRegex(ValueError,"exactly one"):
                run.resource_gate(True,True)

    def test_no_idle_confirmation_starts_no_controller_or_plant(self):
        with patch.object(run, "Probe") as plant, patch.object(run, "Controller") as controller, \
                patch.object(run, "check_registration") as registration:
            with self.assertRaisesRegex(ValueError, "idle-soar confirmation"):
                run.measure(SimpleNamespace(idle_confirmed=False))
            plant.assert_not_called()
            controller.assert_not_called()
            registration.assert_not_called()

    def test_idle_declaration_does_not_override_multi_cpu_affinity(self):
        with patch.object(run.os, "sched_getaffinity", return_value={23, 47}, create=True), \
                patch.object(run, "Probe") as plant, patch.object(run, "Controller") as controller:
            with self.assertRaisesRegex(ValueError, "single-CPU"):
                run.measure(SimpleNamespace(idle_confirmed=True))
            plant.assert_not_called()
            controller.assert_not_called()

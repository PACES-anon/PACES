"""Synthetic integrity tests for the untimed audit driver; no timing evidence."""
from copy import deepcopy
from dataclasses import dataclass
import gzip
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zlib

from scripts import scout_fixed_audit_parallel as audit


def fixture(count=3):
    queue = [[.1, .2], [0., 0.]]
    rows = [dict(case_id=f"start-{i}", method="full", budget_ms=50, order="primary",
                 scheduled_releases=40, plans=[dict(cycle=0, status="on_time",
                 requested_x0=[0.] * 6, T=2, J=1., queue=deepcopy(queue))]) for i in range(count)]
    jobs, _ = audit.make_jobs(rows)
    records = []
    for job in jobs:
        record = job["key"] | dict(passed=True, archive_return_equal=True, status="matched_plans",
            x0=job["requested_x0"], fixed_horizon=2, model_key="synthetic",
            checks=dict.fromkeys(audit.CHECKS, True),
            **{m: dict(T=2, J=1., qps=1, queue=deepcopy(queue)) for m in (*audit.METHODS, "fixed_reference")})
        records.append(record)
    return rows, jobs, records


def gzip_rows(path, rows):
    with gzip.open(path, "wt") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def shard(path, jobs, records):
    gzip_rows(path, [dict(index=j["index"], request_sha256=j["request_sha256"], record=r)
                     for j, r in zip(jobs, records)])


def native_fresh_record(x):
    """Spawn entry: a fresh controller set and unchanged native audit."""
    for name in audit.THREAD_VARIABLES:
        os.environ[name] = "1"
    from dataclasses import replace
    import numpy as np
    from experiments.scout_fixed_mpc.backend import audit_input, make_template
    return audit_input(replace(make_template(), x0=np.array(x)), 12)


class CensusTests(unittest.TestCase):
    def test_duplicate_states_are_distinct_requests(self):
        rows, jobs, _ = fixture()
        self.assertEqual(len(jobs), 3)
        self.assertEqual(jobs[0]["requested_x0"], jobs[1]["requested_x0"])
        self.assertNotEqual(jobs[0]["request_sha256"], jobs[1]["request_sha256"])
        rows[0]["plans"].append(dict(cycle=1, status="busy"))
        jobs, skipped = audit.make_jobs(rows)
        self.assertEqual(len(jobs), 3)
        self.assertEqual(len(skipped), 1)

    def test_errors_and_late_requests_remain_in_census(self):
        rows, _, _ = fixture()
        rows[0]["plans"][0]["status"] = "late"
        rows[1]["plans"][0].update(status="error", error="original", error_type="example.Type")
        jobs, skipped = audit.make_jobs(rows)
        self.assertEqual(len(jobs), 3)
        self.assertFalse(skipped)
        self.assertEqual(jobs[1]["returned"], dict(error="original", error_type="example.Type"))

    def test_duplicate_release_or_episode_rejected(self):
        rows, _, _ = fixture()
        for corrupted in (rows + [deepcopy(rows[0])], [rows[0] | dict(plans=rows[0]["plans"] * 2)]):
            with self.subTest(corrupted=corrupted), self.assertRaises(ValueError):
                audit.make_jobs(corrupted)

    def test_complete_merge_and_failed_record_are_retained(self):
        _, jobs, records = fixture()
        records[1] = jobs[1]["key"] | dict(passed=False, error="kept")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard(root/"a.gz", jobs[:1], records[:1])
            shard(root/"b.gz", jobs[1:], records[1:])
            result = audit.merge_shards(jobs, [root/"a.gz", root/"b.gz"], root/"out.gz", 2, "synthetic")
            self.assertFalse(result["passed"])
            self.assertEqual(result["audited_requests"], 3)
            self.assertEqual(result["failures"], [jobs[1]["key"]])
            self.assertEqual(result["status_counts"], {"matched_plans": 2, "audit_error": 1})
            with gzip.open(root/"out.gz", "rt") as stream:
                self.assertEqual(list(map(json.loads, stream)), records)

    def test_missing_duplicate_reordered_and_changed_shard_rejected(self):
        _, jobs, records = fixture()
        variants = [(jobs[:2], records[:2]), (jobs+[jobs[2]], records+[records[2]]),
                    (jobs[::-1], records[::-1]), ([jobs[0] | dict(request_sha256="changed")]+jobs[1:], records)]
        for selected, values in variants:
            with self.subTest(selected=selected), TemporaryDirectory() as temporary:
                root = Path(temporary)
                shard(root/"part.gz", selected, values)
                with self.assertRaises(ValueError):
                    audit.merge_shards(jobs, [root/"part.gz"], root/"out.gz")

    def test_false_checks_input_or_archive_suffix_cannot_pass(self):
        _, jobs, records = fixture(1)
        mutations = []
        for key, value in (("full_paces_horizon", False), ("full_paces_objective", 1)):
            wrong = deepcopy(records[0]); wrong["checks"][key] = value; mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["checks"].pop("fixed_one_candidate"); mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["x0"][5] = .3; mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["full"]["queue"][-1][1] = .3; mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["full"]["J"] = 1.00000000000001; mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["fixed_horizon"] = 3; mutations.append(wrong)
        wrong = deepcopy(records[0]); wrong["model_key"] = "other"; mutations.append(wrong)
        for record in mutations:
            with self.subTest(record=record), self.assertRaises(ValueError):
                audit.validate_record(jobs[0], record, 2, "synthetic")

    def test_unresolved_requires_only_identical_error_diagnostics(self):
        rows, _, records = fixture(1)
        rows[0]["plans"][0].update(status="error", error="original", error_type="example.Type")
        jobs, _ = audit.make_jobs(rows)
        record = records[0] | dict(status="matching_unresolved",
            checks={"all_calls_unresolved": True, "failure_status_identity": True},
            **{m: deepcopy(jobs[0]["returned"]) for m in (*audit.METHODS, "fixed_reference")})
        audit.validate_record(jobs[0], record)
        for change in ("type", "boolean", "extra"):
            bad = deepcopy(record)
            if change == "type": bad["fixed"]["error_type"] = "changed"
            if change == "boolean": bad["checks"]["all_calls_unresolved"] = 1
            if change == "extra":
                for method in (*audit.METHODS, "fixed_reference"): bad[method]["queue"] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.validate_record(jobs[0], bad)


class PrefixTests(unittest.TestCase):
    def test_truncated_footer_preserves_complete_lines_and_snapshot(self):
        _, _, records = fixture()
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            gzip_rows(root/"reference.gz", records)
            gzip_rows(root/"candidate.gz", records)
            data = (root/"reference.gz").read_bytes()
            (root/"reference.gz").write_bytes(data[:-8])
            result = audit.compare_prefix(root/"reference.gz", root/"candidate.gz", 3, root/"snapshot.gz")
            self.assertTrue(result["passed"])
            self.assertTrue(result["serial"]["incomplete_gzip"])
            observed, info = audit.read_gzip_prefix(root/"snapshot.gz", 3)
            self.assertEqual(observed, records)
            self.assertTrue(info["gzip_eof_observed"])

    def test_live_partial_json_retains_only_complete_lines(self):
        _, _, records = fixture()
        payload = b"".join(audit.encoded(r)+b"\n" for r in records[:2]) + audit.encoded(records[2])[:20]
        encoder = zlib.compressobj(wbits=31)
        compressed = encoder.compress(payload) + encoder.flush(zlib.Z_SYNC_FLUSH)
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"live.gz"; path.write_bytes(compressed)
            rows, info = audit.read_gzip_prefix(path, 3)
            self.assertEqual(rows, records[:2])
            self.assertEqual(info["trailing_partial_line_bytes"], 20)
            self.assertTrue(info["incomplete_gzip"])
            result = audit.compare_prefix(path, path, 3)
            self.assertFalse(result["passed"])

    def test_any_field_difference_rejects_prefix(self):
        _, _, records = fixture()
        other = deepcopy(records); other[1]["paces"]["qps"] = 2
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            gzip_rows(root/"a.gz", records); gzip_rows(root/"b.gz", other)
            result = audit.compare_prefix(root/"a.gz", root/"b.gz", 3)
            self.assertFalse(result["passed"])
            self.assertEqual(result["differences_zero_based"], [1])

    def test_malformed_complete_json_and_crc_corruption_reject(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for payload in (b"{not-json}\n", b"\n"):
                path = root/"bad.gz"; path.write_bytes(gzip.compress(payload))
                with self.assertRaises(ValueError): audit.read_gzip_prefix(path, 1)
            data = bytearray(gzip.compress(b'{"ok":true}\n')); data[-8] ^= 1
            path.write_bytes(data)
            with self.assertRaises(zlib.error): audit.read_gzip_prefix(path, 1)

    def test_concatenated_gzip_members_preserve_order(self):
        _, _, records = fixture()
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"multi.gz"
            path.write_bytes(b"".join(gzip.compress(audit.encoded(row)+b"\n") for row in records))
            actual, info = audit.read_gzip_prefix(path, 3)
            self.assertEqual(actual, records)
            self.assertEqual(info["complete_gzip_members"], 3)
            self.assertTrue(info["gzip_eof_observed"])


class WorkerTests(unittest.TestCase):
    def test_worker_binding_rejects_pid_core_runtime_and_hash_changes(self):
        _, jobs, records = fixture(1)
        runtime = {k: "same" for k in audit.RUNTIME_KEYS}; runtime["affinity"] = [3]
        config = dict(cores=[3], runtime=runtime, registration_sha256="r", archive_sha256="a", script_sha256="s")
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/"part.gz"; shard(path, jobs, records)
            evidence = dict(worker=0, pid=456, core=3, requests=1, first_index=0, last_index=0,
                jobs_sha256=audit.value_digest(jobs), records_sha256=audit.digest(path),
                runtime_before=deepcopy(runtime), runtime_after=deepcopy(runtime),
                **{k: config[k] for k in ("registration_sha256", "archive_sha256", "script_sha256")})
            audit.validate_worker(evidence, jobs, 0, 456, config, path)
            for field, value in (("pid", 457), ("core", 2), ("last_index", 9), ("records_sha256", "bad")):
                with self.subTest(field=field), self.assertRaises(ValueError):
                    audit.validate_worker(evidence | {field: value}, jobs, 0, 456, config, path)
            bad = deepcopy(evidence); bad["runtime_after"]["native_sha256"] = "changed"
            with self.assertRaises(ValueError): audit.validate_worker(bad, jobs, 0, 456, config, path)

    def test_original_record_checks_archive_error_type_and_whole_queue(self):
        @dataclass
        class Template:
            x0: object
        np = SimpleNamespace(array=lambda x: x, array_equal=lambda a, b: a == b)
        _, jobs, records = fixture(1)
        def backend(value):
            return SimpleNamespace(ERRORS=(ArithmeticError, ValueError, RuntimeError),
                                   audit_input=lambda *args: deepcopy(value))
        result = audit.original_record(jobs[0], Template([]), 2, {}, backend(records[0]), np)
        self.assertTrue(result["passed"])
        bad = deepcopy(records[0]); bad["full"]["queue"][-1][-1] = .9
        self.assertFalse(audit.original_record(jobs[0], Template([]), 2, {}, backend(bad), np)["passed"])
        job = jobs[0] | dict(returned=dict(error="error", error_type="one"))
        value = dict(passed=True, full=dict(error="error", error_type="two"))
        self.assertFalse(audit.original_record(job, Template([]), 2, {}, backend(value), np)["passed"])


@unittest.skipUnless(importlib.util.find_spec("clarabel") and importlib.util.find_spec("numpy"),
                     "Real native audit requires the experiment environment")
class NativeSpawnTests(unittest.TestCase):
    def test_fresh_spawn_matches_reused_serial_controllers_in_every_field(self):
        for name in audit.THREAD_VARIABLES:
            os.environ[name] = "1"
        from dataclasses import replace
        import numpy as np
        from experiments.scout_fixed_mpc import backend
        template = backend.make_template()
        controllers = {m: backend.Controller(template, m, 12 if m == "fixed" else None) for m in audit.METHODS}
        inputs = [[0.] * 6, [.2, .1, .1, -.1, .1, -.1], [0., 0., 1., 1., 1., 1.]]
        serial = [backend.audit_input(replace(template, x0=np.array(x)), 12, controllers) for x in inputs]
        with multiprocessing.get_context("spawn").Pool(2) as workers:
            independent = workers.map(native_fresh_record, inputs)
        for first, second in zip(serial, independent):
            self.assertTrue(first["passed"])
            self.assertTrue(audit._same_json(first, second))
        self.assertEqual(serial[-1]["status"], "matching_unresolved")


if __name__ == "__main__":
    unittest.main()

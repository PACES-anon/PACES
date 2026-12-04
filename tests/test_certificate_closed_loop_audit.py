"""Integrity tests use old captured outputs, never newly claimed measurements."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.certificate_closed_loop import audit


@lru_cache(maxsize=1)
def captured():
    folder = audit.ROOT/"experiments/certificate_budget/rental/data"
    with gzip.open(folder/"pairs-000.jsonl.gz", "rt") as stream:
        original = json.loads(next(stream))
    sample = audit.read(folder/"inputs.json")[original["fixture"]]
    plans = {"full": original["outputs"]["full"],
             "previous_paces": original["outputs"]["paces"],
             "paces": original["outputs"]["combined"]}
    sample = sample | {"source_plan": deepcopy(plans["paces"])}
    config = audit.read(folder/"selection.json")["selected_declaration"]["config"]
    return {"outputs": plans}, sample, config


def episode(case="case-a"):
    from experiments.shared_face import design
    _, sample, _ = captured()
    plans = []
    for cycle in range(20):
        plan = {"cycle": cycle, "release_tick": cycle*design.PERIOD,
                "delivery_status": "delivered", "state": sample["state"],
                "previous_controls": None if cycle == 0 else [[0.0]*4]*40,
                "raw_controls": [[0.0]*4]*40, "T": 40,
                "elapsed_stages": 0 if cycle == 0 else design.PERIOD//design.SLOT,
                "synthetic_test_only": True}
        plans.append(plan)
    return {"mode": "paces", "kind": "immediate", "cohort": "retained", "phase": "primary",
            "immediate": True, "case_id": case, "start_id": "start-a", "condition": "nominal",
            "plans": plans, "exit": None}


def temporary_archive(path):
    from experiments.certificate_closed_loop.factory import FACTORY
    row, sample, config = deepcopy(captured())
    samples = [sample]
    provenance = {"config": config, "affinity": [23], "missing": [],
                  "runtime": {"dependencies": {"current": {"runtime_sha256": "test-only",
                              "runtime": {"library_hashes": {"test-lib": "test-sha"}}}}},
                  "synthetic_test_only": True}
    metadata = {a: {"options": {"test_only": True}, "runtime": {"target": "AVX", "manifest_sha256": "test-only",
                    "library_hashes": {"test-lib": "test-sha"}, "process_id": i},
                    "declared_factory": FACTORY, "declared_mode": a, "closed_loop_config": config,
                    "audit_observer_installed": False,
                    "affinity": [23], "gc_enabled": True, "gc_threshold": [700, 10, 10]}
                for i, a in enumerate(audit.ARMS)}
    audit.write(path/"inputs.json", samples)
    for name in ("setup.json", "closed.json"):
        audit.write(path/name, metadata)
    schedule = [[p, i, list(a)] for p, i, a in audit.schedule(1, 1)]
    audit.write(path/"registration.json", {"passes": 1, "arms": list(audit.ARMS),
        "provenance": provenance, "inputs_sha256": audit.digest(path/"inputs.json"),
        "schedule_sha256": audit.value_hash(schedule)})
    row.update({"pass": 0, "fixture": 0, "order": list(audit.ARMS), "input_sha256": sample["input_sha256"]})
    store(path, row)
    return row, samples, provenance


def store(path, row):
    with gzip.open(path/"pairs-000.jsonl.gz", "wt") as stream:
        stream.write(json.dumps(row)+"\n")


class ClosedLoopSamplingTests(unittest.TestCase):
    def test_exact_registered_cycles_and_complete_history_hash(self):
        e = episode()
        samples, missing = audit.select_samples([e], [e["case_id"]])
        self.assertEqual([s["cycle"] for s in samples], [0, 7, 19])
        self.assertEqual(missing, [])
        self.assertEqual(len(samples[1]["previous_controls"]), 40)
        altered = deepcopy(samples[1])
        altered["previous_controls"][-1][-1] += 1e-9
        self.assertNotEqual(audit.identity.input_hash(altered), samples[1]["input_sha256"])
        self.assertTrue(all(s["source_plan_sha256"] == audit.value_hash(s["source_plan"]) for s in samples))

    def test_failed_returns_are_kept_and_physical_exit_is_not_replaced(self):
        e = episode()
        e["plans"][7]["error"] = "test-only failed solve"
        e["plans"][8]["previous_controls"] = None
        samples, _ = audit.select_samples([e], [e["case_id"]])
        self.assertEqual(len(samples), 3)
        self.assertIn("error", samples[1]["source_plan"])
        e["plans"] = e["plans"][:9]
        e["exit"] = {"reason": "synthetic physical termination"}
        samples, missing = audit.select_samples([e], [e["case_id"]])
        self.assertEqual([s["cycle"] for s in samples], [0, 7])
        self.assertEqual([s["cycle"] for s in missing], [19])

    def test_unexplained_gap_and_duplicate_population_rejected(self):
        e = episode()
        e["plans"].pop(7)
        with self.assertRaisesRegex(ValueError, "Missing registered"):
            audit.select_samples([e], [e["case_id"]])
        e = episode()
        with self.assertRaisesRegex(ValueError, "repeated source"):
            audit.select_samples([e, e], [e["case_id"]])
        with self.assertRaisesRegex(ValueError, "Incomplete source"):
            audit.select_samples([], [e["case_id"]])

    def test_invalid_inputs_and_busy_source_rejected(self):
        for key, value in (("previous_controls", [[1, 2]]), ("elapsed_stages", -1),
                           ("state", [0.0]*11), ("delivery_status", "busy")):
            with self.subTest(key=key):
                e = episode()
                e["plans"][7][key] = value
                with self.assertRaises(ValueError):
                    audit.select_samples([e], [e["case_id"]])

    def test_complete_source_history_is_not_the_executed_prefix(self):
        e = episode()
        e["plans"][7]["previous_controls"][-1][-1] += 1e-9
        with self.assertRaisesRegex(ValueError, "complete preceding"):
            audit.select_samples([e], [e["case_id"]])

    def test_six_permutations_per_input_no_timing_order_selection(self):
        rows = list(audit.schedule(144))
        self.assertEqual(len(rows), 864)
        for i in range(144):
            self.assertEqual({o for _, fixture, o in rows if fixture == i}, set(audit.PERMUTATIONS))
        counts = Counter((arm, slot) for _, _, order in rows for slot, arm in enumerate(order))
        self.assertEqual(set(counts.values()), {288})


class ClosedLoopDecisionTests(unittest.TestCase):
    def test_captured_complete_outputs_and_strict_traces_pass(self):
        row, sample, config = deepcopy(captured())
        checked = audit.inspect_group(row, sample, config)
        self.assertTrue(checked["passed"], checked)

    def test_last_motor_state_seed_objective_and_verified_score_corruption_rejected(self):
        row, _, _ = deepcopy(captured())
        full = row["outputs"]["full"]
        for field in ("queue", "raw_queue", "raw_controls", "states", "nominal_states",
                      "initial_controls", "initial_refinement_costates"):
            with self.subTest(field=field):
                changed = deepcopy(full)
                changed[field][-1][-1] += 1e-8
                self.assertFalse(audit.compare(full, changed)["bitwise"])
        for field in ("J", "local_QP_J", "verified_local_QP_upper", "T"):
            with self.subTest(field=field):
                changed = deepcopy(full)
                changed[field] += 1
                self.assertFalse(audit.compare(full, changed)["bitwise"])

    def test_fallback_never_licenses_removing_a_candidate(self):
        row, sample, config = deepcopy(captured())
        trace = row["outputs"]["paces"]["search_trace"][0]
        trace["fallback_to_enumeration"] = True
        if trace["excluded"]:
            trace["excluded"].pop(next(iter(trace["excluded"])))
        else:
            trace["solved"].pop()
        checked = audit.inspect_group(row, sample, config, replay=False)
        self.assertFalse(checked["passed"])
        self.assertFalse(checked["traces"]["paces"]["checks"]["solved_partition"])

    def test_budget_or_failed_witness_cannot_be_an_exclusion_reason(self):
        row, sample, config = deepcopy(captured())
        trace = row["outputs"]["paces"]["search_trace"][0]
        self.assertTrue(trace["excluded"])
        witness = next(iter(trace["excluded"].values()))
        witness["verified"] = False
        trace["fallback_to_enumeration"] = True
        checked = audit.inspect_group(row, sample, config, replay=False)
        self.assertFalse(checked["traces"]["paces"]["checks"]["strict_exclusions"])

    def test_scheduler_clocks_can_change_but_complete_solution_hash_cannot(self):
        row, _, _ = deepcopy(captured())
        original = row["outputs"]["paces"]
        changed = deepcopy(original)
        changed["wall_ns"] += 100
        changed["search_trace"][0]["certificate_ns"] += 10
        self.assertEqual(audit.decision_hash(original), audit.decision_hash(changed))
        changed["queue"][-1][-1] += 1e-8
        self.assertNotEqual(audit.decision_hash(original), audit.decision_hash(changed))

    def test_equal_outputs_do_not_replace_exact_restored_history(self):
        row, sample, config = deepcopy(captured())
        row["outputs"]["paces"]["elapsed_stages"] += 1
        checked = audit.inspect_group(row, sample, config, replay=False)
        self.assertFalse(checked["checks"]["paces_restored_complete_history"])
        self.assertTrue(checked["comparisons"]["paces"]["bitwise"])


class ClosedLoopArchiveTests(unittest.TestCase):
    def test_read_only_reaudit_and_small_archive_is_never_formal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            _, samples, provenance = temporary_archive(path)
            before = {p.name: audit.digest(p) for p in path.iterdir()}
            with patch.object(audit, "collect", return_value=(samples, provenance)):
                result = audit.report(path, path, path)
            self.assertTrue(result["verified"], result["checks"])
            self.assertFalse(result["protocol_complete"])
            self.assertEqual(result["returns"], 3)
            self.assertEqual(before, {p.name: audit.digest(p) for p in path.iterdir()})

    def test_invalid_return_retained_and_late_complete_control_change_detected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            row, samples, provenance = temporary_archive(path)
            row["outputs"]["paces"]["queue"][-1][-1] += .01
            row["outputs"]["paces"]["error"] = "test-only invalid return"
            store(path, row)
            with patch.object(audit, "collect", return_value=(samples, provenance)):
                result = audit.report(path, path, path)
            self.assertFalse(result["verified"])
            group = next(r for r in result["aggregate"] if r["arm"] == "paces" and r["cohort"] == "all")
            self.assertEqual(group["count"], 1)
            self.assertEqual(group["invalid_returns"], 1)
            self.assertEqual(group["valid_by_deadline"], {"50": 0, "100": 0})

    def test_shard_or_input_binding_tamper_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            _, samples, provenance = temporary_archive(path)
            (path/"pairs-001.jsonl.gz").write_bytes(b"test extra")
            with self.assertRaisesRegex(ValueError, "Missing, extra"):
                audit.raw_paths(path)
            (path/"pairs-001.jsonl.gz").unlink()
            saved = audit.read(path/"inputs.json")
            saved[0]["state"][-1] += .1
            audit.write(path/"inputs.json", saved)
            with patch.object(audit, "collect", return_value=(samples, provenance)):
                with self.assertRaisesRegex(ValueError, "observations"):
                    audit.report(path, path, path)

    def test_matching_workers_must_also_match_registered_runtime(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            _, _, provenance = temporary_archive(path)
            setup, closed = audit.read(path/"setup.json"), audit.read(path/"closed.json")
            for records in (setup, closed):
                for values in records.values():
                    values["runtime"]["manifest_sha256"] = "all-drifted-together"
            checks = audit.worker_checks(setup, closed, provenance)
            self.assertTrue(all(checks[a+"_runtime"] for a in audit.ARMS))
            self.assertFalse(any(checks[a+"_registered_runtime"] for a in audit.ARMS))


if __name__ == "__main__":
    unittest.main()

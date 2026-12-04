"""Publication schema gates; synthetic values here are unit fixtures only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import publish_certificate_budget as publication


def example_summary():
    groups=[]
    for p in range(6):
        for arm in publication.ARMS:
            for cohort,n in publication.COUNTS.items():
                groups.append({"pass":p,"arm":arm,"cohort":cohort,"count":n,
                    "wall_ms":{"mean":4.,"median":3.,"p95":6.,"max":8.},
                    "cpu_ms":{"mean":3.9,"median":2.9,"p95":5.9,"max":7.9},
                    "certificate_ms":{"mean":1.,"median":.8,"p95":1.5,"max":2.},
                    "proposal_qps":7*n,"full_scan_requests":n,"fallback_requests":0,
                    "invalid_returns":0,"valid_by_deadline":{"50":n,"100":n}})
    return {"verified":True,"protocol_complete":True,"observations":192,
        "comparison_groups":1152,"returns":5760,"trace_failures":{},
        "checks":{k:True for k in publication.REQUIRED_CHECKS},"per_pass":groups}


class PublicationSchema(unittest.TestCase):
    def test_preserves_all_five_arms_six_passes_and_cohort_denominators(self):
        rows=publication.rows_from_summary(example_summary())
        self.assertEqual(len(rows),150)
        self.assertEqual({r["pass"] for r in rows},set(range(1,7)))
        self.assertEqual({r["arm"] for r in rows},set(publication.ARMS))
        self.assertTrue(all(r["proposal_qps_per_request"]==7 for r in rows))

    def test_rejects_missing_repeated_or_wrong_denominator(self):
        for kind in ("missing","repeated","denominator"):
            summary=example_summary()
            if kind=="missing":summary["per_pass"].pop()
            if kind=="repeated":summary["per_pass"][-1]=deepcopy(summary["per_pass"][0])
            if kind=="denominator":summary["per_pass"][0]["count"]-=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                publication.rows_from_summary(summary)

    def test_rejects_failed_missing_or_nonboolean_check(self):
        for value in (False,None,1):
            summary=example_summary()
            summary["checks"]["all_decisions_bitwise"]=value
            with self.subTest(value=value),self.assertRaises(ValueError):
                publication.rows_from_summary(summary)

    def test_rejects_nonfinite_and_inconsistent_quantiles(self):
        for value in (float("nan"),float("inf"),-1.,True,2.):
            summary=example_summary()
            summary["per_pass"][0]["wall_ms"]["p95"]=value
            with self.subTest(value=value),self.assertRaises(ValueError):
                publication.rows_from_summary(summary)

    def test_deadline_denominators_keep_invalids_and_misses(self):
        summary=example_summary()
        g=summary["per_pass"][0]
        g["invalid_returns"]=2
        g["valid_by_deadline"]={"50":g["count"]-5,"100":g["count"]-2}
        row=publication.rows_from_summary(summary)[0]
        self.assertEqual(row["requests"],192)
        self.assertEqual(row["valid_by_50_ms"],187)
        self.assertEqual(row["invalid_returns"],2)
        g["valid_by_deadline"]["100"]=g["count"]
        with self.assertRaises(ValueError):publication.rows_from_summary(summary)

    def test_audit_failure_cannot_create_publication_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);target=base/"publication"
            with patch.object(publication,"load_verified",side_effect=ValueError("audit failed")):
                with self.assertRaisesRegex(ValueError,"audit failed"):
                    publication.generate(base/"data",target)
            self.assertFalse(target.exists())


class RawArchiveBindings(unittest.TestCase):
    def make_archive(self, base, *, sharded):
        for name in publication.ARCHIVE_FILES:
            (base/name).write_bytes(b"{}\n")
        registration={"passes":6}
        if sharded:registration["raw_layout"]="per_pass"
        (base/"registration.json").write_text(json.dumps(registration))
        names=([f"pairs-{p:03d}.jsonl.gz" for p in range(6)] if sharded else ["pairs.jsonl.gz"])
        # Test-only bytes: the binding check hashes them, never decodes them as
        # numerical evidence or invokes rendering/publication admission.
        for name in names:(base/name).write_bytes(("unit fixture "+name).encode())
        return names

    def test_all_six_raw_shards_are_bound_with_registered_aggregate_identity(self):
        from experiments.certificate_budget.run import raw_identity
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);names=self.make_archive(base,sharded=True)
            bindings=publication.archive_bindings(base)
            self.assertTrue(set(names).issubset(bindings))
            self.assertNotIn("pairs.jsonl.gz",bindings)
            raw,identity=raw_identity(base)
            self.assertEqual(raw,{name:bindings[name] for name in names})
            self.assertEqual(identity,hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(",",":")).encode()).hexdigest())
            (base/names[3]).unlink()
            with self.assertRaisesRegex(ValueError,"Missing or extra"):
                publication.archive_bindings(base)

    def test_legacy_raw_is_bound_but_mixed_layout_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);self.make_archive(base,sharded=False)
            self.assertIn("pairs.jsonl.gz",publication.archive_bindings(base))
            (base/"pairs-000.jsonl.gz").write_bytes(b"unit fixture")
            with self.assertRaisesRegex(ValueError,"Mixed"):
                publication.archive_bindings(base)


if __name__=="__main__":
    unittest.main()

"""Release integrity tests: no optimization or physical integration."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import scout_execution_release_check as release

OLD=release.ROOT/'experiments/scout_actuation/data'
NEW=release.ROOT/'experiments/scout_execution_reuse/data'


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


class ReleaseIntegrityTests(unittest.TestCase):
    def test_changed_hash_and_changes_after_binding_are_rejected(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'artifact.pdf';path.write_bytes(b'synthetic publication artifact')
            ledger=release.ArtifactLedger();sha=ledger.bind(path,label='synthetic artifact')
            self.assertEqual(ledger.bind(path,sha),sha)
            with self.assertRaisesRegex(ValueError,'hash differs'):ledger.bind(path,'0'*64)
            path.write_bytes(b'changed synthetic artifact')
            with self.assertRaisesRegex(ValueError,'changed during'):ledger.bind(path)
            with self.assertRaisesRegex(ValueError,'hash differs'):ledger.unchanged()

    def test_launch_final_and_embedded_worker_bindings_are_exact(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);worker=root/'shards/worker-00';worker.mkdir(parents=True)
            records=worker/'records.jsonl.gz'
            with gzip.open(records,'wt') as stream:stream.write('{"synthetic":true}\n')
            evidence=dict(pid=123,worker=0,records_sha256=release.original.digest(records))
            launch=dict(workers=1,start_method='spawn',numerical_threads=1,cores=[0],source_data='/remote/development')
            final=launch|dict(passed=True,workers_evidence=[evidence])
            write_json(root/'launch_manifest.json',launch);write_json(root/'manifest.json',final)
            write_json(worker/'manifest.json',evidence)
            ledger=release.ArtifactLedger();_,observed=release.manifest_pair(root,ledger)
            release.worker_binding(root,0,observed,ledger)
            changed=deepcopy(final);changed['source_data']='/remote/measured'
            write_json(root/'manifest.json',changed)
            with self.assertRaisesRegex(ValueError,'launch declaration'):
                release.manifest_pair(root,release.ArtifactLedger())
            write_json(root/'manifest.json',final)
            write_json(worker/'manifest.json',evidence|dict(pid=124))
            with self.assertRaisesRegex(ValueError,'embedded final evidence'):
                release.worker_binding(root,0,final,release.ArtifactLedger())

    def test_source_mapping_must_cover_every_declared_field(self):
        class Run:
            __file__=__file__
        with self.assertRaisesRegex(ValueError,'Unmapped or missing'):
            release.source_bindings('numerical',Path('/synthetic'),Path('/registration'),Run,
                {'unknown_sha256':'0'*64},release.ArtifactLedger())

    def test_duplicate_audit_locations_are_not_silently_selected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);(root/'audit_immediate').mkdir()
            self.assertEqual(release.numerical_directory(root,'immediate'),root/'audit_immediate')
            (root/'audits/immediate').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Expected one'):
                release.numerical_directory(root,'immediate')

    def test_historical_orchestrator_binding_is_explicit_and_hash_checked(self):
        class Run:
            pass
        with TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir();(root/'scripts').mkdir()
            script=root/'scripts/scout_actuation_audit.py';script.write_text('new whitelist\n')
            old=root/'old-tool';old.write_text('original whitelist\n')
            sha=release.original.digest(old)
            snapshot=root/'scripts/evidence_sources'/sha/script.name
            snapshot.parent.mkdir(parents=True);snapshot.write_bytes(old.read_bytes())
            paths=dict(archive_sha256=data/'episodes.jsonl.gz',protocol_sha256=data/'protocol.json',
                registration_sha256=root/'registration.json',study_module_sha256=root/'run.py',
                borrowed_driver_sha256=root/'borrowed.py')
            for path in paths.values():path.write_text(path.name)
            Run.__file__=str(paths['study_module_sha256'])
            declared={k:release.original.digest(p) for k,p in paths.items()}|dict(script_sha256=sha)
            with patch.object(release,'ROOT',root),patch.object(release.numerical,'__file__',str(script)), \
                    patch.object(release.original,'__file__',str(paths['borrowed_driver_sha256'])):
                ledger=release.ArtifactLedger()
                release.source_bindings('numerical',data,paths['registration_sha256'],Run,declared,ledger)
                self.assertTrue(any('historic tool binding' in claim['label']
                    for item in ledger.result() for claim in item['claims']))
                snapshot.write_text('tampered original')
                with self.assertRaisesRegex(ValueError,'Artifact hash differs'):
                    release.source_bindings('numerical',data,paths['registration_sha256'],Run,
                        declared,release.ArtifactLedger())
                snapshot.write_bytes(old.read_bytes())
                paths['borrowed_driver_sha256'].write_text('changed numerical core')
                with self.assertRaisesRegex(ValueError,'Artifact hash differs'):
                    release.source_bindings('numerical',data,paths['registration_sha256'],Run,
                        declared,release.ArtifactLedger())


@unittest.skipUnless((OLD/'replays/development/manifest.json').exists(),
                     'fetch complete original development replay evidence')
class ActualDevelopmentReleaseTests(unittest.TestCase):
    def test_complete_original_development_proof_and_report_are_admitted(self):
        ledger=release.ArtifactLedger()
        result=release.check_phase('actuation',OLD,'development',ledger)
        self.assertTrue(result['passed'])
        self.assertEqual(result['episodes'],result['physical']['episodes'])
        self.assertEqual(sum(result['physical']['worker_records']),result['episodes'])
        self.assertEqual(result['report']['episodes'],result['episodes'])
        self.assertIsNone(result['numerical'])
        ledger.unchanged()

    def test_truncated_worker_cannot_pass_after_its_hashes_are_consistently_rewritten(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'development').symlink_to(OLD/'development',target_is_directory=True)
            target=root/'replays/development'
            shutil.copytree(OLD/'replays/development',target)
            worker=target/'shards/worker-00'
            records_path=worker/'records.jsonl.gz'
            raw=list(release.records(records_path))
            self.assertGreater(len(raw),1)
            with gzip.open(records_path,'wt') as stream:
                for record in raw[:-1]:stream.write(json.dumps(record)+'\n')
            evidence=json.loads((worker/'manifest.json').read_text())
            evidence['records_sha256']=release.original.digest(records_path)
            write_json(worker/'manifest.json',evidence)
            manifest=json.loads((target/'manifest.json').read_text())
            manifest['workers_evidence'][0]=evidence
            write_json(target/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'Incomplete physical worker record count'):
                release.check_phase('actuation',root,'development',release.ArtifactLedger())

    def test_phase_proof_copy_must_equal_the_root_proof(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);data=root/'development';data.mkdir()
            for name in ('episodes.jsonl.gz','protocol.json'):
                (data/name).symlink_to(OLD/'development'/name)
            shutil.copy(OLD/'development/verification.json',data/'verification.json')
            proof=json.loads((data/'verification.json').read_text());proof['episodes']-=1
            write_json(data/'verification.json',proof)
            (root/'replays').symlink_to(OLD/'replays',target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'Artifact hash differs'):
                release.check_phase('actuation',root,'development',release.ArtifactLedger())


@unittest.skipUnless((NEW/'replays/development/manifest.json').exists(),
                     'fetch complete reuse development replay evidence')
class ActualReuseReleaseTests(unittest.TestCase):
    def test_complete_reuse_cache_proof_is_admitted_without_replaying_physics(self):
        result=release.check_phase('reuse',NEW,'development',release.ArtifactLedger())
        self.assertTrue(result['passed'])
        self.assertEqual(result['physical']['episodes'],result['report']['episodes'])
        self.assertEqual(result['physical']['maximum_observation_error'],0.)


if __name__=='__main__':unittest.main()

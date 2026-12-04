"""Synthetic integrity checks; no synthetic timing or performance evidence."""
from copy import deepcopy
from contextlib import redirect_stderr
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import scout_actuation_audit as audit


def fixture():
    plan = dict(cycle=0,release_ns=0,status='on_time',requested_x0=[0.]*6,
                T=2,J=1.,queue=[[.1,.2],[0.,0.]])
    rows = [dict(case_id='same-case',method='full',horizon=None,budget_ms=50,
                 phase='measured',order='primary',interface=interface,completed=True,
                 scheduled_releases=2,plans=[deepcopy(plan),
                     dict(cycle=1,release_ns=200_000_000,status='busy')])
            for interface in ('step','feedback')]
    jobs,skipped = audit.make_jobs(rows)
    records = [job['key'] | dict(passed=True,archive_return_equal=True,status='matched_plans',
        x0=job['requested_x0'],fixed_horizon=12,model_key='synthetic',
        checks=dict.fromkeys(audit.original.CHECKS,True),
        **{m:dict(T=2,J=1.,qps=1,queue=deepcopy(plan['queue']))
           for m in (*audit.original.METHODS,'fixed_reference')}) for job in jobs]
    return rows,jobs,skipped,records


def write_shard(path,jobs,records):
    with gzip.open(path,'wt') as stream:
        for j,r in zip(jobs,records):
            stream.write(json.dumps(dict(index=j['index'],request_sha256=j['request_sha256'],record=r))+'\n')


class ScoutActuationAuditTests(unittest.TestCase):
    def test_study_choice_defaults_to_identical_old_module_and_rejects_unknown(self):
        from experiments.scout_actuation import run
        required=['--data','data','--out','out','--registration','registration']
        args=audit.argument_parser().parse_args(required)
        self.assertEqual(args.study_module,'experiments.scout_actuation.run')
        self.assertIs(audit.load_study(),run)
        self.assertIs(audit.load_study(args.study_module),run)
        self.assertEqual(audit.argument_parser().parse_args(required+[
            '--study-module','experiments.scout_execution_reuse.run']).study_module,
            'experiments.scout_execution_reuse.run')
        self.assertEqual(audit.argument_parser().parse_args(required+[
            '--study-module','experiments.scout_execution_guard.run']).study_module,
            'experiments.scout_execution_guard.run')
        with patch.object(audit.importlib,'import_module') as imported:
            with self.assertRaises(ValueError):audit.load_study('os')
            imported.assert_not_called()
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            audit.argument_parser().parse_args(required+['--study-module','os'])

    def test_interface_is_part_of_request_identity_and_busy_census_is_retained(self):
        rows,jobs,skipped,_ = fixture()
        self.assertEqual(len(jobs),2)
        self.assertEqual(len(skipped),2)
        self.assertEqual(jobs[0]['requested_x0'],jobs[1]['requested_x0'])
        self.assertNotEqual(jobs[0]['request_sha256'],jobs[1]['request_sha256'])
        self.assertEqual({j['key']['interface'] for j in jobs},{'step','feedback'})
        self.assertEqual(sum(r['scheduled_releases'] for r in rows),len(jobs)+len(skipped))

    def test_missing_extra_duplicate_and_reordered_releases_are_rejected(self):
        rows,_,_,_ = fixture()
        variants = []
        x=deepcopy(rows);x[0]['plans'].pop();variants.append(x)
        x=deepcopy(rows);x[0]['plans'].append(deepcopy(x[0]['plans'][0]));variants.append(x)
        x=deepcopy(rows);x[0]['plans'].reverse();variants.append(x)
        x=deepcopy(rows);x.append(deepcopy(x[0]));variants.append(x)
        x=deepcopy(rows);x[0]['plans'][1]['release_ns']=1;variants.append(x)
        x=deepcopy(rows);x[0]['plans'][0].pop('requested_x0');variants.append(x)
        for rows in variants:
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                audit.make_jobs(rows)

    def test_complete_merge_keeps_every_full_control_queue(self):
        _,jobs,_,records = fixture()
        with TemporaryDirectory() as directory:
            root=Path(directory)
            write_shard(root/'a.gz',jobs[:1],records[:1])
            write_shard(root/'b.gz',jobs[1:],records[1:])
            result=audit.merge_shards(jobs,[root/'a.gz',root/'b.gz'],root/'all.gz',
                                      12,'synthetic',records)
            self.assertTrue(result['passed'])
            self.assertEqual(result['audited_requests'],2)
            with gzip.open(root/'all.gz','rt') as stream:
                self.assertEqual(list(map(json.loads,stream)),records)

    def test_identity_queue_suffix_and_serial_prefix_mutation_are_rejected(self):
        _,jobs,_,records = fixture()
        for mutation in ('interface','horizon','queue_suffix','check'):
            record=deepcopy(records[0])
            if mutation=='interface':record['interface']='feedback'
            elif mutation=='horizon':record['horizon']=12
            elif mutation=='queue_suffix':record['full']['queue'][-1][1]=1e-9
            else:record['checks']['full_paces_complete_queue']=False
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                audit.validate_record(jobs[0],record,12,'synthetic')
        with TemporaryDirectory() as directory:
            root=Path(directory)
            write_shard(root/'a.gz',jobs,records)
            serial=deepcopy(records);serial[0]['paces']['qps']=2
            with self.assertRaisesRegex(ValueError,'serial numerical prefix'):
                audit.merge_shards(jobs,[root/'a.gz'],root/'all.gz',12,'synthetic',serial)

    def test_incomplete_reordered_duplicate_and_digest_changed_shards_rejected(self):
        _,jobs,_,records=fixture()
        variants=[(jobs[:1],records[:1]),(jobs[::-1],records[::-1]),
                  (jobs+[jobs[-1]],records+[records[-1]]),
                  ([jobs[0]|dict(request_sha256='changed')]+jobs[1:],records)]
        for selected,values in variants:
            with self.subTest(selected=selected),TemporaryDirectory() as directory:
                root=Path(directory)
                write_shard(root/'a.gz',selected,values)
                with self.assertRaises(ValueError):
                    audit.merge_shards(jobs,[root/'a.gz'],root/'all.gz',12,'synthetic')

    def test_failed_numeric_request_is_retained_and_prevents_positive_claim(self):
        _,jobs,_,records=fixture()
        records[1]=jobs[1]['key']|dict(passed=False,error='synthetic numeric failure')
        with TemporaryDirectory() as directory:
            root=Path(directory)
            write_shard(root/'a.gz',jobs,records)
            result=audit.merge_shards(jobs,[root/'a.gz'],root/'all.gz',12,'synthetic')
            self.assertFalse(result['passed'])
            self.assertEqual(result['failures'],[jobs[1]['key']])


if __name__=='__main__':
    unittest.main()

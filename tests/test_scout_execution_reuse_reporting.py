"""Synthetic reporting guards; no real experiment artifacts or simulation."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from experiments.scout_actuation.test_report import immediate_cohort, fixture, physics_proof_fixture
from experiments.scout_execution_reuse import report
from figure_source.publication import scout_execution_reuse as figure


def cohort():
    return [row for row in immediate_cohort() if row['interface']=='feedback']


def measured():
    return dict(groups=[dict(phase='measured',order=order,budget_ms=budget,interface='feedback',method=method,
        episodes=48,scheduled_releases=1920,scheduled_control_ticks=192000,
        on_time=1920,late=0,busy=0,error=0,unfinished=0,unreleased=0)
        for order,budget in figure.GROUPS for method in figure.METHODS],
        per_episode=[dict(case_id=f'synthetic-{i%48}') for i in range(576)])


class ExecutionReuseReportTests(unittest.TestCase):
    def test_load_admitted_requires_complete_cache_and_attribution_proof(self):
        runner=ModuleType('experiments.scout_execution_reuse.run')
        runner.HERE=Path('/synthetic/new-registry')
        _,base=fixture()
        base.update(phase='development',method='fixed',horizon=12,budget_ms=0)
        rows=[deepcopy(base)|dict(case_id=f'synthetic-{i}') for i in range(24)]
        metadata=dict(phase='development',archive_sha256='synthetic-raw',runtime_before={},runtime_after={},
                      shared_host=True,exclusive_timing=False,scheduling='synthetic')
        runner.load_archive=lambda data,registry: ({'cases':[]},metadata,rows)
        runner.digest=lambda path:'synthetic-digest'
        valid=physics_proof_fixture(base,cache=True)
        valid['episodes']=24
        group=valid['attribution_groups'][0]
        for key in ('episodes','verified_episodes','scheduled_physics_ticks','verified_physics_ticks',
                    'audited_feedback_calls','cache_identity_checks'):group[key]*=24
        group['attribution']['feedback_updated']['physics_ticks']*=24
        package=sys.modules['experiments.scout_execution_reuse']
        for mutation in ('valid','missing_groups','short_cache','short_ticks','altered_peak'):
            proof=deepcopy(valid)
            if mutation=='missing_groups':proof.pop('attribution_groups')
            elif mutation=='short_cache':proof['attribution_groups'][0]['cache_identity_checks']-=1
            elif mutation=='short_ticks':proof['attribution_groups'][0]['verified_physics_ticks']-=1
            elif mutation=='altered_peak':proof['attribution_groups'][0]['raw_maximum_excess']['motor_acceleration']=.001
            runner.read=lambda path,value=proof:value
            with self.subTest(mutation=mutation),\
                 patch.dict(sys.modules,{'experiments.scout_execution_reuse.run':runner}),\
                 patch.object(package,'run',runner,create=True),\
                 patch.object(report,'summarize',return_value={}) as summarized:
                if mutation=='valid':
                    result=report.load_admitted('/synthetic/data')
                    self.assertEqual(result['provenance']['physics'],proof)
                    summarized.assert_called_once()
                else:
                    with self.assertRaises(ValueError):report.load_admitted('/synthetic/data')
                    summarized.assert_not_called()

    def test_all_48_complete_execution_pairs_and_failed_tasks_are_retained(self):
        rows=cohort()
        for row in rows:
            if row['case_id']=='synthetic-0':
                row.update(success=False,settled_s=None,restricted_settle_s=8.)
        result=report.immediate_execution_identity(rows)
        self.assertTrue(result['passed'])
        self.assertEqual(result['expected_pairs'],48)
        self.assertEqual(result['matched_pairs'],48)
        self.assertEqual(result['matched_failed_task_pairs'],1)
        self.assertEqual(result['maximum_numerical_difference'],0.)

    def test_tampered_complete_sequence_fails_and_is_archived(self):
        rows=cohort()
        rows[1]['plans'][39]['queue'][-1][-1]=.0001
        with TemporaryDirectory() as folder:
            path=Path(folder)/'check.json'
            with self.assertRaisesRegex(ValueError,'mismatch retained'):
                report.retain_immediate_execution_check(rows,path,'synthetic')
            check=json.loads(path.read_text())
            self.assertFalse(check['passed'])
            self.assertEqual(check['matched_pairs'],47)

    def test_previous_two_interface_census_cannot_be_mixed_in(self):
        with self.assertRaisesRegex(ValueError,'Unknown immediate'):
            report.immediate_execution_identity(immediate_cohort())
        rows=cohort();rows[0]['phase']='measured'
        with self.assertRaisesRegex(ValueError,'only to immediate'):
            report.immediate_execution_identity(rows)

    def test_reused_statistics_keep_service_cpu_and_held_events(self):
        case,row=fixture()
        row['control_wall_ns'][0]=3_000_000;row['control_cpu_ns'][0]=2_500_000
        row['control_wall_ns'][1]=0;row['control_cpu_ns'][1]=0
        row.update(control_overruns=1,control_skipped=1)
        group=report.summarize([row],{case['case_id']:case})['groups'][0]
        self.assertEqual(group['modeled_control_overruns'],1)
        self.assertEqual(group['control_skipped'],1)
        self.assertEqual(group['control_calls_over_2ms'],1)
        self.assertEqual(group['service_total_cpu_s'],.116)
        self.assertAlmostEqual(group['total_measured_cpu_s'],.116+.0025+3998*.000008)

    def test_new_registry_archive_replay_and_same_input_are_all_required(self):
        # A fake runner avoids depending on live MuJoCo or a registered source.
        runner=ModuleType('experiments.scout_execution_reuse.run')
        runner.HERE=Path('/synthetic/new-registry')
        rows=[dict(phase='measured',interface='feedback',plans=[dict(requested_x0=[0.])]) for _ in range(576)]
        runner.load_archive=lambda data,registry: ({},dict(phase='measured',archive_sha256='raw'),rows)
        runner.digest=lambda path: 'audit'
        def read(path):
            if path.name=='verification.json':
                return dict(passed=True,episodes=576,failures=[],archive_sha256='raw')
            return dict(passed=True,failures=[],archive_sha256='wrong',audited_requests=576,audit_sha256='audit')
        runner.read=read
        package=sys.modules['experiments.scout_execution_reuse']
        with patch.dict(sys.modules,{'experiments.scout_execution_reuse.run':runner}),\
             patch.object(package,'run',runner,create=True),\
             self.assertRaisesRegex(ValueError,'same-input'):
            report.load_admitted('/synthetic/data')


class ExecutionReusePublicationTests(unittest.TestCase):
    def test_only_current_12_groups_are_used(self):
        rows=figure.measured_rows(measured())
        self.assertEqual(len(rows),12)
        self.assertEqual({row['interface'] for row in rows},{'feedback'})
        self.assertEqual({row['method'] for row in rows},{'full','paces','fixed'})

    def test_partial_old_interface_or_duplicate_census_is_rejected(self):
        for kind in ('missing','old','duplicate','tail'):
            result=measured()
            if kind=='missing': result['groups'].pop()
            elif kind=='old': result['groups'][0]['interface']='step'
            elif kind=='duplicate': result['groups'][0]=deepcopy(result['groups'][1])
            else: result['groups'][0]['scheduled_control_ticks']-=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                figure.measured_rows(result)

    def test_all_current_admission_gates_precede_output_creation(self):
        with TemporaryDirectory() as folder:
            study,out=Path(folder)/'study',Path(folder)/'outputs'
            with patch.object(figure.reporting,'load_admitted',side_effect=[None,ValueError('audit failed')]) as load:
                with self.assertRaisesRegex(ValueError,'audit failed'):
                    figure.publish(study,out)
            self.assertEqual([call.args[0].name for call in load.call_args_list],['immediate','measured'])
            self.assertFalse(out.exists())

    def test_cross_campaign_table_contains_no_timing_metrics(self):
        now=measured()
        earlier=deepcopy(now)
        earlier['groups']=[]
        earlier['per_episode']*=2
        for row in now['groups']:
            for interface in ('step','feedback'):
                earlier['groups'].append(row|dict(interface=interface))
        for result in (now,earlier):
            for row in result['groups']:
                for key in ('motor_speed_violation_episodes','motor_speed_violation_ticks',
                            'max_individual_wheel_speed_excess','motor_acceleration_violation_episodes',
                            'motor_acceleration_violation_ticks','max_individual_wheel_acceleration_excess'):
                    row[key]=0
                row['service_p95_ms']=99999
        rows=figure.physical_campaign_rows(now,earlier)
        self.assertEqual(len(rows),36)
        self.assertTrue(all('service_p95_ms' not in row for row in rows))
        self.assertEqual({row['campaign'] for row in rows},{'interface campaign','reuse campaign'})


if __name__=='__main__':
    unittest.main()

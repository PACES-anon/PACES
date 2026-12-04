"""Synthetic checks for timing scope, censoring and physical violation counts."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from experiments.scout_actuation import report


def fixture():
    case=dict(case_id='synthetic-0',split='test',stratum='near_left_speed1',
              distance='near',side='left',speed_mps=.2)
    plans=[dict(cycle=i,status='on_time',wall_ns=2_000_000,cpu_ns=1_900_000,
                service_wall_ns=3_000_000,service_cpu_ns=2_900_000,reference_wall_ns=1_000_000,
                modeled_duration_ns=4_000_000,installed_tick=i*100+2,
                raw_queue_excess=0.) for i in range(40)]
    row=case|dict(phase='measured',order='primary',budget_ms=50,interface='feedback',method='paces',horizon=None,
        completed=True,success=True,physics_ticks=4000,scheduled_releases=40,plans=plans,
        control_wall_ns=[10_000]*4000,control_cpu_ns=[8_000]*4000,
        control_skipped=0,control_overruns=0,inverse_infeasible=0,inverse_unconverged=0,
        prediction_steps=12000,maximum_one_step_prediction_error=0.,
        execution_cost=2.,restricted_settle_s=3.,
        violation_ticks={key:0 for key in report.VIOLATIONS},
        first_violation_ticks={key:None for key in report.VIOLATIONS},
        ending=dict(position_m=.01,heading_rad=.02,speed_mps=.03,yaw_rate_radps=.04),
        **{key:0. for key in report.EXCESSES})
    return case,row


def immediate_cohort():
    _,base=fixture()
    base.update(phase='immediate',budget_ms=0,physics_trace_sha256='a'*64,applied_trace_sha256='b'*64,
        initial=dict(qpos=[0.]*11,qvel=[0.]*10,ctrl=[0.]*4,observation=[0.]*5),
        final_qpos=[0.]*11,final_qvel=[0.]*10,settled_s=3.)
    for plan in base['plans']:
        plan.update(T=3,J=1.25,queue=[[.1,.2],[.05,.1],[0.,0.]])
    rows=[]
    for interface in ('step','feedback'):
        for index in range(48):
            for method in ('full','paces'):
                row=deepcopy(base)
                row.update(interface=interface,method=method,case_id=f'synthetic-{index}')
                rows.append(row)
    return rows


def physics_proof_fixture(row, *, cache=False):
    """One synthetic fully accounted episode, independently constructed."""
    ticks=row['physics_ticks'];held=(row['control_overruns']+row['control_skipped']
                                   if row['phase']=='measured' else 0)
    category_ticks=(dict(legacy_step=ticks,feedback_updated=0,feedback_held=0)
        if row['interface']=='step' else dict(legacy_step=0,feedback_updated=ticks-held,feedback_held=held))
    attribution={key:dict(physics_ticks=count,violation_ticks=dict.fromkeys(report.VIOLATIONS,0),
        maximum_excess=dict.fromkeys(report.VIOLATIONS,0.),applied_infeasible_calls=0,
        applied_unconverged_calls=0) for key,count in category_ticks.items()}
    # Tests use at most one violating tick, assigned to a known physical mode.
    mode=('legacy_step' if row['interface']=='step' else 'feedback_held' if held else 'feedback_updated')
    attribution[mode]['violation_ticks']=deepcopy(row['violation_ticks'])
    attribution[mode]['maximum_excess']={key:row[field] for key,field in report.PHYSICAL_EXCESS_FIELDS.items()}
    feedback=ticks-row['control_skipped'] if row['interface']=='feedback' else 0
    group={key:row[key] for key in report.KEYS}|dict(episodes=1,verified_episodes=1,failed_episodes=0,
        scheduled_physics_ticks=ticks,verified_physics_ticks=ticks,audited_feedback_calls=feedback,
        cache_identity_checks=feedback if cache else None,complete_attribution=True,
        raw_violation_ticks=deepcopy(row['violation_ticks']),
        raw_maximum_excess={key:row[field] for key,field in report.PHYSICAL_EXCESS_FIELDS.items()},
        attribution=attribution)
    return dict(passed=True,episodes=1,failures=[],maximum_observation_error=0.,
                archive_sha256='synthetic-raw',attribution_groups=[group])


class ReportTests(unittest.TestCase):
    def test_load_admitted_rejects_basic_serial_replay_without_final_attribution(self):
        runner=ModuleType('experiments.scout_actuation.run');runner.HERE=Path('/synthetic/registry')
        _,row=fixture();row.update(phase='development',budget_ms=0,method='fixed',horizon=12)
        meta=dict(phase='development',archive_sha256='synthetic-raw',runtime_before={},runtime_after={},
                  shared_host=True,exclusive_timing=False,scheduling='synthetic')
        runner.load_archive=lambda data,registry:({'cases':[]},meta,[row])
        runner.digest=lambda path:'synthetic-digest'
        package=sys.modules['experiments.scout_actuation']
        for complete in (False,True):
            proof=physics_proof_fixture(row)
            if not complete:proof.pop('attribution_groups')
            runner.read=lambda path,value=proof:value
            with self.subTest(complete=complete),\
                 patch.dict(sys.modules,{'experiments.scout_actuation.run':runner}),\
                 patch.object(package,'run',runner,create=True),\
                 patch.object(report,'summarize',return_value={}) as summarized:
                if complete:
                    self.assertEqual(report.load_admitted('/synthetic/data')['provenance']['physics'],proof)
                    summarized.assert_called_once()
                else:
                    with self.assertRaisesRegex(ValueError,'attribution groups'):
                        report.load_admitted('/synthetic/data')
                    summarized.assert_not_called()

    def test_final_physics_proof_checks_all_modes_and_preserves_small_excess(self):
        _,row=fixture()
        row.update(control_overruns=1,control_skipped=1,inverse_infeasible=1,inverse_unconverged=2)
        row['violation_ticks']['motor_acceleration']=1
        row['max_individual_wheel_acceleration_excess']=1e-12
        proof=physics_proof_fixture(row,cache=True)
        proof['attribution_groups'][0]['attribution']['feedback_updated'].update(
            applied_infeasible_calls=1,applied_unconverged_calls=2)
        self.assertTrue(report.validate_physics_proof([row],proof,'synthetic-raw',require_cache=True))
        changed=deepcopy(proof)
        changed['attribution_groups'][0]['attribution']['feedback_held']['maximum_excess']['motor_acceleration']=0.
        with self.assertRaises(ValueError):
            report.validate_physics_proof([row],changed,'synthetic-raw',require_cache=True)
        legacy=deepcopy(row);legacy.update(interface='step',control_overruns=0,control_skipped=0,
                                          inverse_infeasible=0,inverse_unconverged=0)
        self.assertTrue(report.validate_physics_proof([legacy],physics_proof_fixture(legacy),'synthetic-raw'))

    def test_final_physics_proof_rejects_missing_groups_identity_census_and_raw_tampering(self):
        _,row=fixture();proof=physics_proof_fixture(row)
        for kind in ('missing','duplicate','identity','bool_budget','incomplete','population','raw_count','raw_peak','held_ticks','applied_hold','nan','wrong_archive'):
            changed=deepcopy(proof);group=changed['attribution_groups'][0]
            if kind=='missing':changed.pop('attribution_groups')
            elif kind=='duplicate':changed['attribution_groups'].append(deepcopy(group))
            elif kind=='identity':group['budget_ms']=100
            elif kind=='bool_budget':group['budget_ms']=True
            elif kind=='incomplete':group['complete_attribution']=False
            elif kind=='population':group['verified_physics_ticks']-=1
            elif kind=='raw_count':group['raw_violation_ticks']['side_speed']=1
            elif kind=='raw_peak':group['raw_maximum_excess']['motor_speed']=1e-12
            elif kind=='held_ticks':
                group['attribution']['feedback_updated']['physics_ticks']-=1
                group['attribution']['feedback_held']['physics_ticks']+=1
            elif kind=='applied_hold':group['attribution']['feedback_held']['applied_infeasible_calls']=1
            elif kind=='nan':changed['maximum_observation_error']=float('nan')
            else:changed['archive_sha256']='different'
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                report.validate_physics_proof([row],changed,'synthetic-raw')

    def test_final_physics_proof_cache_census_is_required_only_for_reuse_study(self):
        _,row=fixture();proof=physics_proof_fixture(row,cache=True)
        self.assertTrue(report.validate_physics_proof([row],proof,'synthetic-raw',require_cache=True))
        for count in (None,3999,4001,True):
            changed=deepcopy(proof);changed['attribution_groups'][0]['cache_identity_checks']=count
            with self.subTest(count=count),self.assertRaises(ValueError):
                report.validate_physics_proof([row],changed,'synthetic-raw',require_cache=True)
        changed=deepcopy(proof);changed['attribution_groups'][0].pop('cache_identity_checks')
        with self.assertRaises(ValueError):
            report.validate_physics_proof([row],changed,'synthetic-raw',require_cache=True)
        with self.assertRaises(ValueError):report.validate_physics_proof([row],proof,'synthetic-raw')

    def test_category_changes_cannot_hide_violations_behind_matching_raw_headers(self):
        _,row=fixture();row['violation_ticks']['motor_speed']=1;row['max_individual_wheel_speed_excess']=.02
        proof=physics_proof_fixture(row)
        self.assertTrue(report.validate_physics_proof([row],proof,'synthetic-raw'))
        for field,value in (('violation_ticks',2),('maximum_excess',.03)):
            changed=deepcopy(proof)
            changed['attribution_groups'][0]['attribution']['feedback_updated'][field]['motor_speed']=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                report.validate_physics_proof([row],changed,'synthetic-raw')

    def test_actual_services_and_modeled_delivery_remain_distinct(self):
        case,row=fixture();r,_=report.episode_summary(row,case)
        self.assertEqual((r['planner_p95_ms'],r['service_p95_ms'],r['modeled_delivery_p95_ms']), (2.,3.,4.))
        self.assertEqual(r['control_p95_ms'],.01)
        self.assertEqual(r['control_total_cpu_s'],.032)
        self.assertEqual(r['service_total_cpu_s'],.116)
        self.assertAlmostEqual(r['total_measured_cpu_s'],.148)
        self.assertEqual(r['initial_speed_mps'],.2)
        self.assertEqual(r['terminal_speed_mps'],.03)

    def test_skipped_ticks_are_not_zero_service_samples(self):
        case,row=fixture()
        row['control_wall_ns'][0]=3_000_000;row['control_cpu_ns'][0]=2_500_000
        row['control_wall_ns'][1]=0;row['control_cpu_ns'][1]=0
        row.update(control_skipped=1,control_overruns=1)
        r,samples=report.episode_summary(row,case)
        self.assertEqual(r['control_calls'],3999)
        self.assertEqual(len(samples['control']),3999)
        self.assertNotIn(0,samples['control'])
        self.assertEqual(r['control_calls_over_2ms'],1)
        row['control_skipped']=0
        with self.assertRaisesRegex(ValueError,'Skipped'):
            report.episode_summary(row,case)

    def test_unfinished_tail_is_censored_not_deleted(self):
        case,row=fixture();row.update(success=False,restricted_settle_s=8.)
        row['plans'][-1]['status']='unfinished'
        row['plans'][-1].pop('modeled_duration_ns')
        r,_=report.episode_summary(row,case)
        self.assertIsNone(r['modeled_delivery_p95_ms'])
        self.assertEqual(r['completed_modeled_delivery_p95_ms'],4.)
        self.assertEqual(r['attempted_requests'],40)
        self.assertEqual(r['effective_delivery_rate'],39/40)
        self.assertEqual(r['modeled_delivery_censored_requests'],1)

    def test_partial_cost_cannot_become_a_favorable_finite_mean(self):
        case,row=fixture();row.update(completed=False,success=False,restricted_settle_s=8.,execution_cost=.01)
        result=report.summarize([row],{case['case_id']:case})['groups'][0]
        self.assertIsNone(result['mean_execution_cost'])
        self.assertTrue(result['execution_cost_penalized'])
        self.assertEqual(result['mean_recorded_execution_cost'],.01)

    def test_episode_tick_and_peak_excess_are_distinct(self):
        case,row=fixture()
        row['violation_ticks']['motor_acceleration']=7
        row['first_violation_ticks']['motor_acceleration']=12
        row['max_individual_wheel_acceleration_excess']=.04
        result=report.summarize([row],{case['case_id']:case})['groups'][0]
        self.assertEqual(result['motor_acceleration_violation_ticks'],7)
        self.assertEqual(result['motor_acceleration_violation_episodes'],1)
        self.assertEqual(result['max_individual_wheel_acceleration_excess'],.04)
        self.assertEqual(result['successes'],1)  # Original task threshold is unchanged.

    def test_zero_miss_subset_does_not_replace_the_main_population(self):
        case,row=fixture();case2=case|dict(case_id='synthetic-1');second=deepcopy(row);second['case_id']=case2['case_id']
        second['control_wall_ns'][0]=3_000_000;second['control_overruns']=1
        result=report.summarize([row,second],{case['case_id']:case,case2['case_id']:case2})
        self.assertEqual(result['groups'][0]['episodes'],2)
        diagnostic=result['zero_low_level_miss_diagnostic'][0]
        self.assertTrue(diagnostic['diagnostic_only'])
        self.assertEqual(diagnostic['metrics']['episodes'],1)

    def test_immediate_execution_keeps_all_96_pairs_and_separates_failed_tasks(self):
        rows=immediate_cohort()
        for row in rows:
            if row['case_id']=='synthetic-0' and row['interface']=='step':
                row.update(success=False,settled_s=None,restricted_settle_s=8.)
        with TemporaryDirectory(prefix='scout-execution-synthetic-') as folder:
            path=Path(folder)/'check.json'
            result=report.retain_immediate_execution_check(rows,path,'synthetic-raw')
            self.assertTrue(result['passed'])
            self.assertEqual(result['matched_pairs'],96)
            self.assertEqual(result['matched_successful_pairs'],95)
            self.assertEqual(result['matched_failed_task_pairs'],1)
            self.assertEqual(result['maximum_numerical_difference'],0.)
            self.assertEqual(json.loads(path.read_text())['archive_sha256'],'synthetic-raw')

    def test_execution_tampering_is_retained_and_rejected(self):
        for change in ('queue','applied_hash','missing_state','missing_return'):
            rows=immediate_cohort();victim=next(row for row in rows if row['method']=='paces')
            if change=='queue': victim['plans'][4]['queue'][1][0]+=.01
            elif change=='applied_hash': victim['applied_trace_sha256']='c'*64
            elif change=='missing_state': victim.pop('final_qvel')
            else: victim['plans'][4].pop('T')
            with self.subTest(change=change),TemporaryDirectory(prefix='scout-execution-synthetic-') as folder:
                path=Path(folder)/'check.json'
                with self.assertRaisesRegex(ValueError,'mismatch retained'):
                    report.retain_immediate_execution_check(rows,path,'synthetic-raw')
                retained=json.loads(path.read_text())
                self.assertFalse(retained['passed']);self.assertEqual(retained['matched_pairs'],95)
                self.assertEqual(len(retained['failures']),1)
        rows=immediate_cohort();rows[0]['phase']='measured'
        with self.assertRaisesRegex(ValueError,'only to immediate'):
            report.immediate_execution_identity(rows)


if __name__=='__main__':
    unittest.main()

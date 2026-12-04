"""Pure publication admission tests; no formal or placeholder figure outputs."""
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from figure_source.publication import scout_execution_guard as figure
from tests.test_scout_execution_reuse_comparisons import fixture as base_fixture


def fixture():
    result=base_fixture()
    configuration=dict(hold_steps=1,restoration_iterations=6,
        reference_reserve_policy='actuator_full_force_headroom',
        reference_speed_reserve_mps=.08099529002966979,selection_sha256='synthetic')
    result['guard_configuration']=configuration
    result['provenance']['guard_configuration']=deepcopy(configuration)
    for group,proof in zip(result['groups'],result['provenance']['physics']['attribution_groups'],strict=True):
        counts=dict.fromkeys(figure.reporting.GUARD_FIELDS,0)
        counts.update(computed_calls=191997,proposal_infeasible_calls=2,
            proposal_hold_infeasible_calls=4,proposal_unconverged_calls=3,
            rejected_calls=4,restoration_attempted_calls=4,restoration_succeeded_calls=1,
            exhausted_calls=3,failed_hold_calls=3,held_fallback_infeasible_calls=2,
            final_infeasible_calls=2,final_unconverged_calls=3,applied_calls=191995,
            applied_failed_hold_calls=2,applied_infeasible_calls=1,applied_unconverged_calls=1)
        group.update({'guard_'+key:value for key,value in counts.items()})
        proof['guard_counts']=deepcopy(counts);proof['guard_identity_checks']=191997
        members=[row for row in result['per_episode'] if all(row[key]==group[key] for key in figure.PROOF_KEYS)]
        for index,row in enumerate(members):
            first=index==0
            row.update(scheduled_control_ticks=4000,control_skipped=3 if first else 0,
                modeled_control_overruns=2 if first else 0,inverse_infeasible=2 if first else 0,
                inverse_unconverged=3 if first else 0)
            values={key:(value if first else 0) for key,value in counts.items()}
            values.update(computed_calls=3997 if first else 4000,applied_calls=3995 if first else 4000)
            row.update({'guard_'+key:value for key,value in values.items()})
    return result


class GuardPublicationTests(unittest.TestCase):
    def test_complete_census_preserves_computed_applied_and_uncertified_hold(self):
        rows,episodes=figure.guard_integrity_rows(fixture())
        self.assertEqual((len(rows),len(episodes)),(12,576))
        row=rows[0]
        self.assertEqual(row['failed_hold_calls'],3)
        self.assertEqual(row['held_fallback_infeasible_calls'],2)
        self.assertEqual(row['applied_failed_hold_calls'],2)
        self.assertEqual(row['applied_infeasible_calls'],1)
        self.assertEqual(row['guard_identity_checks'],row['computed_calls'])
        self.assertEqual(row['scheduler_overruns']+row['scheduler_skipped'],5)
        self.assertEqual(row['internal_reference_cap_mps'],.75-.08099529002966979)

    def test_guard_proof_episode_summary_and_configuration_tampering_rejected(self):
        for change in ('missing_proof','proof_count','short_identity','bool_count','episode_count',
                       'duplicate_episode','missing_episode','raw_partition','config','config_missing'):
            result=fixture();group=result['provenance']['physics']['attribution_groups'][0]
            if change=='missing_proof':group.pop('guard_counts')
            elif change=='proof_count':group['guard_counts']['failed_hold_calls']-=1
            elif change=='short_identity':group['guard_identity_checks']-=1
            elif change=='bool_count':group['guard_counts']['restoration_succeeded_calls']=True
            elif change=='episode_count':result['per_episode'][0]['guard_proposal_unconverged_calls']+=1
            elif change=='duplicate_episode':result['per_episode'][0]=deepcopy(result['per_episode'][1])
            elif change=='missing_episode':result['per_episode'].pop()
            elif change=='raw_partition':result['groups'][0]['guard_restoration_succeeded_calls']+=1
            elif change=='config':result['guard_configuration']['reference_speed_reserve_mps']=.05
            elif change=='config_missing':result.pop('guard_configuration')
            with self.subTest(change=change),self.assertRaises(ValueError):
                figure.guard_integrity_rows(result)

    def test_reviewer_comparisons_and_guard_csv_keep_actual_configuration_and_failures(self):
        result=fixture()
        rows,episodes=figure.guard_integrity_rows(result)
        comparisons=figure.paces_comparison_rows(result)
        with TemporaryDirectory() as folder:
            out=Path(folder)
            figure.write_paces_comparisons(comparisons,out)
            figure.write_guard_integrity(rows,episodes,out)
            figure.write_compact_figure(out,result['guard_configuration'])
            with (out/'guard_integrity.csv').open() as stream:table=list(csv.DictReader(stream))
            self.assertEqual(len(table),12)
            self.assertEqual(table[0]['failed_hold_calls'],'3')
            self.assertEqual(table[0]['guard_identity_checks'],'191997')
            self.assertEqual(table[0]['reference_reserve_policy'],'actuator_full_force_headroom')
            with (out/'guard_episode_metrics.csv').open() as stream:episodes_csv=list(csv.DictReader(stream))
            self.assertEqual(len(episodes_csv),576)
            with (out/'paces_comparisons.csv').open() as stream:paired=list(csv.DictReader(stream))
            self.assertEqual(len(paired),8)
            summary=(out/'RESULTS.md').read_text()
            for text in ('0.6690047','Uncertified guard fallbacks','not same-input latency',
                         'without post-hoc','not retuned'):
                self.assertIn(text.lower(),summary.lower())
            caption=(out/'paper_compact_figure.tex').read_text()
            caption_body=caption.split(r'\caption{',1)[1].split('}\n',1)[0]
            self.assertLessEqual(len(caption_body.split()),65)
            for text in ('48 reused starts','share one executor','$N=12$ without retuning',
                         'individual-wheel','every 2 ms','actual planner-plus-reference',
                         'shared host','Modeled delivery','(d) actual','remain in the supplement'):
                self.assertIn(text,caption_body)
            self.assertNotIn('0.669005',caption_body)
            self.assertIn('scout_execution_guard_compact.pdf',caption)
            self.assertEqual(len(list(out.glob('paper_guard_*_table.tex'))),3)

    def test_compact_panels_report_task_benefit_and_actual_service(self):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        rows=figure.measured_rows(fixture())
        expected=('successes','mean_restricted_settle_s','mean_execution_cost','service_p95_ms')
        self.assertEqual(tuple(panel[0] for panel in figure.COMPACT_PANELS),expected)
        captured=[]
        def capture(fig,*args,**kwargs):captured.append(fig)
        with TemporaryDirectory() as folder,patch.object(Figure,'savefig',side_effect=capture,autospec=True) as save:
            figure.render(rows,Path(folder),'compact')
        plotted=captured[-1]
        try:
            self.assertEqual(save.call_count,3)
            self.assertEqual(len(plotted.axes),4)
            for index,metric in enumerate(expected):
                actual=list(plotted.axes[index].lines[0].get_ydata())
                wanted=[row[metric] for row in rows if row['method']=='full']
                self.assertEqual(actual,wanted)
            service=plotted.axes[3]
            self.assertEqual(service.get_yscale(),'log')
            self.assertIn('(d)',service.get_title(loc='left'))
            self.assertIn('Measured service P95',service.get_ylabel())
            self.assertEqual(list(service.lines[0].get_ydata()),[100.]*4)
            self.assertNotEqual(list(service.lines[0].get_ydata()),[120.]*4)
            self.assertIn('Mean restricted settling',plotted.axes[1].get_ylabel())
            self.assertIn('Full-episode execution cost',plotted.axes[2].get_ylabel())
            self.assertEqual(len(list(Path(folder).glob('*'))),0)
        finally:plt.close(plotted)

    def test_same_input_candidate_savings_retains_skips_and_checks_complete_queue(self):
        rows=[]
        for index,qps in enumerate((1,3)):
            plan=dict(T=3,J=1.,queue=[[.1,.2],[.05,.1],[0.,0.]])
            rows.append(dict(phase='measured',order='primary',budget_ms=50,interface='feedback',
                method='paces',case_id='synthetic',cycle=index,passed=True,status='matched_plans',
                checks=dict(complete_queue=True),full=deepcopy(plan)|dict(qps=58),
                paces=deepcopy(plan)|dict(qps=qps),fixed=deepcopy(plan)|dict(qps=1),
                full_candidate_costs={str(i):1. for i in range(3,61)},
                screen_audit=dict(evaluated_candidates=qps,skipped_candidates=58-qps)))
        result=figure.candidate_savings(iter(rows),'measured',2,3)
        self.assertEqual(result['scheduled_releases_without_new_input'],1)
        self.assertEqual(result['full_candidate_solves'],116)
        self.assertEqual(result['paces_candidate_solves'],4)
        self.assertEqual(result['avoided_candidate_solves'],112)
        for change in ('missing','duplicate','last_command','count','failed'):
            bad=deepcopy(rows)
            if change=='missing':bad.pop()
            elif change=='duplicate':bad[1]=deepcopy(bad[0])
            elif change=='last_command':bad[1]['paces']['queue'][-1][-1]=.00001
            elif change=='count':bad[1]['paces']['qps']+=1
            else:bad[1]['passed']=False
            with self.subTest(change=change),self.assertRaises(ValueError):
                figure.candidate_savings(iter(bad),'measured',2,3)

    def test_missing_guard_proof_never_creates_publication_directory(self):
        result=fixture();result['provenance']['physics']['attribution_groups'][0].pop('guard_counts')
        with TemporaryDirectory() as folder:
            out=Path(folder)/'must-not-exist'
            with patch.object(figure.reporting,'load_admitted',return_value=result),self.assertRaises(ValueError):
                figure.publish(Path(folder)/'study',out)
            self.assertFalse(out.exists())

    def test_missing_and_mismatched_task_cases_reject_guard_comparisons(self):
        for change in ('missing','case','stratum','speed','incomplete_cost'):
            result=fixture();row=result['per_episode'][48]
            if change=='missing':result['per_episode'].pop(48)
            elif change=='case':row['case_id']='replacement'
            elif change=='stratum':row['stratum']='replacement'
            elif change=='speed':row['initial_speed_mps']+=.1
            else:row['completed']=False;row['execution_cost_penalized']=True
            with self.subTest(change=change),self.assertRaises(ValueError):
                figure.paces_comparison_rows(result)


if __name__=='__main__':unittest.main()

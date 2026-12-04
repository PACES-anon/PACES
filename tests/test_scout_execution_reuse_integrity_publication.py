"""Publication regressions for measured latency and complete execution proof."""
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from figure_source.publication import scout_execution_reuse as figure


def fixture():
    rows=[];proofs=[]
    for index,(order,budget,method) in enumerate((order,budget,method)
            for order,budget in figure.GROUPS for method in figure.METHODS):
        row=dict(phase='measured',order=order,budget_ms=budget,interface='feedback',method=method,
            episodes=48,scheduled_releases=1920,scheduled_control_ticks=192000,
            on_time=1916,late=1,busy=1,error=1,unfinished=1,unreleased=0,
            attempted_requests=1919,useful_deliveries=1916,effective_delivery_rate=1916/1920,
            control_calls=191997,control_calls_over_2ms=2,modeled_control_overruns=2,
            control_skipped=3,inverse_infeasible=2,inverse_unconverged=3,prediction_steps=767988,
            service_p95_ms=float(index+1),modeled_delivery_p95_ms=float(index+1001),successes=47)
        cells={}
        for category,ticks,counts,peaks,infeasible,unconverged in (
            ('legacy_step',0,(0,0,0,0),(0.,0.,0.,0.),0,0),
            ('feedback_updated',191995,(0,1,1,2),(0.,.2,.002,.3),1,1),
            ('feedback_held',5,(0,2,0,3),(0.,.5,0.,.7),0,0)):
            cells[category]=dict(physics_ticks=ticks,violation_ticks=dict(zip(figure.EXCESS_FIELDS,counts)),
                maximum_excess=dict(zip(figure.EXCESS_FIELDS,peaks)),applied_infeasible_calls=infeasible,
                applied_unconverged_calls=unconverged)
        raw_counts={key:sum(cell['violation_ticks'][key] for cell in cells.values())
                    for key in figure.EXCESS_FIELDS}
        raw_peaks={key:max(cell['maximum_excess'][key] for cell in cells.values())
                   for key in figure.EXCESS_FIELDS}
        for key,raw_field in figure.EXCESS_FIELDS.items():
            row[key+'_violation_ticks']=raw_counts[key]
            row[raw_field]=raw_peaks[key]
        rows.append(row)
        proofs.append({key:row[key] for key in figure.PROOF_KEYS}|dict(episodes=48,
            verified_episodes=48,failed_episodes=0,scheduled_physics_ticks=192000,
            verified_physics_ticks=192000,audited_feedback_calls=191997,cache_identity_checks=191997,
            complete_attribution=True,raw_violation_ticks=raw_counts,raw_maximum_excess=raw_peaks,
            attribution=cells))
    return dict(groups=rows,per_episode=[dict(case_id=f'synthetic-{i%48}') for i in range(576)],
        provenance=dict(shared_host=True,exclusive_timing=False,
            physics=dict(passed=True,episodes=576,failures=[],attribution_groups=proofs)))


class IntegrityPublicationTests(unittest.TestCase):
    def test_computed_applied_held_and_cache_counts_stay_distinct(self):
        integrity,attribution=figure.execution_integrity_rows(fixture())
        self.assertEqual((len(integrity),len(attribution)),(12,24))
        row=integrity[0]
        self.assertEqual([row[key] for key in ('busy','error','unfinished')],[1,1,1])
        self.assertEqual((row['inverse_infeasible'],row['applied_infeasible_calls']),(2,1))
        self.assertEqual((row['inverse_unconverged'],row['applied_unconverged_calls']),(3,1))
        self.assertEqual(row['held_ticks'],row['modeled_control_overruns']+row['control_skipped'])
        self.assertEqual(row['cache_identity_checks'],row['updated_ticks']+row['modeled_control_overruns'])
        self.assertEqual(attribution[1]['category'],'feedback_held')
        self.assertEqual(attribution[1]['motor_acceleration_violation_ticks'],3)
        self.assertEqual(attribution[1]['applied_infeasible_calls'],0)

    def test_incomplete_cache_changed_peaks_or_relabelled_held_status_are_rejected(self):
        for change in ('missing_group','duplicate_group','cache','held_status','count','peak','category'):
            result=fixture();groups=result['provenance']['physics']['attribution_groups'];group=groups[0]
            if change=='missing_group': groups.pop()
            elif change=='duplicate_group': groups[-1]=deepcopy(groups[0])
            elif change=='cache': group['cache_identity_checks']-=2  # Must include discarded overrun calls.
            elif change=='held_status': group['attribution']['feedback_held']['applied_infeasible_calls']=1
            elif change=='count': group['attribution']['feedback_held']['violation_ticks']['motor_acceleration']-=1
            elif change=='peak': group['attribution']['feedback_held']['maximum_excess']['motor_acceleration']+=.1
            else: group['attribution'].pop('legacy_step')
            with self.subTest(change=change),self.assertRaises(ValueError):
                figure.execution_integrity_rows(result)

    def test_csv_and_latex_include_failures_and_full_denominators(self):
        integrity,attribution=figure.execution_integrity_rows(fixture())
        with TemporaryDirectory() as directory:
            out=Path(directory)
            figure.write_execution_integrity(integrity,attribution,out)
            with (out/'execution_integrity.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),12)
            self.assertEqual(rows[0]['scheduled_releases'],'1920')
            self.assertEqual(rows[0]['unfinished'],'1')
            self.assertEqual(rows[0]['applied_unconverged_calls'],'1')
            with (out/'execution_attribution.csv').open() as stream:
                physical=list(csv.DictReader(stream))
            self.assertEqual(len(physical),24)
            self.assertEqual(physical[1]['motor_acceleration_violation_ticks'],'3')
            inverse=(out/'paper_inverse_integrity_table.tex').read_text()
            self.assertIn('2/1',inverse);self.assertIn('3/1',inverse)
            self.assertIn('191997/191997',inverse)
            self.assertIn('no fresh inverse status',inverse)
            delivery=(out/'paper_delivery_integrity_table.tex').read_text()
            self.assertIn('Unfinished',delivery);self.assertIn('1920',delivery)

    def test_missing_physical_proof_creates_no_publication_directory(self):
        measured=fixture();measured['provenance']['physics'].pop('attribution_groups')
        immediate=dict(groups=[{}]*3,per_episode=[{}]*144,
            provenance=dict(shared_host=True,exclusive_timing=False))
        with TemporaryDirectory() as directory:
            study,out=Path(directory)/'study',Path(directory)/'output'
            with patch.object(figure.reporting,'load_admitted',side_effect=[immediate,measured]),\
                    self.assertRaisesRegex(ValueError,'attribution proof'):
                figure.publish(study,out)
            self.assertFalse(out.exists())

    def test_compact_uses_actual_service_values_and_keeps_modeled_latency_separate(self):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        rows=fixture()['groups'];captured=[]
        with TemporaryDirectory() as directory:
            with patch.object(Figure,'savefig') as save,patch.object(plt,'close',side_effect=captured.append):
                figure.render(rows,Path(directory),'compact')
            plotted=captured[-1]
            try:
                self.assertEqual(save.call_count,3)
                ax=plotted.axes[2]
                self.assertEqual(list(ax.lines[0].get_ydata()),[1.,4.,7.,10.])
                self.assertEqual(ax.get_yscale(),'log')
                self.assertEqual(list(ax.get_yticks()),[1,10,100])
                self.assertIn('Measured service P95',ax.get_ylabel())
                self.assertEqual(len(ax.lines),3)
                self.assertEqual(list(plotted.axes[1].lines[0].get_ydata()),[5.,5.,5.,5.])
                self.assertEqual(plotted.axes[1].get_ylabel(),'Violating samples')
                figure.write_compact_figure(Path(directory))
                caption=(Path(directory)/'paper_compact_figure.tex').read_text()
                self.assertIn('measured planner-plus-reference service P95',caption)
                self.assertIn('supplementary timing figure',caption)
            finally:
                plt.close(plotted)


if __name__=='__main__':
    unittest.main()

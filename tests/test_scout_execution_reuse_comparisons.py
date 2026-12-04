"""Paired reviewer summaries reject changed cohorts and retain adverse starts."""
from copy import deepcopy
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from figure_source.publication import scout_execution_reuse as figure
from tests.test_scout_execution_reuse_integrity_publication import fixture as integrity_fixture


def fixture():
    result=integrity_fixture();result['per_episode']=[]
    for group in result['groups']:
        cohort=[]
        for index in range(48):
            stratum=index//4
            row={key:group[key] for key in figure.PROOF_KEYS}
            row.update(case_id=f'case-{index:02d}',stratum=f'stratum-{stratum:02d}',
                distance='near' if stratum<6 else 'far',side='left' if stratum%6<3 else 'right',
                initial_speed_mps=(0.,.2,.4)[stratum%3],horizon=12 if group['method']=='fixed' else None,
                completed=True,execution_cost_penalized=False,success=group['method']!='full',
                execution_cost=4. if group['method']=='full' else 2.,
                restricted_settle_s=8. if group['method']=='full' else 4.,
                service_p95_ms=dict(full=100.,paces=3.,fixed=1.)[group['method']],
                modeled_delivery_p95_ms=dict(full=120.,paces=5.,fixed=2.)[group['method']])
            if group['method']=='paces':
                row['execution_cost']+=(-.25,0.,.125)[index%3]
                row['restricted_settle_s']+=(-.25,0.,.5)[index%3]
            cohort.append(row)
        group.update(successes=sum(row['success'] for row in cohort),
            success_rate=sum(row['success'] for row in cohort)/48,
            mean_execution_cost=math.fsum(row['execution_cost'] for row in cohort)/48,
            mean_restricted_settle_s=math.fsum(row['restricted_settle_s'] for row in cohort)/48,
            service_p95_ms=cohort[0]['service_p95_ms'],modeled_delivery_p95_ms=cohort[0]['modeled_delivery_p95_ms'])
        result['per_episode'].extend(cohort)
    return result


class ComparisonTests(unittest.TestCase):
    def test_all_eight_comparisons_keep_adverse_and_equal_starts(self):
        rows=figure.paces_comparison_rows(fixture())
        self.assertEqual(len(rows),8)
        full=rows[0];fixed=rows[1]
        self.assertEqual(full['success_starts_improved'],48)
        self.assertEqual(full['success_rate_difference_percentage_points'],100.)
        self.assertIsNone(full['success_rate_percent_change'])  # Zero baseline success.
        for metric in ('execution_cost','restricted_settle_s'):
            self.assertEqual([fixed[metric+'_starts_'+key] for key in ('improved','tied','worse')],[16,16,16])
        self.assertEqual(fixed['service_p95_ms_difference'],2.)
        self.assertEqual(fixed['service_p95_ms_percent_change'],200.)
        self.assertEqual(fixed['baseline_fixed_horizon'],12)

    def test_missing_duplicate_or_mismatched_cases_cannot_create_advantages(self):
        for change in ('missing','duplicate','case','stratum','initial_speed','partial_cost'):
            result=fixture();row=result['per_episode'][48]  # Same case in PACES group.
            if change=='missing': result['per_episode'].pop(48)
            elif change=='duplicate': result['per_episode'][48]=deepcopy(result['per_episode'][49])
            elif change=='case': row['case_id']='replacement-case'
            elif change=='stratum': row['stratum']='different-stratum'
            elif change=='initial_speed': row['initial_speed_mps']+=.1
            else: row['completed']=False;row['execution_cost_penalized']=True
            with self.subTest(change=change),self.assertRaises(ValueError):
                figure.paces_comparison_rows(result)

    def test_censored_model_latency_is_retained_instead_of_dropped(self):
        result=fixture()
        full=result['groups'][0];full['modeled_delivery_p95_ms']=None
        result['per_episode'][0]['modeled_delivery_p95_ms']=None
        row=figure.paces_comparison_rows(result)[0]
        self.assertIsNone(row['modeled_delivery_p95_ms_difference'])
        self.assertIsNone(row['modeled_delivery_p95_ms_percent_change'])
        self.assertEqual(row['modeled_delivery_p95_ms_starts_unavailable'],1)
        self.assertEqual(row['modeled_delivery_p95_ms_starts_improved'],47)
        self.assertEqual(row['paired_starts'],48)

    def test_reviewer_outputs_keep_context_and_complete_counts(self):
        rows=figure.paces_comparison_rows(fixture())
        with TemporaryDirectory() as directory:
            out=Path(directory)
            figure.write_paces_comparisons(rows,out)
            with (out/'paces_comparisons.csv').open() as stream:
                data=list(csv.DictReader(stream))
            self.assertEqual(len(data),8)
            self.assertEqual(data[1]['execution_cost_starts_worse'],'16')
            text=(out/'RESULTS.md').read_text()
            self.assertIn('N=12',text);self.assertIn('not retuned',text)
            self.assertIn('delivery-dependent closed-loop inputs',text)
            self.assertIn('No significance tests',text)
            self.assertIn('16/16/16',text)
            self.assertIn('Service P95',text);self.assertIn('Model P95',text)


if __name__=='__main__':
    unittest.main()

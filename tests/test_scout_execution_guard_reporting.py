"""Guard report regressions; synthetic data never become experiment outputs."""
from copy import deepcopy
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

from experiments.scout_actuation.test_report import fixture, immediate_cohort, physics_proof_fixture
from experiments.scout_execution_guard import report


def guarded(row):
    calls = row['physics_ticks'] - row['control_skipped']
    held = row['control_overruns'] + row['control_skipped'] if row['phase'] == 'measured' else 0
    row['guard_counts'] = dict.fromkeys(report.GUARD_FIELDS, 0)
    row['guard_counts'].update(computed_calls=calls, applied_calls=row['physics_ticks'] - held,
        final_infeasible_calls=row['inverse_infeasible'], final_unconverged_calls=row['inverse_unconverged'])
    return row


def proof(row):
    result = physics_proof_fixture(row, cache=True)
    group = result['attribution_groups'][0]
    group['guard_counts'] = deepcopy(row['guard_counts'])
    group['guard_identity_checks'] = row['guard_counts']['computed_calls']
    for key in ('applied_infeasible_calls', 'applied_unconverged_calls'):
        group['attribution']['feedback_updated'][key] = row['guard_counts'][key]
    return result


class GuardReportTests(unittest.TestCase):
    def test_report_schema_matches_runner_and_verifier(self):
        from experiments.scout_execution_guard.plant import GUARD_COUNT_FIELDS
        from scripts.scout_actuation_verify import GUARD_FIELDS
        self.assertEqual(report.GUARD_FIELDS, GUARD_COUNT_FIELDS)
        self.assertEqual(report.GUARD_FIELDS, GUARD_FIELDS)

    def test_uncertified_hold_can_be_one_step_feasible_and_freshly_applied(self):
        case, row = fixture()
        row.update(control_overruns=1, control_skipped=1, inverse_unconverged=3)
        row['control_wall_ns'][0] = 3_000_000
        row['control_wall_ns'][1] = row['control_cpu_ns'][1] = 0
        guarded(row)
        row['guard_counts'].update(proposal_infeasible_calls=1, proposal_hold_infeasible_calls=2,
            rejected_calls=2, restoration_attempted_calls=2, restoration_succeeded_calls=1,
            exhausted_calls=1, failed_hold_calls=1, applied_failed_hold_calls=1,
            proposal_unconverged_calls=4, applied_unconverged_calls=2)
        result = proof(row)
        report.previous.validate_physics_proof([row], result, 'synthetic-raw', require_cache=True)
        report.validate_guard_proof([row], result)
        summary = report.summarize([row], {case['case_id']: case})
        group = summary['groups'][0]
        self.assertEqual(group['guard_computed_calls'], 3999)
        self.assertEqual(group['guard_applied_calls'], 3998)
        self.assertEqual(group['guard_failed_hold_calls'], 1)
        self.assertEqual(group['guard_final_infeasible_calls'], 0)
        self.assertEqual(group['guard_applied_failed_hold_calls'], 1)
        self.assertEqual(group['modeled_control_overruns'], 1)
        self.assertEqual(group['control_skipped'], 1)
        self.assertIn('explicitly uncertified', summary['guard_status_scope'])
        self.assertEqual(summary['per_episode'][0]['guard_failed_hold_calls'], 1)

    def test_guard_count_and_proof_tampering_rejected(self):
        _, base = fixture(); guarded(base)
        original = proof(base)
        mutations = ('missing_guard', 'missing_field', 'short_identity', 'short_cache',
                     'wrong_group', 'duplicate_group', 'applied_status', 'bool_count',
                     'wrong_partition', 'unknown_field')
        for mutation in mutations:
            row, replay = deepcopy(base), deepcopy(original)
            group = replay['attribution_groups'][0]
            if mutation == 'missing_guard': group.pop('guard_counts')
            elif mutation == 'missing_field': row['guard_counts'].pop('failed_hold_calls')
            elif mutation == 'short_identity': group['guard_identity_checks'] -= 1
            elif mutation == 'short_cache': group['cache_identity_checks'] -= 1
            elif mutation == 'wrong_group': group['budget_ms'] = 100
            elif mutation == 'duplicate_group': replay['attribution_groups'].append(deepcopy(group))
            elif mutation == 'applied_status': group['attribution']['feedback_updated']['applied_infeasible_calls'] = 1
            elif mutation == 'bool_count': row['guard_counts']['exhausted_calls'] = False
            elif mutation == 'wrong_partition': row['guard_counts']['failed_hold_calls'] = 1
            elif mutation == 'unknown_field': row['guard_counts']['not_registered'] = 0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.validate_guard_proof([row], replay)

    def test_immediate_full_identity_also_checks_guard_diagnostics_census(self):
        rows = [guarded(row) for row in immediate_cohort() if row['interface'] == 'feedback']
        self.assertTrue(report.immediate_execution_identity(rows)['passed'])
        # Physical traces and high-level commands still match; altered status
        # history must not silently pass the complete execution comparison.
        rows[1]['guard_counts']['proposal_unconverged_calls'] = 1
        result = report.immediate_execution_identity(rows)
        self.assertFalse(result['passed'])
        self.assertEqual(result['matched_pairs'], 47)
        self.assertIn('complete_guard_counts_equal', result['failures'][0]['failed_checks'])

    def test_load_requires_new_guard_proof_before_summary(self):
        runner = ModuleType('experiments.scout_execution_guard.run')
        runner.HERE = Path('/synthetic/guard')
        _, base = fixture()
        base.update(phase='development', method='fixed', horizon=12, budget_ms=0)
        guarded(base)
        rows = [deepcopy(base) | dict(case_id=f'synthetic-{i}') for i in range(24)]
        metadata = dict(phase='development', archive_sha256='synthetic-raw', runtime_before={},
            runtime_after={}, shared_host=True, exclusive_timing=False, scheduling='synthetic',
            guard_configuration=dict(hold_steps=3, restoration_iterations=6))
        runner.load_archive = lambda data, registry: ({'cases': []}, metadata, rows)
        runner.digest = lambda path: 'synthetic-digest'
        valid = proof(base); valid['episodes'] = 24
        group = valid['attribution_groups'][0]
        for key in ('episodes', 'verified_episodes', 'scheduled_physics_ticks',
                    'verified_physics_ticks', 'audited_feedback_calls', 'cache_identity_checks',
                    'guard_identity_checks'): group[key] *= 24
        group['attribution']['feedback_updated']['physics_ticks'] *= 24
        group['guard_counts'] = {key: value * 24 for key, value in group['guard_counts'].items()}
        package = sys.modules['experiments.scout_execution_guard']
        for mutation in ('valid', 'missing_guard', 'short_guard'):
            replay = deepcopy(valid)
            if mutation == 'missing_guard': replay['attribution_groups'][0].pop('guard_counts')
            elif mutation == 'short_guard': replay['attribution_groups'][0]['guard_identity_checks'] -= 1
            runner.read = lambda path, value=replay: value
            with self.subTest(mutation=mutation), \
                 patch.dict(sys.modules, {'experiments.scout_execution_guard.run': runner}), \
                 patch.object(package, 'run', runner, create=True), \
                 patch.object(report, 'summarize', return_value={}) as summarized:
                if mutation == 'valid':
                    result = report.load_admitted('/synthetic/data')
                    self.assertEqual(result['provenance']['guard_configuration'], metadata['guard_configuration'])
                    self.assertEqual(result['provenance']['physics'], replay)
                    summarized.assert_called_once()
                else:
                    with self.assertRaises(ValueError): report.load_admitted('/synthetic/data')
                    summarized.assert_not_called()


if __name__ == '__main__':
    unittest.main()

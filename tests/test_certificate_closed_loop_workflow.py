import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from experiments.certificate_closed_loop import workflow


class WorkflowTests(TestCase):
    def test_unrelated_failure_is_never_continued(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            args = SimpleNamespace(data=p/'data', generated=p/'gen', hop=p/'hop', runtimes=p/'runtime', supplemental=p/'sup')
            with patch.object(workflow.run, 'run', side_effect=RuntimeError('Native solver failed')), patch.object(workflow.supplemental, 'measure') as verify:
                with self.assertRaisesRegex(RuntimeError, 'Native solver failed'):
                    workflow.measure(args)
                verify.assert_not_called()

    def test_legacy_failure_is_retained_with_explicit_supplement(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder); (p/'data').mkdir(); (p/'sup').mkdir()
            workflow.run.write(p/'data/validation.json', {'verified': False})
            workflow.run.write(p/'sup/summary.json', {'verified': True})
            args = SimpleNamespace(data=p/'data', generated=p/'gen', hop=p/'hop', runtimes=p/'runtime', supplemental=p/'sup')
            with patch.object(workflow.run, 'run', side_effect=RuntimeError('Physical integrity validation incomplete; evidence retained')), patch.object(workflow.supplemental, 'source_evidence'), patch.object(workflow.supplemental, 'measure', return_value={'verified': True}):
                result = workflow.measure(args)
            self.assertFalse(result['original_validation_verified'])
            self.assertTrue(result['supplementary_complete'])
            self.assertIsNotNone(result['original_exception'])
            self.assertEqual(workflow.run.read(p/'data/validation.json'), {'verified': False})

    def test_supplemental_failure_stays_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder); (p/'data').mkdir(); (p/'sup').mkdir()
            workflow.run.write(p/'data/validation.json', {'verified': True})
            workflow.run.write(p/'sup/summary.json', {'verified': False})
            args = SimpleNamespace(data=p/'data', generated=p/'gen', hop=p/'hop', runtimes=p/'runtime', supplemental=p/'sup')
            with patch.object(workflow.run, 'run', return_value={'verified': True}), patch.object(workflow.supplemental, 'measure', return_value={'verified': False}):
                with self.assertRaisesRegex(RuntimeError, 'Supplementary verification failed'):
                    workflow.measure(args)

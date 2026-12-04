"""Synthetic publication census and admission guards; no experiment outputs."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from figure_source.publication import scout_actuation as figure


def fixture():
    return dict(groups=[dict(phase='measured',order=order,budget_ms=budget,interface=interface,method=method,
        episodes=48,scheduled_releases=1920,scheduled_control_ticks=192000,
        on_time=1920,late=0,busy=0,error=0,unfinished=0,unreleased=0)
        for order,budget in figure.GROUPS for interface in figure.INTERFACES for method in figure.METHODS],
        per_episode=['synthetic']*1152)


class PublicationTests(unittest.TestCase):
    def test_every_interface_method_and_order_is_retained(self):
        rows=figure.measured_rows(fixture())
        self.assertEqual(len(rows),24)
        self.assertEqual({r['interface'] for r in rows},{'step','feedback'})
        self.assertEqual({r['method'] for r in rows},{'full','paces','fixed'})

    def test_reduced_duplicate_or_censored_denominator_is_rejected(self):
        for kind in ('missing','duplicate','episode','release','control_tick'):
            report=fixture()
            if kind=='missing': report['groups'].pop()
            elif kind=='duplicate': report['groups'][-1]=deepcopy(report['groups'][0])
            elif kind=='episode': report['per_episode'].pop()
            elif kind=='release': report['groups'][0]['on_time']=1919
            else: report['groups'][0]['scheduled_control_ticks']-=1
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                figure.measured_rows(report)

    def test_both_phases_are_admitted_before_creating_outputs(self):
        with TemporaryDirectory(prefix='scout-actuation-synthetic-') as directory:
            study,out=Path(directory)/'study',Path(directory)/'output'
            with patch.object(figure.reporting,'load_admitted',side_effect=[None,ValueError('audit failed')]) as load:
                with self.assertRaisesRegex(ValueError,'audit failed'):
                    figure.publish(study,out)
            self.assertEqual([call.args[0].name for call in load.call_args_list],['immediate','measured'])
            self.assertFalse(out.exists())


if __name__=='__main__':
    unittest.main()

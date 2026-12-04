"""Regression checks for the Go2 elapsed-time export under delayed consumer ticks."""
import csv
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from .tick_phase import export, read_csv
else:
    from tick_phase import export, read_csv


def write_csv(path, names, rows):
    with path.open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(names)
        w.writerows(rows)


class ConsumerPhaseTest(unittest.TestCase):
    def test_streaming_archive_matches_directory_and_preserves_long_interval(self):
        with TemporaryDirectory() as temp:
            p=Path(temp)
            trial=p/"raw"/"go2_test"
            trial.mkdir(parents=True)
            np.savez_compressed(trial/"ticks.npz",control_wall_ns=np.array([100,105,112,116])*1_000_000,
                    control_model_ns=np.arange(4)*5_000_000,control_source_index=np.array([[-1,-1],[0,0],[1,0],[2,0]]))
            fields=["run_id","method","cycle","free_text","t_state_rx","t_first_use","tick_phase_ns"]
            case="go2_test"
            write_csv(p/"requests.csv",fields,[
                [case,"paces",0,"without a preceding tick",100_000_000,105_000_000,0],
                [case,"paces",1,"delayed consumer",111_500_000,112_000_000,1_500_000],
                [case,"paces",2,"equal timestamp",112_000_000,116_000_000,2_000_000],
                [case,"paces",3,"fresh",116_100_000,"",1_100_000],
                [case,"paces",4,"missing state timestamp","","",""]])
            write_csv(p/"runs.csv",["run_id","method","clock_origin_ns","observed_requests","consumer_ticks"],
                      [[case,"paces",100_000_000,5,4],["failure","fixed","",0,""]])
            with tarfile.open(p/"raw.tgz","w:gz") as tar:
                tar.add(trial,arcname="some/archive/"+case)
            a=export(p,p/"raw",p/"plain.csv")
            b=export(p,p/"raw.tgz",p/"zipped.csv","some/archive")
            self.assertEqual(a,b)
            self.assertEqual((p/"plain.csv").read_bytes(), (p/"zipped.csv").read_bytes())
            self.assertEqual(a,dict(requests=5,before_first_observed_consumer_tick=1,matched_to_preceding_tick=3,
                                    elapsed_over_5ms=2,missing_state_time=1))
            names,got=read_csv(p/"zipped.csv")
            raw_names,original=read_csv(p/"requests.csv")
            self.assertEqual(names[:len(fields)],raw_names)
            self.assertEqual([{k:r[k] for k in fields} for r in got],original)
            self.assertEqual([r["elapsed_since_previous_actual_control_tick_ns"] for r in got],
                             ["","6500000","7000000","100000",""])
            self.assertEqual([r["ideal_tick_phase_ns"] for r in got],["0","1500000","2000000","1100000",""])
            self.assertEqual(got[2]["previous_actual_control_tick_ns"],"105000000")
            self.assertEqual(got[2]["previous_actual_control_model_ns"],"5000000")
            self.assertEqual(export(p,p/"raw.tgz",p/"zipped.csv"),a)
            with self.assertRaisesRegex(ValueError,"Missing tick records"):
                export(p,p/"raw.tgz",p/"bad.csv","wrong/archive")
            self.assertFalse((p/"bad.csv").exists())


if __name__=="__main__":
    unittest.main()

"""Numerical and failure-path checks for canonical motor search."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from experiments.rotor_tail import cohort
from . import planner


class TestBestFirst(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items=cohort.inputs()[:2]
        cls.model=planner.Prepared(cls.items[0].case)
        archive=Path(__file__).resolve().parents[1]/"rotor_tail/reference/reference.jsonl.gz"
        with gzip.open(archive,"rt") as f:
            cls.oracle=json.loads(next(f))

    def test_guarded_transfer_and_canonical_winner(self):
        row=self.model.plan(self.items[0])
        self.assertEqual(row["T"],self.oracle["T"])
        self.assertEqual(row["native_horizons"],list(row["candidates"]))
        self.assertFalse(row["fallback"])
        for h,floor in row["lower"].items():
            self.assertLessEqual(floor,self.oracle["costs"][str(h)]+1e-8)
        original=self.model.native(self.items[0],row["T"])
        self.assertTrue(np.array_equal(original["controls"],row["controls"]))

    def test_deliberately_wrong_motor_faces(self):
        v=self.items[0]
        fabricated=np.broadcast_to(v.case.umax,(45,4))
        hs=np.array([30,53])
        floors=self.model.transfer(v.case,45,fabricated,hs)
        for h,floor in zip(hs,floors):
            self.assertLessEqual(floor,self.oracle["costs"][str(h)]+1e-8)

    def test_failed_singleton_retries_entire_domain(self):
        v=self.items[0]
        v=replace(v,case=replace(v.case,x0=np.zeros_like(v.case.x0)))
        original=self.model.native
        calls=[]
        def fail_once(item,horizon):
            calls.append(horizon)
            if len(calls)==1:
                return {"status":2,"iterations":25}
            return original(item,horizon)
        with patch.object(self.model,"native",side_effect=fail_once):
            row=self.model.plan(v)
        self.assertTrue(row["fallback"])
        self.assertEqual(row["T"],v.case.first)
        self.assertEqual(row["qps"],len(self.model.hs)+2)
        self.assertEqual(len(row["candidates"]),len(self.model.hs))

    def test_price_independent_maps_share_but_mismatched_model_rejected(self):
        other=planner.Prepared(self.items[1].case,self.model)
        self.assertIs(other.maps,self.model.maps)
        with self.assertRaises(ValueError):
            other.plan(self.items[0])

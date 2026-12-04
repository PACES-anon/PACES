"""CPU-only checks of copy accounting, packed layout and request-local residency."""
import ctypes as ct
from types import SimpleNamespace
import unittest
import numpy as np
from .cuda_driver import DP,I
from .lower_transport import LowerTransport
from experiments.strict_latency.interval_bounds import _pointer


class MinMax:
    def __call__(self,n,a,b,result,reference):
        for i in range(n):
            reference[2*i]=a[i];reference[2*i+1]=b[i]
        return 0


class FakeDriver:
    def __init__(self):
        self.owners=[];self.uploads=[];self.launches=[]
    def allocate(self,size):
        owner=ct.create_string_buffer(size);self.owners.append(owner)
        return DP(ct.addressof(owner))
    def event(self):return None
    def upload(self,target,address,size):
        self.uploads.append((target.value,size));ct.memmove(target.value,address,size)
    def download(self,address,source,size):ct.memmove(address,source.value,size)
    def synchronize(self):pass
    def launch(self,function,parameters,grid,block):
        self.launches.append((function,[p.value for p in parameters],grid,block))
        if function=='fold':
            result=(ct.c_double*2)(-1.,2.);status=I(0)
            ct.memmove(parameters[-2].value,ct.addressof(result),16)
            ct.memmove(parameters[-1].value,ct.addressof(status),4)


def bound(h=60):
    arrays=[np.full(shape,i+1.,dtype=np.float64) for i,shape in enumerate(
        ((h,12,12),(h,12,4),(h,12),(12,),(12,),(12,),(4,),(12,),(4,),(4,)))]
    for array in arrays:array.flags.writeable=False
    return SimpleNamespace(_n=12,_m=4,_cap=h,_arrays=arrays,
        _fixed_args=(12,4,*map(_pointer,arrays),0.2),_model=object())


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.driver=FakeDriver()
        self.transport=LowerTransport(self.driver,{'paces_cuda_lower_terms':'terms','paces_cuda_lower_fold':'fold'},
            SimpleNamespace(library=SimpleNamespace(paces_interval_minmax=MinMax())),lambda *args:1,lambda *args:0)
        self.bound=bound();self.witness=np.ones((60,12))
    def test_cold_upload_includes_model_and_witness(self):
        self.transport.begin_request(1)
        row=self.transport.evaluate(self.bound,self.witness,30,resident=True)
        self.assertEqual(row['upload_bytes'],(204*60+61+30*12)*8)
        self.assertTrue(row['model_uploaded'])
        self.assertEqual(self.transport.host[204*60+60],0.2)
        self.assertEqual(self.driver.launches[-2][1][1:3],[30,60])
        self.assertEqual(row['status'],0)
    def test_same_request_reuses_only_identical_model_and_clears_on_end(self):
        self.transport.begin_request(1)
        self.transport.evaluate(self.bound,self.witness,30,resident=True)
        row=self.transport.evaluate(self.bound,self.witness,35,resident=True)
        self.assertFalse(row['model_uploaded']);self.assertEqual(row['upload_bytes'],35*12*8)
        row=self.transport.evaluate(bound(),self.witness,35,resident=True)
        self.assertTrue(row['model_uploaded'])
        self.transport.end_request();self.transport.begin_request(2)
        self.assertTrue(self.transport.evaluate(self.bound,self.witness,30,resident=True)['model_uploaded'])
    def test_full_copy_never_uses_residency(self):
        self.transport.begin_request(1)
        for i in range(2):self.assertTrue(self.transport.evaluate(self.bound,self.witness,30,resident=False)['model_uploaded'])
    def test_explicit_lifetime_is_required(self):
        with self.assertRaises(RuntimeError):self.transport.evaluate(self.bound,self.witness,30)
        self.transport.begin_request(1)
        with self.assertRaises(RuntimeError):self.transport.begin_request(2)
    def test_host_guard_fallback_does_not_upload_or_launch(self):
        self.transport.begin_request(1);self.transport.guard=lambda *args:0
        before=len(self.driver.uploads)
        row=self.transport.evaluate(self.bound,self.witness,30)
        self.assertEqual(row['path'],'original_cpu_fallback')
        self.assertEqual(len(self.driver.uploads),before);self.assertFalse(self.driver.launches)


if __name__=='__main__':unittest.main()

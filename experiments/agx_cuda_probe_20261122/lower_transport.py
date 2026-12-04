"""Complete synchronous lower-call transport; no planner installation.

The call timer includes admission, packing, copies, both launches, downloads
and final synchronization. Resident reuse is only exact model identity within
one explicit begin_request/end_request lifetime. No numerical certificate is
cached. Device-event diagnostics are opt-in and kept separate from primary
wall-clock acquisition.
"""
import ctypes as ct
from time import perf_counter_ns
import numpy as np
from .cuda_driver import DP, I
from experiments.strict_latency.interval_bounds import DP as CPU_DP, _pointer


class LowerTransport:
    def __init__(self, driver, functions, scalar, native_guard, native_fallback, max_h=256):
        self.driver, self.functions = driver, functions
        self.guard, self.fallback, self.max_h = native_guard, native_fallback, max_h
        self.host = np.empty(216 * max_h + 61, dtype=np.float64)
        self.out = (ct.c_double * 2)()
        self.status = I()
        self.packed = driver.allocate(self.host.nbytes)
        self.terms = driver.allocate(2 * (28 * max_h + 24) * 8)
        self.output = driver.allocate(16)
        self.status_output = driver.allocate(4)
        self.ties = driver.allocate(8)
        self.event_start, self.event_end = driver.event(), driver.event()
        a=np.array([0.,0.,-0.,-0.],dtype=np.float64)
        b=np.array([0.,-0.,0.,-0.],dtype=np.float64)
        result=np.empty(8,dtype=np.float64); reference=np.empty(8,dtype=np.float64)
        function=scalar.library.paces_interval_minmax
        function.argtypes=[I,CPU_DP,CPU_DP,CPU_DP,CPU_DP];function.restype=I
        if function(4,_pointer(a),_pointer(b),_pointer(result),_pointer(reference)):
            raise RuntimeError('Original CPU signed-zero tie calibration failed')
        signs=np.signbit(reference).astype(np.uint8)
        self.tie_values=np.concatenate((signs[0::2],signs[1::2]))
        driver.upload(self.ties,self.tie_values.ctypes.data,8)
        self._active=False; self._resident_model=None; self._request=None
        self.metadata=dict(packed_capacity_doubles=len(self.host),max_h=max_h,
            zero_ties=self.tie_values.tolist(),memory_mode='explicit pageable host copy',
            cache_scope='only immutable exact model identity inside begin_request/end_request',
            online_timer='guard + model/witness packing + H2D + two launches + D2H + synchronization')

    def begin_request(self, token):
        if self._active:
            raise RuntimeError('End previous request before beginning another')
        self._active=True; self._request=token; self._resident_model=None

    def end_request(self):
        self._active=False; self._resident_model=None; self._request=None

    def evaluate(self, bound, witness, h, *, resident=False, device_events=False):
        start=perf_counter_ns()
        if not self._active:
            raise RuntimeError('Explicit request lifetime required')
        if isinstance(h,(bool,np.bool_)) or not isinstance(h,(int,np.integer)) or not 1<=h<=bound._cap:
            raise ValueError('Horizon outside captured model')
        values=np.ascontiguousarray(witness,dtype=np.float64)
        if values.ndim!=2 or values.shape[1]!=bound._n or len(values)<h:
            raise ValueError('Witness does not cover requested horizon')
        args=(int(h),*bound._fixed_args,_pointer(values),ct.cast(ct.addressof(self.out),CPU_DP))
        admitted=bool(self.guard(*args))
        after_guard=perf_counter_ns()
        if not admitted or bound._cap>self.max_h:
            status=self.fallback(*args)
            finish=perf_counter_ns()
            return dict(status=int(status),endpoints_hex=bytes(self.out).hex(),wall_ns=finish-start,
                guard_ns=after_guard-start,path='original_cpu_fallback',model_uploaded=False,
                request=self._request,device_events=False)
        # BoundModel guarantees read-only C-contiguous float64 owners. Retain
        # the exact model owner for identity, never just an id() integer.
        if bound._n!=12 or bound._m!=4 or any(a.flags.writeable for a in bound._arrays):
            raise ValueError('Admitted model must have immutable 12x4 owners')
        model_h=bound._cap
        model_count=204*model_h+61
        upload_model=(not resident) or self._resident_model is not bound._model
        if upload_model:
            offset=0
            for array in bound._arrays:
                flat=array.ravel(order='C')
                np.copyto(self.host[offset:offset+flat.size],flat)
                offset+=flat.size
            if offset!=model_count-1:
                raise AssertionError(('Packed model ABI length',offset,model_count))
            self.host[offset]=bound._fixed_args[-1]
        np.copyto(self.host[model_count:model_count+int(h)*12],values[:h].ravel(order='C'))
        after_pack=perf_counter_ns()
        if upload_model:
            upload_bytes=(model_count+int(h)*12)*8
            self.driver.upload(self.packed,self.host.ctypes.data,upload_bytes)
            self._resident_model=bound._model
        else:
            upload_bytes=int(h)*12*8
            self.driver.upload(DP(self.packed.value+model_count*8),self.host.ctypes.data+model_count*8,upload_bytes)
        after_upload=perf_counter_ns()
        h_arg,model_h_arg=I(int(h)),I(model_h)
        if device_events:
            self.driver.check(self.driver.cuda.cuEventRecord(self.event_start,None),'cuEventRecord(start)')
        count=28*int(h)+24
        self.driver.launch(self.functions['paces_cuda_lower_terms'],
                           [self.packed,h_arg,model_h_arg,self.ties,self.terms],(count+127)//128,128)
        self.driver.launch(self.functions['paces_cuda_lower_fold'],
                           [self.packed,h_arg,model_h_arg,self.terms,self.output,self.status_output],1,1)
        if device_events:
            self.driver.check(self.driver.cuda.cuEventRecord(self.event_end,None),'cuEventRecord(end)')
        after_launch=perf_counter_ns()
        self.driver.download(ct.addressof(self.out),self.output,16)
        self.driver.download(ct.addressof(self.status),self.status_output,4)
        self.driver.synchronize()
        finish=perf_counter_ns()
        device_ms=None
        if device_events:
            value=ct.c_float()
            self.driver.check(self.driver.cuda.cuEventElapsedTime(ct.byref(value),self.event_start,self.event_end),'cuEventElapsedTime')
            device_ms=value.value
        return dict(status=self.status.value,endpoints_hex=bytes(self.out).hex(),wall_ns=finish-start,
            guard_ns=after_guard-start,packing_ns=after_pack-after_guard,
            upload_ns=after_upload-after_pack,launch_api_ns=after_launch-after_upload,
            download_sync_ns=finish-after_launch,device_kernel_ms=device_ms,
            path='cuda',model_uploaded=upload_model,upload_bytes=upload_bytes,
            request=self._request,device_events=bool(device_events))

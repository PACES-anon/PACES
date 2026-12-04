"""Small ctypes-only CUDA/NVRTC transport for an explicitly separate diagnostic.

No CUDA call occurs on import. This module does not install a planner adapter,
change device clocks, compile shared CPU solvers or alter the CPU experiment.
"""
import ctypes as ct
import ctypes.util
import hashlib
from pathlib import Path
from time import perf_counter_ns

P = ct.c_void_p
DP = ct.c_uint64
I = ct.c_int
U = ct.c_uint
SZ = ct.c_size_t


def _load(candidates):
    failures = []
    for name in dict.fromkeys(n for n in candidates if n):
        try:
            return ct.CDLL(name)
        except OSError as exc:
            failures.append(str(exc))
    raise OSError("No usable CUDA library: " + "; ".join(failures))


def _signature(lib, name, arguments, result=I):
    function = getattr(lib, name)
    function.argtypes, function.restype = arguments, result
    return function


class CudaError(RuntimeError):
    pass


class Driver:
    """Own one retained primary context; restore the prior context on close."""
    def __init__(self, device=0, driver_library=None, nvrtc_library=None):
        start = perf_counter_ns()
        if ct.sizeof(P) != 8:
            raise RuntimeError("This diagnostic requires the 64-bit CUDA ABI")
        self.cuda = _load([driver_library, ct.util.find_library("cuda"), "libcuda.so.1"])
        self.nvrtc = _load([nvrtc_library, ct.util.find_library("nvrtc"), "libnvrtc.so.12",
                           "/usr/local/cuda/lib64/libnvrtc.so.12", "/usr/local/cuda/lib64/libnvrtc.so",
                           "/usr/local/cuda/targets/aarch64-linux/lib/libnvrtc.so.12",
                           "/usr/local/cuda/targets/aarch64-linux/lib/libnvrtc.so"])
        self.allocations, self.modules, self.events = [], [], []
        self.retained = False
        self.previous = P()
        self.context = P()
        self.device = I()
        self._declare()
        try:
            self.check(self.cuda.cuInit(0), "cuInit")
            self.check(self.cuda.cuCtxGetCurrent(ct.byref(self.previous)), "cuCtxGetCurrent")
            self.check(self.cuda.cuDeviceGet(ct.byref(self.device), device), "cuDeviceGet")
            self.check(self.cuda.cuDevicePrimaryCtxRetain(ct.byref(self.context), self.device), "cuDevicePrimaryCtxRetain")
            self.retained = True
            self.check(self.cuda.cuCtxSetCurrent(self.context), "cuCtxSetCurrent")
            name = ct.create_string_buffer(128)
            major, minor, version, rtc_major, rtc_minor = I(), I(), I(), I(), I()
            self.check(self.cuda.cuDeviceGetName(name, len(name), self.device), "cuDeviceGetName")
            self.check(self.cuda.cuDeviceComputeCapability(ct.byref(major), ct.byref(minor), self.device), "cuDeviceComputeCapability")
            self.check(self.cuda.cuDriverGetVersion(ct.byref(version)), "cuDriverGetVersion")
            self.rtc_check(self.nvrtc.nvrtcVersion(ct.byref(rtc_major), ct.byref(rtc_minor)), "nvrtcVersion")
            self.arch = f"compute_{major.value}{minor.value}"
            self.metadata = dict(device=name.value.decode(), device_ordinal=device,
                driver_version=version.value, compute_capability=[major.value, minor.value],
                nvrtc_version=[rtc_major.value, rtc_minor.value], driver_library=self.cuda._name,
                nvrtc_library=self.nvrtc._name, setup_ns=perf_counter_ns()-start,
                scope="Diagnostic context; no clock, power or system-policy changes")
        except BaseException:
            self.close()
            raise

    def _declare(self):
        for name, args in {
            "cuInit": [U], "cuDeviceGet": [ct.POINTER(I), I],
            "cuDeviceGetName": [P, I, I], "cuDeviceComputeCapability": [ct.POINTER(I), ct.POINTER(I), I],
            "cuDriverGetVersion": [ct.POINTER(I)], "cuCtxGetCurrent": [ct.POINTER(P)],
            "cuCtxSetCurrent": [P], "cuCtxSynchronize": [],
            "cuDevicePrimaryCtxRetain": [ct.POINTER(P), I], "cuDevicePrimaryCtxRelease_v2": [I],
            "cuModuleLoadDataEx": [ct.POINTER(P), P, U, P, P],
            "cuModuleGetFunction": [ct.POINTER(P), P, ct.c_char_p], "cuModuleUnload": [P],
            "cuMemAlloc_v2": [ct.POINTER(DP), SZ], "cuMemFree_v2": [DP],
            "cuMemcpyHtoD_v2": [DP, P, SZ], "cuMemcpyDtoH_v2": [P, DP, SZ],
            "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, ct.POINTER(P), ct.POINTER(P)],
            "cuGetErrorName": [I, ct.POINTER(ct.c_char_p)],
            "cuGetErrorString": [I, ct.POINTER(ct.c_char_p)],
            "cuEventCreate": [ct.POINTER(P), U], "cuEventRecord": [P, P],
            "cuEventElapsedTime": [ct.POINTER(ct.c_float), P, P], "cuEventDestroy_v2": [P],
        }.items():
            _signature(self.cuda, name, args)
        for name, args in {
            "nvrtcVersion": [ct.POINTER(I), ct.POINTER(I)],
            "nvrtcCreateProgram": [ct.POINTER(P), ct.c_char_p, ct.c_char_p, I, ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p)],
            "nvrtcCompileProgram": [P, I, ct.POINTER(ct.c_char_p)],
            "nvrtcGetProgramLogSize": [P, ct.POINTER(SZ)], "nvrtcGetProgramLog": [P, P],
            "nvrtcGetPTXSize": [P, ct.POINTER(SZ)], "nvrtcGetPTX": [P, P],
            "nvrtcDestroyProgram": [ct.POINTER(P)],
        }.items():
            _signature(self.nvrtc, name, args)
        _signature(self.nvrtc, "nvrtcGetErrorString", [I], ct.c_char_p)

    def check(self, result, operation):
        if result:
            name, detail = ct.c_char_p(), ct.c_char_p()
            self.cuda.cuGetErrorName(result, ct.byref(name))
            self.cuda.cuGetErrorString(result, ct.byref(detail))
            raise CudaError(f"{operation}: {result} {(name.value or b'?').decode()} {(detail.value or b'?').decode()}")

    def rtc_check(self, result, operation, log=""):
        if result:
            detail = self.nvrtc.nvrtcGetErrorString(result)
            raise CudaError(f"{operation}: {result} {(detail or b'?').decode()}\n{log}")

    def compile(self, path, entries):
        start = perf_counter_ns()
        source = Path(path).read_bytes()
        program = P()
        self.rtc_check(self.nvrtc.nvrtcCreateProgram(ct.byref(program), source, Path(path).name.encode(), 0, None, None), "nvrtcCreateProgram")
        options = [f"--gpu-architecture={self.arch}", "--std=c++14", "--fmad=false",
                   "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "--modify-stack-limit=false"]
        args = (ct.c_char_p * len(options))(*(v.encode() for v in options))
        try:
            result = self.nvrtc.nvrtcCompileProgram(program, len(args), args)
            size = SZ()
            self.rtc_check(self.nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
            log = ct.create_string_buffer(max(1, size.value))
            self.rtc_check(self.nvrtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
            self.rtc_check(result, "nvrtcCompileProgram", log.value.decode())
            self.rtc_check(self.nvrtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
            ptx = ct.create_string_buffer(size.value)
            self.rtc_check(self.nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
        finally:
            self.rtc_check(self.nvrtc.nvrtcDestroyProgram(ct.byref(program)), "nvrtcDestroyProgram")
        module = P()
        self.check(self.cuda.cuModuleLoadDataEx(ct.byref(module), ptx, 0, None, None), "cuModuleLoadDataEx")
        self.modules.append(module)
        functions = {}
        for entry in entries:
            function = P()
            self.check(self.cuda.cuModuleGetFunction(ct.byref(function), module, entry.encode()), "cuModuleGetFunction")
            functions[entry] = function
        return functions, dict(source_sha256=hashlib.sha256(source).hexdigest(),
            ptx_sha256=hashlib.sha256(ptx.raw).hexdigest(), options=options, compiler_log=log.value.decode(),
            compile_load_ns=perf_counter_ns()-start)

    def allocate(self, size):
        pointer = DP()
        self.check(self.cuda.cuMemAlloc_v2(ct.byref(pointer), size), "cuMemAlloc")
        self.allocations.append(pointer)
        return pointer

    def upload(self, target, address, size):
        self.check(self.cuda.cuMemcpyHtoD_v2(target, P(address), size), "cuMemcpyHtoD")

    def download(self, address, source, size):
        self.check(self.cuda.cuMemcpyDtoH_v2(P(address), source, size), "cuMemcpyDtoH")

    def launch(self, function, parameters, grid, block):
        # Kernel parameters are pointers to the scalar values (including device
        # pointers), not the device pointers themselves.
        argv = (P * len(parameters))(*(ct.addressof(p) for p in parameters))
        self.check(self.cuda.cuLaunchKernel(function, grid, 1, 1, block, 1, 1, 0, None, argv, None), "cuLaunchKernel")

    def synchronize(self):
        self.check(self.cuda.cuCtxSynchronize(), "cuCtxSynchronize")

    def event(self):
        event = P()
        self.check(self.cuda.cuEventCreate(ct.byref(event), 0), "cuEventCreate")
        self.events.append(event)
        return event

    def close(self):
        if not self.retained:
            return
        errors = []
        for operation, function, values in (
            ("cuEventDestroy", self.cuda.cuEventDestroy_v2, self.events),
            ("cuMemFree", self.cuda.cuMemFree_v2, self.allocations),
            ("cuModuleUnload", self.cuda.cuModuleUnload, self.modules)):
            for value in reversed(values):
                result = function(value)
                if result: errors.append((operation, result))
        self.events.clear(); self.allocations.clear(); self.modules.clear()
        self.cuda.cuCtxSetCurrent(self.previous)
        result = self.cuda.cuDevicePrimaryCtxRelease_v2(self.device)
        self.retained = False
        if result: errors.append(("cuDevicePrimaryCtxRelease", result))
        if errors: raise CudaError(f"CUDA cleanup errors: {errors}")

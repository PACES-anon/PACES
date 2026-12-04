"""Unprivileged, optional calling-thread PMU groups; no permission workaround."""
import ctypes as ct
import fcntl
import os
import platform
import struct

GROUPS = {"none": (), "compute": (("cycles", 0), ("instructions", 1)),
          "memory": (("cycles", 0), ("instructions", 1), ("cache_references", 2), ("cache_misses", 3)),
          "branches": (("cycles", 0), ("instructions", 1), ("branches", 4), ("branch_misses", 5))}


def difference(before, after):
    if before is None or after is None:
        return None
    enabled = after["enabled_ns"]-before["enabled_ns"]
    running = after["running_ns"]-before["running_ns"]
    raw = {k: after["raw"][k]-before["raw"][k] for k in before["raw"]}
    if min([enabled, running, *raw.values()]) < 0:
        return {"error": "PMU counter decrease", "raw": raw, "enabled_ns": enabled, "running_ns": running}
    ratio = running/enabled if enabled > 0 else None
    return {"raw": raw, "enabled_ns": enabled, "running_ns": running,
            "running_fraction": ratio, "usable_fraction": ratio is not None and ratio >= .90,
            "scaled": {k: v*enabled/running for k, v in raw.items()} if running > 0 else None}


class Group:
    def __init__(self, name):
        self.events = GROUPS[name]
        self.fds = []
        self.metadata = {"group": name, "events": [n for n, _ in self.events],
            "available": False, "error": None, "scope": "calling thread, user space only; no child inheritance"}
        self.errors = []
        if not self.events:
            self.metadata["reason"] = "not requested"
            return
        number = {"x86_64": 298, "aarch64": 241}.get(platform.machine())
        if platform.system() != "Linux" or number is None:
            self.metadata["reason"] = "unsupported operating system or syscall architecture"
            return
        libc = ct.CDLL(None, use_errno=True)
        libc.syscall.restype = ct.c_long
        try:
            for _, config in self.events:
                # PERF_ATTR_SIZE_VER0 = 64. Counting only, no sampling fields.
                # read_format: TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING | GROUP.
                # flags: disabled | exclude_kernel | exclude_hv.
                attr = ct.create_string_buffer(struct.pack("=IIQQQQQ", 0, 64, config, 0, 0, 11, 1 | 32 | 64)+bytes(16))
                fd = libc.syscall(ct.c_long(number), ct.byref(attr), ct.c_int(0), ct.c_int(-1),
                                  ct.c_int(self.fds[0] if self.fds else -1), ct.c_ulong(8))
                if fd < 0:
                    err = ct.get_errno()
                    raise OSError(err, os.strerror(err))
                self.fds.append(fd)
            self.metadata["available"] = True
        except OSError as exc:
            self.metadata.update(error=str(exc), errno=exc.errno)
            self.close()

    def start(self):
        if not self.fds:
            return
        try:
            fcntl.ioctl(self.fds[0], 0x2403, 1)  # RESET, group
            fcntl.ioctl(self.fds[0], 0x2400, 1)  # ENABLE, group
        except OSError as exc:
            self.errors.append({"operation": "start", "error": str(exc), "errno": exc.errno})
            self.close()

    def stop(self):
        if self.fds:
            try:
                fcntl.ioctl(self.fds[0], 0x2401, 1)
            except OSError as exc:
                self.errors.append({"operation": "stop", "error": str(exc), "errno": exc.errno})
                self.close()

    def read(self):
        if not self.fds:
            return None
        try:
            data = os.read(self.fds[0], 24+8*len(self.events))
            if len(data) != 24+8*len(self.events):
                raise ValueError("Incomplete PMU group read (possibly unschedulable group)")
            count, enabled, running, *values = struct.unpack("="+"Q"*(3+len(self.events)), data)
            if count != len(self.events):
                raise ValueError("PMU group event census changed")
            return {"enabled_ns": enabled, "running_ns": running,
                    "raw": dict(zip((n for n, _ in self.events), values, strict=True))}
        except (OSError, ValueError) as exc:
            self.errors.append({"operation": "read", "error": str(exc), "errno": getattr(exc, "errno", None)})
            self.close()
            return None

    def close(self):
        for fd in self.fds:
            os.close(fd)
        self.fds = []

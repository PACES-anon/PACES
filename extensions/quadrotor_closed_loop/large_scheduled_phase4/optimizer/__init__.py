"""PACES-only local results transport; the worker still finishes the canonical independent audit."""
from pathlib import Path
import json
import marshal
import mmap
import os
import subprocess
import tempfile
from time import perf_counter_ns

BUFFER_BYTES = 4 * 1024 * 1024


def make_worker(spec, config, generated, hop, specs):
    from experiments.onboard_three_arm import replay

    class Worker(replay.Worker):
        def __init__(self):
            self.arm = "paces"
            generated.mkdir(parents=True, exist_ok=False)
            self.log = (generated / "worker.log").open("w")
            self.storage = tempfile.TemporaryFile()
            self.storage.truncate(BUFFER_BYTES)
            self.buffer = mmap.mmap(self.storage.fileno(), BUFFER_BYTES)
            self.sequence = 0
            env = os.environ.copy() | spec["env"]
            env["DISPATCH_WORKER_RUNTIMES"] = str(specs.resolve())
            env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[1]),
                                                str(replay.ROOT), env.get("PYTHONPATH", "")))
            env["PACES_REPLY_BUFFER_FD"] = str(self.storage.fileno())
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                env[key] = "1"
            self.process = subprocess.Popen(
                [spec["python"], "-B", "-u", "-m", "optimizer.worker"],
                cwd=replay.ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.log, pass_fds=(self.storage.fileno(),), text=True, bufsize=1)
            try:
                self.metadata = self.call(dict(action="initialize", mode=self.arm, config=config,
                                                generated=str(generated.resolve()), hop=str(hop.resolve())))
                self.metadata["paces_transport"] = "private-mmap-once-v2"
            except BaseException:
                self.close()
                raise

        def call(self, message):
            begin = perf_counter_ns()
            reply = super().call(message)
            if "binary_record_size" not in reply:
                return reply
            size = reply["binary_record_size"]
            if (message["action"] != "request" or not 0 < size <= BUFFER_BYTES
                    or reply["sequence"] != self.sequence + 1):
                raise ValueError("Unexpected PACES result frame")
            self.sequence = reply["sequence"]
            record = marshal.loads(self.buffer[:size])
            if not isinstance(record, dict) or "independent_queue_check" not in record:
                raise ValueError("Incomplete independently checked plan")
            stamps = reply["stage_stamps"]
            record["paces_delivery_stamps_ns"] = stamps
            record["paces_delivery_ns"] = {
                key: stamps[key + "_end"] - stamps[key + "_begin"]
                for key in ("independent_check", "normalize", "pack")
            }
            return dict(record=record, scope=reply["scope"], rpc_roundtrip_ns=perf_counter_ns()-begin)

        def close(self):
            try:
                return super().close()
            finally:
                self.buffer.close()
                self.storage.close()

    return Worker()

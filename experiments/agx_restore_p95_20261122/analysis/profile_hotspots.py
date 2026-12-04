"""Diagnostic-only cProfile and candidate QP component capture.

Never imported by a production/timed worker. Nine archived inputs cover three
first, three cycle-7 and three cycle-19 requests; diagnostic clocks are not
latency evidence and are not pooled with the registered experiment.
"""
import argparse
import cProfile
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys


def worker():
    from experiments.agx_arm_cert_20261122 import kernels, worker as original
    destination = Path(os.environ["PACES_DIAGNOSTIC_OUT"])
    if destination.exists():
        raise FileExistsError(destination)
    installer = kernels.install
    records = []

    def install(controller, generated, variant):
        controller = installer(controller, generated, variant)
        pool_solve = controller.pool.solve
        request = controller.request
        qp_records = []

        def solve(model, horizon, slow=False):
            result = pool_solve(model, horizon, slow=slow)
            qp_records.append({"horizon": horizon, "wall_ns": result.get("wall_ns"),
                               "components_ns": result.get("component_ns"),
                               "iterations": result.get("iterations"),
                               "solver_time_s": result.get("solver_time_s")})
            return result

        def profiled_request(*args, **kwargs):
            qp_records.clear()
            profile = cProfile.Profile()
            result = profile.runcall(request, *args, **kwargs)
            stats = pstats.Stats(profile)
            entries = [{"file": key[0], "line": key[1], "name": key[2],
                        "primitive_calls": v[0], "calls": v[1],
                        "self_s": v[2], "cumulative_s": v[3]}
                       for key, v in stats.stats.items()]
            records.append({"request_index": len(records), "T": result.get("T"),
                            "qps": list(qp_records),
                            "profile": sorted(entries, key=lambda v: -v["cumulative_s"]),
                            "certificate_ns": result.get("certificate_ns"),
                            "policy_component_ns": result.get("policy_component_ns")})
            return result

        controller.pool.solve = solve
        controller.request = profiled_request
        return controller

    kernels.install = install
    try:
        sys.argv = sys.argv[:1]
        original.main()
    finally:
        kernels.install = installer
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"role": "diagnostic_only_not_formal_latency",
                                          "records": records}, indent=2) + "\n")


def run(args):
    from experiments.onboard_three_arm import replay as baseline
    from experiments.onboard_hover_replay import runtime
    from experiments.agx_arm_cert_20261122 import replay
    from experiments.certificate_closed_loop.audit import decision_hash

    class Client(baseline.Worker):
        def __init__(self, spec, config):
            self.arm = "arm_cert_paces"
            generated = args.out / "generated"
            generated.mkdir(parents=True, exist_ok=False)
            self.log = (generated / "worker.log").open("w")
            env = os.environ.copy() | spec["env"]
            env.update(DISPATCH_WORKER_RUNTIMES=str(args.runtimes.resolve()),
                       PYTHONPATH=str(replay.ROOT)+os.pathsep+env.get("PYTHONPATH", ""),
                       PACES_AGX_VARIANT="arm_cert",
                       PACES_DIAGNOSTIC_OUT=str((args.out / "profile.json").resolve()),
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m",
                "experiments.agx_restore_p95_20261122.analysis.profile_hotspots", "--worker"],
                cwd=replay.ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.log, text=True, bufsize=1)
            try:
                self.metadata = self.call({"action":"initialize", "mode":"paces", "config":config,
                    "generated":str(generated.resolve()), "hop":str(args.hop.resolve())})
            except BaseException:
                self.close()
                raise

    args.out.mkdir(parents=True, exist_ok=False)
    samples, historical, hashes = baseline.archive()
    indices = replay.fixture_indices(samples, smoke=True)
    spec = runtime.runtime_provenance(args.runtimes)["specification"]["current"]
    client = Client(spec, historical["provenance"]["config"])
    records = []
    try:
        for index in indices:
            sample = samples[index]
            reply = client.request(sample)["record"]
            records.append({"fixture":index, "cycle":sample["cycle"],
                            "input_sha256":sample["input_sha256"],
                            "decision_sha256":decision_hash(reply)})
            print(f"diagnostic {len(records)}/9", flush=True)
    finally:
        closed = client.close()
    (args.out / "inputs.json").write_text(json.dumps({"records":records, "input_hashes":hashes,
        "source_manifest":replay.source_manifest(), "worker_setup":client.metadata,
        "worker_closed":closed}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    for key in ("out", "runtimes", "hop"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        run(args)

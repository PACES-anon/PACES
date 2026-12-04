"""Isolated eight-start engineering experiment. No formal data or deadlines drive its pilot."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import FunctionType

import numpy as np

from experiments.certificate_closed_loop import run as inherited
from experiments.strict_runtime import audit, factory, run

from . import cold_face

ARMS = ("full", "paces", "direct_face", "fixed_refined")
MODULE = "experiments.strict_runtime.engineering.cold_face_dev"


def make_controller(mode, config, generated):
    ctl = factory.make_controller("paces" if mode == "direct_face" else mode, config, generated)
    if mode == "direct_face":
        cold_face.install(ctl)
    return ctl


def native_worker():
    # Retain the frozen worker's real timed_request, reset/restore, native
    # validation, verification options and IPC. Bind its relative factory import
    # only in this separate engineering process.
    original = inherited.worker
    fn = FunctionType(
        original.__code__,
        dict(original.__globals__, __package__=__package__, __spec__=__spec__),
        original.__name__,
    )
    sys.modules[__package__ + ".factory"] = sys.modules[__name__]
    fn()


class Worker(inherited.Worker):
    def __init__(self, spec, out, mode, config, hop):
        out.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy() | spec["env"]
        env["PYTHONPATH"] = str(cold_face.ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[key] = "1"
        self.log = (out / "worker.log").open("w")
        self.process = subprocess.Popen(
            [spec["python"], "-u", "-B", "-m", MODULE, "--worker"],
            cwd=cold_face.ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
        )
        try:
            self.metadata = self._result(
                {
                    "action": "initialize",
                    "mode": mode,
                    "config": config,
                    "generated": str(out.resolve()),
                    "hop": str(hop.resolve()),
                }
            )
        except BaseException:
            self.process.terminate()
            self.process.wait()
            self.log.close()
            raise


def proof_audit(full, candidate):
    if "error" in full or "error" in candidate:
        return {"valid": False, "reason": "unusable return"}
    s = candidate["search_trace"][0]
    details = s["cold_direct_face"]
    canonical = {r["N"]: r for r in full["search_trace"][0]["solved"]}
    if details["fallback"] is not None:
        return {
            "valid": False,
            "fallback": details["fallback"],
            "reason": "unexpected frozen fallback in development fixtures",
        }
    selected = s["selected_horizon"]
    pilot = details["pilot"]
    u = canonical[pilot]["verified_cost_upper"]
    excluded = {int(h): row for h, row in s["excluded"].items()}
    checks = {
        "domain": set(canonical) == set(cold_face.DOMAIN),
        "coverage": set(s["order"]).isdisjoint(excluded)
        and set(s["order"]) | set(excluded) == set(canonical),
        "ranks": selected == min(canonical, key=lambda h: (canonical[h]["verified_cost_upper"], h)),
        "upper": u == details["strict_reference_upper"],
        "strict_separation": all(
            np.isfinite(x["lower"])
            and x["upper"] == u
            and x["lower"] > u
            and x["lower"] <= canonical[h]["verified_cost_upper"]
            for h, x in excluded.items()
        ),
        "solved": all(
            canonical[x["N"]]["verified_cost_upper"] == x["verified_cost_upper"] for x in s["solved"]
        ),
    }
    return {"valid": all(checks.values()), "checks": checks, "pilot": pilot, "excluded": sorted(excluded)}


def measure(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.sched_setaffinity(0, {args.cpu})
    config = run.declaration()["config"]
    deps = args.root / "native-avx/worker_runtimes.json"
    spec = json.loads(deps.read_text())["current"]
    bank = cold_face.library()

    def signature(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    sources = {
        str(x.relative_to(cold_face.ROOT)): signature(x)
        for x in [Path(__file__), Path(cold_face.__file__), cold_face.INPUTS, cold_face.FIXTURES]
    }
    run.write(
        out / "registration.json",
        dict(
            engineering_only=True,
            training="weighted nearest development start; leave coincident state out",
            config=config,
            sources=sources,
            inputs=[{"id": n, "x0": x.tolist(), "development_label": h} for n, x, h in bank],
            passes=args.passes,
            budgets="offline time to complete validated queue; closed-loop installation is outside this study",
            affinity=sorted(os.sched_getaffinity(0)),
            runtime_spec_sha256=signature(deps),
            formal_source_map=run.source_map(),
        ),
    )
    workers = {}
    metrics = {m: [] for m in ARMS}
    passed = examples = 0
    try:
        for m in ARMS:
            workers[m] = Worker(spec, args.generated / m, m, config, args.root / "hop")
        run.write(out / "setup.json", {m: w.metadata for m, w in workers.items()})
        with gzip.open(out / "paired_returns.jsonl.gz", "wt") as dst:
            for p in range(args.passes):
                ids = range(len(bank)) if p % 2 == 0 else reversed(range(len(bank)))
                for i in ids:
                    label, x, _ = bank[i]
                    sample = dict(state=x.tolist(), previous_controls=None, elapsed_stages=0)
                    shift = (p + i) % len(ARMS)
                    order = ARMS[shift:] + ARMS[:shift]
                    outputs = {m: workers[m].request(sample)["record"] for m in order}
                    checks = {
                        m: audit.compare(outputs["full"], outputs[m]) for m in ("paces", "direct_face")
                    }
                    proofs = proof_audit(outputs["full"], outputs["direct_face"])
                    for m, q in outputs.items():
                        metrics[m].append(
                            (q["wall_ns"], bool("error" not in q), bool(q.get("independent_queue_check")))
                        )
                    good = (
                        all(x["bitwise"] for x in checks.values())
                        and proofs["valid"]
                        and all(q.get("independent_queue_check") for q in outputs.values())
                    )
                    passed += int(good)
                    examples += 1
                    dst.write(
                        json.dumps(
                            dict(
                                pass_index=p,
                                fixture=label,
                                input=sample,
                                order=order,
                                outputs=outputs,
                                checks=checks,
                                proof=proofs,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                print("development pass", p + 1, "complete", flush=True)
    finally:
        closed = {}
        for m, w in workers.items():
            closed[m] = w.close()
        run.write(out / "closed.json", closed)
    stats = {
        m: dict(
            attempts=len(r),
            valid=sum(ok for _, ok, _ in r),
            median_ms=float(np.median([a / 1e6 for a, _, _ in r])),
            p95_ms=float(np.percentile([a / 1e6 for a, _, _ in r], 95)),
            max_ms=max(t for t, _, _ in r) / 1e6,
            complete_by_5ms=sum(t <= 5000000 and ok for t, ok, _ in r),
            independent_rollout_passes=sum(ch for _, _, ch in r),
        )
        for m, r in metrics.items()
    }
    summary = dict(
        pairs=examples,
        passing=passed,
        stats=stats,
        numerical_identity_and_proof=passed == examples,
        scope="development cold same-input full returns, no closed-loop installation or flight-cost measure",
    )
    run.write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if passed != examples:
        raise RuntimeError("Incomplete identity or proof validation; raw returns retained")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--generated", type=Path)
    p.add_argument("--cpu", type=int, default=23)
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--worker", action="store_true")
    a = p.parse_args()
    if a.worker:
        return native_worker()
    if not a.root or not a.out or not a.generated or a.passes < 1:
        p.error("Supply populated rental root, fresh output and kernel directories, positive passes")
    measure(a)


if __name__ == "__main__":
    main()

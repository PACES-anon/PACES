"""Eight development fixtures with archived real canonical candidate answers and live native proofs."""

import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.certificate_reuse.controller import RequestVerifier
from experiments.fixed_nmpc import backend as physical
from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.runtime_tail.native_backend import NativeFlight
from experiments.shared_face.engineering.bounder import NativeBounds
from experiments.strict_latency.interval_bounds import prepare
from experiments.strict_runtime.certificate import PairedBounds

from . import cold_face, cold_face_dev


def run(generated):
    bank = cold_face.library()
    native = NativeFlight(generated, pointer_mode="address", output_mode="arrays")
    case = native.case
    bounder = NativeBounds(
        generated, bound_engine="multirhs", stop_on_exclusion=True, pointer_mode="address"
    )
    engine = PairedBounds(prepare(generated / "interval", variant="neighbors"), generated)
    verifier = RequestVerifier(engine)
    rows = []
    with gzip.open(cold_face.FIXTURES, "rt") as stream:
        for name, x, _ in bank:
            row = json.loads(next(stream))
            full = row["outputs"]["full"]
            recorded = {s["N"]: s for s in full["search_trace"][0]["solved"]}
            obs = physical.relative(x.copy()) + physical.GOAL
            u = np.zeros((60, 4))
            traj = native.rollout(obs, u)
            a, b, d = native.linearize(traj, u)
            m = LocalQuadraticModel(
                a, b, d, obs, physical.GOAL, case.q, case.r, case.qf, case.umin, case.umax, 1.0
            )

            def recover(_m, h):
                r = recorded[h]
                return dict(
                    J=r["J"],
                    raw_controls=np.asarray(r["raw_controls"]),
                    controls=np.asarray(r["controls"]),
                    status=0,
                    iterations=r["iterations"],
                    residuals=r["residuals"],
                )

            verifier.begin()
            upper = {n: verifier.upper(m, recorded[n]["controls"]) for n in cold_face.DOMAIN}
            if not all(v.usable for v in upper.values()):
                raise ArithmeticError("Unusable local Full upper")
            local_full = dict(
                search_trace=[
                    dict(solved=[dict(N=n, verified_cost_upper=v.upper) for n, v in upper.items()])
                ]
            )
            verifier.finish()
            verifier.begin()
            found = cold_face.search(
                m,
                SimpleNamespace(solve=recover),
                cold_face.DOMAIN,
                30,
                "paces",
                None,
                bounder,
                bank=bank,
                verifier=verifier,
                cold_start=True,
                max_interval_checks=15,
            )
            verifier.finish()
            proof = cold_face_dev.proof_audit(local_full, dict(search_trace=[found.trace]))
            h = found.horizon
            r = recorded[h]
            checked = (
                all(
                    np.asarray(found.solution[k], dtype="<f8").tobytes()
                    == np.asarray(r[k], dtype="<f8").tobytes()
                    for k in ("controls", "raw_controls", "J")
                )
                and h == full["T"]
                and proof["valid"]
            )
            if not checked:
                raise ArithmeticError(f"Incomplete development proof or control identity for {name}")
            tr = found.trace
            rows.append(
                dict(
                    name=name,
                    selected=h,
                    full_horizon=full["T"],
                    matches=checked,
                    pilot=tr["cold_direct_face"]["pilot"],
                    neighbour=tr["cold_direct_face"]["nearest_development_start"],
                    solved=tr["order"],
                    excluded=tr["excluded"],
                    complete_strict_checks=tr["cold_direct_face"]["lower_calls"],
                )
            )
    return dict(
        scope="Native original-box proof with genuine archived per-horizon QP outputs. This replay does not run native QP/SQP and contains no online latency or final motor sequence measurements.",
        pair_count=len(rows),
        groups=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generated", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = run(a.generated)
    with a.out.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

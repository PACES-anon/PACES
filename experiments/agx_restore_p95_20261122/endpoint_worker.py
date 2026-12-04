"""Diagnostic-only shadow of every actual certificate call; never a timing arm.

The production worker never imports this module. Both native functions receive
the identical frozen pointer arguments synchronously; status and both binary64
endpoints must match byte for byte. Original controller outputs are retained.
"""
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path

from . import kernels, worker


def main():
    destination = Path(os.environ["PACES_RESTORE_ENDPOINT_AUDIT"])
    if destination.exists():
        raise FileExistsError(destination)
    original_install = kernels.install
    calls = []
    failed = False

    def checked_install(controller, generated, variant):
        paired = controller.verifier.engine
        reference = paired.reference
        old = {"lower": paired.function,
               "upper": reference.library.paces_interval_upper,
               "floor": reference.library.paces_interval_floor}
        controller = original_install(controller, generated, variant)
        new = {"lower": paired.function,
               "upper": reference.library.paces_interval_upper,
               "floor": reference.library.paces_interval_floor}
        supported = paired.restore_lower_library.paces_restore_lower_supported

        def shadow(kind):
            def evaluate(*args):
                nonlocal failed
                expected = (ct.c_double * 2)()
                old_status = old[kind](*args[:-1], expected)
                new_status = new[kind](*args)
                a = ct.string_at(ct.addressof(expected), 16)
                b = ct.string_at(args[-1], 16)
                match = old_status == new_status and a == b
                calls.append({"call": len(calls), "kind": kind,
                              "horizon": int(args[0]), "n": int(args[1]),
                              "m": int(args[2]), "original_status": old_status,
                              "candidate_status": new_status,
                              "original_endpoints_hex": a.hex(),
                              "candidate_endpoints_hex": b.hex(), "match": match,
                              "arm_lower_admitted": bool(supported(*args)) if kind == "lower" else None})
                if not match:
                    failed = True
                    raise AssertionError(calls[-1])
                return new_status
            return evaluate

        paired.function = shadow("lower")
        reference.library.paces_interval_upper = shadow("upper")
        reference.library.paces_interval_floor = shadow("floor")
        return controller

    kernels.install = checked_install
    try:
        worker.main()
    finally:
        kernels.install = original_install
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({
            "role": "diagnostic_shadow_endpoints_not_latency_evidence",
            "passed": bool(calls) and not failed,
            "counts": dict(Counter(row["kind"] for row in calls)),
            "calls": calls}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

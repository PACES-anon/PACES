"""Development-only cold pilot and original-box certificate; never used by the formal factory."""

import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns
from types import FunctionType, SimpleNamespace

import numpy as np

from experiments.nonlinear_screen.controller import SearchResult
from experiments.strict_latency import search as frozen
from experiments.strict_runtime import bootstrap

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "experiments/strict_latency/engineering/cold_order/returns.jsonl.gz"
INPUTS = ROOT / "experiments/shared_face/inputs.json"
DOMAIN = tuple(range(30, 61, 5))
ERRORS = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)
PROPOSAL_ERRORS = ERRORS + (KeyError, TypeError)


def library():
    """Source labels solely from the eight development Full returns, in registered order."""
    starts = [s for s in json.loads(INPUTS.read_text())["starts"] if s["cohort"] == "development"]
    if len(starts) != 8:
        raise ValueError("Expected eight development starts")
    with gzip.open(FIXTURES, "rt") as stream:
        rows = [json.loads(next(stream)) for _ in starts]
    for i, (s, r) in enumerate(zip(starts, rows, strict=True)):
        if (
            r["pass_index"] != 0
            or r["fixture"] != i
            or r["sample"]["start_id"] != s["start_id"]
            or r["sample"]["previous_controls"] is not None
            or r["sample"]["elapsed_stages"] != 0
            or s["x0"] != r["sample"]["state"]
            or "error" in r["outputs"]["full"]
            or r["outputs"]["full"]["T"] not in DOMAIN
        ):
            raise ValueError("Frozen development fixture mismatch")
    return [
        (s["start_id"], np.array(s["x0"]), r["outputs"]["full"]["T"])
        for s, r in zip(starts, rows, strict=True)
    ]


def predict(model, bank):
    # Exclude EVERY coincident input. The cold nominal normalizes attitude;
    # roundoff of subtract/add goal is covered by the absolute tolerance.
    eligible = [
        (np.dot(model.q, (model.x0 - x) ** 2), name, h)
        for name, x, h in bank
        if not np.all(np.abs(model.x0 - x) <= 1e-12)
    ]
    if not eligible:
        raise ValueError("No independent development neighbour")
    _, name, n = min(eligible)
    return name, int(n)


def search(model, pool, horizons, seed, mode, gain, bounder, *, bank, **options):
    started = perf_counter_ns()
    candidates_ns = proof_ns = 0
    order = []

    def delegate(reason):
        # The caller retains this entire attempt inside its complete request timer.
        # Account even failed canonical trials alongside the subsequent frozen search.
        overhead = perf_counter_ns() - started
        original = frozen.search if bounder is None else bootstrap._search
        result = original(model, pool, horizons, seed, mode, gain, bounder, **options)
        result.trace["candidate_solves"] += len(order)
        result.trace["canonical_candidate_call_ns"] += candidates_ns
        result.trace["certificate_ns"] += max(0, overhead - candidates_ns)
        result.trace["cold_direct_face"] = {
            "fallback": reason,
            "attempted": order,
            "spent_ns": overhead,
            "candidate_call_ns": candidates_ns,
            "proof_ns": proof_ns,
        }
        return result

    if not (
        mode == "paces"
        and options.get("cold_start")
        and tuple(horizons) == DOMAIN
        and model.cap == 60
        and len(model.q) == 12
        and len(model.r) == 4
        and bounder is not None
        and getattr(bounder, "shared_face", None) is not None
        and options.get("max_interval_checks") != 0
    ):
        return delegate("unsupported input or non-cold request")
    verifier = options["verifier"]
    results = {}
    comparisons = {}
    excluded = {}
    evidence = []

    def solve(h):
        nonlocal candidates_ns, proof_ns
        t = perf_counter_ns()
        order.append(h)
        try:
            res = pool.solve(model, h)
        finally:
            candidates_ns += perf_counter_ns() - t
        if res.get("error") or res.get("status") != 0 or not np.isfinite(res.get("J", np.nan)):
            raise ArithmeticError(f"Unresolved canonical return at {h}")
        t = perf_counter_ns()
        try:
            v = verifier.upper(model, res["controls"])
            if not frozen._finite_interval(v):
                raise ArithmeticError(f"Unusable candidate upper at {h}")
            results[h] = dict(res, verified_cost_lower=float(v.lower), verified_cost_upper=float(v.upper))
        finally:
            proof_ns += perf_counter_ns() - t

    try:
        neighbour, pilot = predict(model, bank)
        solve(pilot)
    except ERRORS as exc:
        return delegate(str(exc))
    upper = results[pilot]["verified_cost_upper"]
    targets = [h for h in DOMAIN if h != pilot]
    # Only the pilot controls up to h and zero tail propose a common active face.
    # The dummy free arrays are ignored by the native face classification when
    # seed length is cap. They do not enter the verified lower-bound function.
    t = perf_counter_ns()
    try:
        padded = np.zeros((model.cap, len(model.r)))
        padded[:pilot] = results[pilot]["controls"]
        free = {h: (None, None, padded[:h]) for h in targets}
        face = bounder.shared_face.evaluate(
            model,
            targets,
            padded,
            free,
            passes=1,
            face_tolerance=bounder.face_tolerance,
            cutoff=np.inf,
            diagnostics=True,
        )
        if len(face["multipliers"]) != len(targets) or len(face["shared_status"]) != len(targets):
            raise ValueError("Incomplete active-face proposal batch")
    except PROPOSAL_ERRORS as exc:
        proof_ns += perf_counter_ns() - t
        return delegate(str(exc))
    proof_ns += perf_counter_ns() - t
    limit = options.get("max_interval_checks")
    if limit is None:
        limit = len(targets)
    for h, y, status in zip(targets, face["multipliers"], face["shared_status"], strict=True):
        if len(comparisons) >= limit:
            break
        t = perf_counter_ns()
        try:
            v = verifier.lower(model, y, horizon=h)
            if frozen._finite_interval(v):
                comparisons[h] = {
                    "lower": float(v.lower),
                    "upper": float(v.upper),
                    "incumbent_upper": upper,
                    "native_proposal_status": int(status),
                }
                if v.lower > upper:
                    excluded[h] = {
                        "lower": float(v.lower),
                        "upper": upper,
                        "guard": 0.0,
                        "verified": True,
                        "comparison": "strict_interval_separation",
                    }
            else:
                comparisons[h] = {"unusable": v.reason}
        except ERRORS as exc:
            comparisons[h] = {"unusable": str(exc)}
        finally:
            proof_ns += perf_counter_ns() - t
    for h in targets:
        if h not in excluded:
            try:
                solve(h)
            except ERRORS as exc:
                return delegate(str(exc))
    n = min(results, key=lambda h: (results[h]["verified_cost_upper"], h))
    chosen = results[n]
    ranking = "verified_feasible_cost_upper_then_earliest_horizon"
    for h, r in results.items():
        evidence.append(
            dict(
                N=h,
                J=float(r["J"]),
                verified_cost_lower=r["verified_cost_lower"],
                verified_cost_upper=r["verified_cost_upper"],
                iterations=r.get("iterations"),
                residuals=r.get("residuals"),
                controls=r["controls"],
                raw_controls=r.get("raw_controls", r["controls"]),
            )
        )
    trace = {
        "horizons": DOMAIN,
        "selected_horizon": n,
        "local_QP_J": float(chosen["J"]),
        "selected_upper_score": chosen["verified_cost_upper"],
        "ranking": ranking,
        "order": order,
        "candidate_solves": len(order),
        "excluded": excluded,
        "canonical_candidate_call_ns": candidates_ns,
        "solved": evidence,
        "cold_direct_face": {
            "fallback": None,
            "pilot": pilot,
            "nearest_development_start": neighbour,
            "lower_calls": comparisons,
            "strict_reference_upper": upper,
            "proof_ns": proof_ns,
        },
        "screening_policy": "strict_direct_face",
    }
    trace["certificate_ns"] = max(0, perf_counter_ns() - started - candidates_ns)
    return SearchResult(n, chosen, trace)


def install(controller):
    if type(controller) is not bootstrap.LeanController:
        raise ValueError("Development probe expects the registered compact PACES controller")
    bank = library()

    def screening(*args, **kwargs):
        return search(*args, bank=bank, **kwargs)

    original = controller._request.__func__
    fn = FunctionType(
        original.__code__,
        dict(original.__globals__, screening=SimpleNamespace(search=screening)),
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    fn.__kwdefaults__ = original.__kwdefaults__
    # Use a distinct class per instrumented worker. No controller self-cycle or
    # external global function replacement. The controller's lifetime is unchanged.
    controller.__class__ = type("DirectFaceController", (bootstrap.LeanController,), {"_request": fn})
    controller.metadata["engineering_cold_direct_face"] = {
        "training_archive": hashlib.sha256(FIXTURES.read_bytes()).hexdigest(),
        "input_archive": hashlib.sha256(INPUTS.read_bytes()).hexdigest(),
        "policy": "Leave coincident development inputs out. Original upper scores and strict lower checks; enumerate all unresolved horizons.",
    }

"""Shared synchronous observation-to-canonical-queue entry for fixed and feedback trials."""
from dataclasses import replace
from time import perf_counter_ns

from experiments.persson_ldl import bench as native_bench, problem
from experiments.persson_ldl.native import Sweep
from experiments.rotor_tail import bounds, window

np = native_bench.np
SETTINGS = native_bench.SETTINGS["rotor"]


def prepare(items, modes=("full","window","fast")):
    """Prepare request-independent data once, using the identity of each model."""
    items = list(items)
    cache = {}
    setup = {}
    tick = perf_counter_ns()
    if "window" in modes:
        setup["relaxed"] = problem.prepare(items)
        setup["transfer"] = bounds.prepare(items)
        setup["window"] = window.prepare(items)
    if "fast" in modes or "ordering" in modes:
        from .planner import Prepared
        shared_models = {}
        for item in items:
            if item.key not in cache:
                key = problem.model_key(replace(item.case,price=0.))
                cache[item.key] = Prepared(item.case,shared=shared_models.get(key))
                shared_models[key] = cache[item.key]
        setup["fast_models"] = {key:dict(setup_ms=model.setup_ms,
                                         matrix_bytes=model.matrix_bytes)
                                for key,model in cache.items()}
    setup["total_ms"] = (perf_counter_ns()-tick)*1e-6
    return cache,setup


def _native_search(item, mode):
    case = item.case
    cert_ns = native_ns = 0
    first = case.first
    head = certificate = None
    if mode == "window":
        tick = perf_counter_ns()
        head = window.begin(item)
        first = head.first
        certificate = bounds.begin(item)
        cert_ns += perf_counter_ns()-tick
    elif mode != "full":
        raise ValueError(f"Unknown native policy {mode}")
    best = float("inf")
    selected = winner = queue = None
    values, suffix = {}, {}
    failed = iterations = 0
    begin = perf_counter_ns()
    with Sweep(replace(case, first=first),**SETTINGS) as sweep:
        native_ns += perf_counter_ns()-begin
        for h in range(first,case.cap+1):
            begin = perf_counter_ns()
            raw = sweep.solve(h)
            native_ns += perf_counter_ns()-begin
            iterations += raw["iterations"]
            value = None
            if raw["status"] == 1:
                try:
                    value, recovered = problem.recover(item,h,raw["controls"])
                except (ArithmeticError,ValueError):
                    failed += 1
                if value is not None and value<best:
                    selected,best = h,value
                    winner,queue = raw["controls"].copy(),recovered
            else:
                failed += 1
            values[h]=value
            if certificate is not None and h<case.cap and not failed:
                begin = perf_counter_ns()
                lower = certificate.lower(h,raw["controls"],value,best)
                suffix[h] = float(lower) if np.isfinite(lower) else None
                stop = suffix[h] is not None and lower>best+native_bench.GUARD*max(1.,abs(best))
                cert_ns += perf_counter_ns()-begin
                if stop:
                    break
        begin = perf_counter_ns()
    native_ns += perf_counter_ns()-begin
    return dict(T=selected,J=best if selected is not None else None,
                controls=winner,queue=queue,candidates=values,lower={},suffix=suffix,
                head_first=first,head_upper=None if head is None else head.upper,
                head_floors={} if head is None else head.floors,
                qps=len(values),iterations=iterations,failed_candidates=failed,
                native_ns=native_ns,cert_ns=cert_ns,status=1 if not failed and selected else 0)


def request(item, mode, prepared):
    """Return the validated physical motor queue and compact diagnostics, without serialization."""
    started = perf_counter_ns()
    if mode in ("fast","ordering"):
        raw = prepared[item.key].plan(item,transfer=(mode=="fast"))
    else:
        raw = _native_search(item,mode)
    search_ns = perf_counter_ns()-started
    h = raw["T"]
    cost, controls, queue = raw["J"],raw["controls"],raw["queue"]
    status = raw.get("status",1)
    final_calls = final_iterations = 0
    final_native_ns = 0
    if mode not in ("fast","ordering") and h is not None:
        final_calls = 1
        tick = perf_counter_ns()
        fixed = replace(item.case,first=h,cap=h)
        with Sweep(fixed,**SETTINGS) as single:
            native = single.solve(h)
        final_native_ns = perf_counter_ns()-tick
        final_iterations = native["iterations"]
        valid = native["status"] == 1
        if valid:
            try:
                controls = native["controls"]
                cost, queue = problem.recover(item,h,controls)
            except (ArithmeticError,ValueError):
                valid = False
        if not valid:
            status = 0
            cost = controls = queue = None
    result = dict(T=h,J=cost,controls=controls,queue=queue,status=status,
                  search_J=raw["J"],search_controls=raw["controls"],search_queue=raw["queue"],
                  qps=raw["qps"]+final_calls,search_qps=raw["qps"],final_qps=final_calls,
                  native_iterations=raw["iterations"]+final_iterations,
                  search_iterations=raw["iterations"], final_iterations=final_iterations,
                  failed_candidates=raw.get("failed_candidates",0)+int(status!=1),
                  candidates=raw["candidates"],lower=raw.get("lower",{}),suffix=raw.get("suffix",{}),
                  head_first=raw.get("head_first",item.case.first),head_upper=raw.get("head_upper"),
                  head_floors=raw.get("head_floors",{}),search_ns=search_ns,
                  native_ns=raw.get("native_ns",0)+final_native_ns,
                  certificate_ns=raw.get("cert_ns",0),transfers=raw.get("transfers",0),
                  witness_horizons=raw.get("witness_horizons",0),pivots=raw.get("pivots",[]),
                  fallback=raw.get("fallback",False),failed_pilot=raw.get("failed_pilot"),
                  fallback_reason=raw.get("fallback_reason"),native_horizons=raw.get("native_horizons",list(raw["candidates"])))
    result["elapsed_ns"] = perf_counter_ns()-started
    return result

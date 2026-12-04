"""Verified exclusion and deterministic upper-score reference enumeration.

The mathematical problem and canonical candidate solver are unchanged. Both
arms rank candidates by the upper endpoint of their verified feasible-cost
enclosure, then by horizon. Historical float-J ranking remains a diagnostic,
not the definition of the new numerical reference. A valid lower bound above
the incumbent upper score excludes every possible feasible candidate return
at that horizon, including an approximate optimizer return.
"""
from math import nextafter, inf
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.nonlinear_screen.controller import SearchResult


def _finite_interval(value):
    return (bool(value.usable) and np.isfinite(value.lower)
            and np.isfinite(value.upper) and value.lower <= value.upper)


def search(model, pool, horizons, seed, mode, gain=None, bounder=None, *,
           verifier, max_interval_checks=None, lookahead_seed=None,
           policy="verified", **unused_legacy_scheduling):
    """One free pass, one optional face pass, and bounded verified checks.

    ``verifier`` must be prepared before request timing. Its upper evaluator
    proves input feasibility and encloses exact affine cost. A failed upper
    evaluation returns unresolved by raising ArithmeticError; a failed lower
    evaluation only disables that exclusion. Mandatory upper evaluations are
    limited by the number of horizons; ``max_interval_checks`` bounds optional
    lower calls (including the shared initial floor). At most one shared-face
    kernel call proposes arbitrary multipliers; only their verified original-box
    dual values can exclude a candidate. Failed faces use enumeration directly.
    """
    if mode not in ("full", "paces"):
        raise ValueError("Unknown verified search mode")
    original = tuple(horizons)
    if (not original or any(isinstance(h, (bool, np.bool_))
            or not isinstance(h, (int, np.integer)) for h in original)):
        raise ValueError("Expected an integer horizon domain")
    horizons = tuple(sorted(set(map(int, original))))
    if min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Horizon outside frozen model")
    limit = 2*len(horizons)+1 if max_interval_checks is None else max_interval_checks
    if type(limit) is not int or limit < 0:
        raise ValueError("Expected a nonnegative lower-check budget")
    if verifier is None:
        raise ValueError("Prepare the interval verifier outside request timing")
    if lookahead_seed is not None and (isinstance(lookahead_seed,(bool,np.bool_))
            or not isinstance(lookahead_seed,(int,np.integer)) or lookahead_seed < 1):
        raise ValueError("Invalid causal horizon hint")
    seed = min(horizons, key=lambda n:(abs(n-seed),n))
    pilot = (None if lookahead_seed is None else
             min(horizons,key=lambda n:(abs(n-lookahead_seed),n)))
    pending, solved, rejected = set(horizons), {}, {}
    floors = {n:-inf for n in horizons}
    order, failures, evaluations = [], [], []
    selected, upper = None, inf
    lower_calls = upper_calls = free_attempts = face_attempts = witness_count = 0
    face_considered = False
    face_diagnostics = []
    native_rollout = getattr(getattr(pool,"native",None),"affine_rollout",None)
    witness_rollout = (native_rollout if callable(native_rollout) else bounds.rollout)
    times = dict(floor_ns=0, witness_generation_ns=0, dual_validation_ns=0,
                 face_generation_ns=0, upper_validation_ns=0, screening_ns=0)
    budget_exhausted = False

    def exclude():
        tick = perf_counter_ns()
        if np.isfinite(upper):
            for n in sorted(pending):
                # Strict comparison retains all ties and all unknown bounds.
                if np.isfinite(floors[n]) and floors[n] > upper:
                    rejected[n] = {"lower":floors[n], "upper":upper,
                                   "guard":0., "verified":True,
                                   "comparison":"strict_interval_separation"}
            pending.difference_update(rejected)
        times["screening_ns"] += perf_counter_ns()-tick

    if mode == "paces" and limit:
        tick = perf_counter_ns()
        lower_calls += 1
        try:
            # A zero witness at one stage has no future-state charge. Its
            # valid floor includes the initial state charge and minimum first
            # input effort. Nonnegative future costs permit downward-rounded
            # extra time charges for every longer candidate.
            base = verifier.floor(model,1)
            if not _finite_interval(base):
                failures.append("initial floor: "+str(base.reason))
            else:
                for n in horizons:
                    extra = nextafter(float(model.price)*float(n-1),-inf)
                    value = nextafter(float(base.lower)+extra,-inf)
                    if np.isfinite(value): floors[n] = value
                evaluations.append({"kind":"verified_initial_floor",
                                    "lower":float(base.lower), "covered":list(horizons)})
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            failures.append(f"initial floor {type(exc).__name__}: {exc}")
        times["floor_ns"] += perf_counter_ns()-tick

    def free_pass():
        nonlocal free_attempts, lower_calls, witness_count, budget_exhausted
        if free_attempts or not pending or bounder is None:
            return
        if lower_calls >= limit:
            budget_exhausted = True
            return
        targets = sorted(pending)
        free_attempts += 1
        tick = perf_counter_ns()
        try:
            # Legacy numbers are neither read nor accepted as evidence.
            # The only product consumed is an arbitrary finite primal proposal
            # from which a NEW original-box dual witness is constructed.
            bounder.evaluate(model,targets,face_passes=0)
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            failures.append(f"witness construction {type(exc).__name__}: {exc}")
        times["witness_generation_ns"] += perf_counter_ns()-tick
        cache = getattr(bounder,"_free_cache",{})
        if getattr(bounder,"_cache_model",None) is not model:
            failures.append("witness cache does not belong to the frozen model")
            return
        for n in targets:
            if lower_calls >= limit:
                budget_exhausted = True
                break
            tick = perf_counter_ns()
            try:
                if n not in cache:
                    failures.append(f"no free witness for horizon {n}")
                    continue
                controls = np.asarray(cache[n][2],dtype=float)
                if controls.shape != (n,len(model.r)):
                    raise ValueError("Free controls have the wrong horizon")
                # The rollout only proposes a finite multiplier; its roundoff
                # does not need certification. The dual is independently
                # enclosed on the original model below.
                trajectory = witness_rollout(model,controls)
                witness = bounds.adjoint_witness(model,trajectory)
                witness_count += 1
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                failures.append(f"witness {n} {type(exc).__name__}: {exc}")
                continue
            finally:
                times["witness_generation_ns"] += perf_counter_ns()-tick
            tick = perf_counter_ns()
            lower_calls += 1
            try:
                value = verifier.lower(model,witness,horizon=n)
                if _finite_interval(value):
                    floors[n] = max(floors[n],float(value.lower))
                    evaluations.append({"kind":"verified_free_dual", "horizon":n,
                        "lower":float(value.lower),"upper":float(value.upper)})
                else:
                    failures.append(f"dual {n}: {value.reason}")
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                failures.append(f"dual {n} {type(exc).__name__}: {exc}")
            times["dual_validation_ns"] += perf_counter_ns()-tick
        exclude()

    def face_pass():
        nonlocal face_attempts, face_considered, lower_calls, witness_count, budget_exhausted
        kernel = getattr(bounder,"shared_face",None)
        if face_considered or not pending or selected is None or kernel is None:
            return
        face_considered = True
        if lower_calls >= limit:
            budget_exhausted = True
            return
        tick = perf_counter_ns()
        targets = []
        shared = None
        try:
            cache = getattr(bounder,"_free_cache",{})
            if getattr(bounder,"_cache_model",None) is not model:
                raise ValueError("Face witness cache does not belong to the frozen model")
            # A missing or malformed free proposal remains unresolved. This
            # calls the shared kernel directly, never the legacy wrapper that
            # may retry failed targets through additional face solves.
            for n in sorted(pending):
                if n not in cache:
                    failures.append(f"no face seed for horizon {n}")
                    continue
                controls = np.asarray(cache[n][2],dtype=float)
                if controls.shape != (n,len(model.r)) or not np.isfinite(controls).all():
                    failures.append(f"invalid face seed for horizon {n}")
                    continue
                targets.append(n)
            allowance = limit-lower_calls
            if len(targets) > allowance:
                targets = targets[:allowance]
                budget_exhausted = True
            if targets:
                seed_controls = np.ascontiguousarray(solved[selected]["controls"],dtype=float)
                face_attempts += 1
                shared = kernel.evaluate(model,targets,seed_controls,cache,
                    passes=2,face_tolerance=bounder.face_tolerance,
                    cutoff=np.inf,diagnostics=True)
                face_diagnostics.append({"targets":targets,"passes":2,
                    "kernel_counters":shared.get("counters",{}),
                    "kernel_status":np.asarray(shared.get("shared_status",[])).tolist(),
                    "cutoff":"infinity","legacy_bounds_used":False,
                    "legacy_face_fallback":False})
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError,KeyError,TypeError) as exc:
            failures.append(f"face construction {type(exc).__name__}: {exc}")
        finally:
            times["face_generation_ns"] += perf_counter_ns()-tick
        if shared is None:
            return
        proposed = shared.get("multipliers",[])
        if not isinstance(proposed,(list,tuple,np.ndarray)) or len(proposed) != len(targets):
            failures.append("Face multiplier census does not match targets")
            return
        for n,raw_witness in zip(targets,proposed):
            tick = perf_counter_ns()
            try:
                witness = np.ascontiguousarray(raw_witness,dtype=float)
                if witness.shape != (n,len(model.q)) or not np.isfinite(witness).all():
                    raise ValueError("Face multipliers have invalid shape or values")
                witness_count += 1
            except (ValueError,TypeError) as exc:
                failures.append(f"face witness {n} {type(exc).__name__}: {exc}")
                continue
            finally:
                times["face_generation_ns"] += perf_counter_ns()-tick
            if lower_calls >= limit:
                budget_exhausted = True
                break
            tick = perf_counter_ns()
            lower_calls += 1
            try:
                # A bad active-face guess may still provide a useful finite
                # witness. Neither native status nor its old approximate bound
                # certifies anything; reprice only on the original model.
                value = verifier.lower(model,witness,horizon=n)
                if _finite_interval(value):
                    floors[n] = max(floors[n],float(value.lower))
                    evaluations.append({"kind":"verified_face_dual","horizon":n,
                        "lower":float(value.lower),"upper":float(value.upper)})
                else:
                    failures.append(f"face dual {n}: {value.reason}")
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                failures.append(f"face dual {n} {type(exc).__name__}: {exc}")
            times["dual_validation_ns"] += perf_counter_ns()-tick
        exclude()

    initial = .5*np.sum((model.x0-model.goal)**2*model.q)
    # This float comparison only schedules work; it excludes nothing.
    frontloaded = bool(mode == "paces" and bounder is not None
                       and initial >= model.price*(max(horizons)-min(horizons)))
    if frontloaded: free_pass()
    next_horizon = (seed if mode == "full" else
                    min(pending,key=lambda n:(floors[n],n)) if frontloaded else
                    pilot if pilot is not None else min(horizons))
    while pending:
        n = next_horizon
        answer = pool.solve(model,n)
        if answer.get("error") or answer.get("status") != 0:
            raise ArithmeticError(f"Unresolved canonical horizon {n}: {answer.get('error',answer.get('status'))}")
        if not np.isfinite(answer.get("J",np.nan)):
            raise ArithmeticError("Nonfinite diagnostic objective")
        tick = perf_counter_ns()
        upper_calls += 1
        value = verifier.upper(model,answer["controls"])
        if not _finite_interval(value):
            raise ArithmeticError(f"Unresolved feasible upper at horizon {n}: {value.reason}")
        answer = dict(answer,verified_cost_lower=float(value.lower),
                      verified_cost_upper=float(value.upper))
        times["upper_validation_ns"] += perf_counter_ns()-tick
        solved[n] = answer
        order.append(n)
        pending.remove(n)
        if selected is None or (value.upper,n) < (upper,selected):
            selected,upper = n,float(value.upper)
        if mode == "paces":
            exclude()
            free_pass()
            face_pass()
        if pending:
            next_horizon = (min(pending) if mode == "full" else
                            min(pending,key=lambda k:(floors[k],k)))

    lower = min(floors.values())
    gap = (max(0.,nextafter(upper-lower,inf)) if np.isfinite(lower) else None)
    trace = {"horizons":horizons,"selected_horizon":selected,
        "local_QP_J":float(solved[selected]["J"]),"selected_upper_score":upper,
        "ranking":"verified_feasible_cost_upper_then_earliest_horizon",
        "global_gap_upper":gap,"global_gap_scope":"frozen affine optimum; not nonlinear optimality",
        "order":order,"candidate_solves":len(solved),"excluded":rejected,
        "certificate_ns":sum(times.values()),"certificate_components_ns":times,
        "certificate_failures":failures,"bound_evaluations":evaluations,
        "screening_policy":"verified","free_attempts":free_attempts,"face_attempts":face_attempts,
        "face_witness_diagnostics":face_diagnostics,
        "witness_rollout":"native_affine" if callable(native_rollout) else "python_affine",
        "tight_attempts":free_attempts+face_attempts,"adjoint_attempts":0,"frontloaded_free_pass":frontloaded,
        "certificate_work":{"lower_calls":lower_calls,"upper_calls":upper_calls,
            "free_witness_passes":free_attempts,"constructed_witnesses":witness_count,
            "face_witness_passes":face_attempts,
            "max_lower_calls":limit,"max_upper_calls":len(horizons),
            "max_free_witness_passes":1,"max_face_witness_passes":1,"budget_exhausted":budget_exhausted,
            "budget_respected":lower_calls<=limit and upper_calls<=len(horizons)
                and free_attempts<=1 and face_attempts<=1},
        "fallback_to_enumeration":bool(failures or budget_exhausted),
        "causal_pilot":{"requested_seed":None if lookahead_seed is None else int(lookahead_seed),
                        "grid_seed":pilot,"active":mode=="paces" and not frontloaded and pilot is not None},
        "native_qp_ns":sum(v.get("wall_ns",0) for v in solved.values()),
        "solved":[{"N":n,"J":float(solved[n]["J"]),
            "verified_cost_lower":solved[n]["verified_cost_lower"],
            "verified_cost_upper":solved[n]["verified_cost_upper"],
            "iterations":solved[n].get("iterations"),"residuals":solved[n].get("residuals"),
            "raw_controls":np.asarray(solved[n].get("raw_controls",solved[n]["controls"])),
            "controls":np.asarray(solved[n]["controls"])} for n in order]}
    return SearchResult(selected,solved[selected],trace)

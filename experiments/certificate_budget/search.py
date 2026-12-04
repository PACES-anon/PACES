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


def _free_multiplier(bounder, model, horizon, controls, rollout, native):
    if native:
        from .witness import free_witness
        witness = free_witness(bounder, model, horizon)
        if witness is not None:
            return witness, True
    return bounds.adjoint_witness(model, rollout(model, controls)), False


def _finite_interval(value):
    return (bool(value.usable) and np.isfinite(value.lower)
            and np.isfinite(value.upper) and value.lower <= value.upper)


def _legacy_search(model, pool, horizons, seed, mode, gain=None, bounder=None, *,
           verifier, max_interval_checks=None, lookahead_seed=None,
           policy="verified", native_witness=False, **unused_legacy_scheduling):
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
                witness = _free_multiplier(bounder, model, n, controls,
                                           witness_rollout, native_witness)[0]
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


def search(model, pool, horizons, seed, mode, gain=None, bounder=None, *,
           verifier, max_interval_checks=None, lookahead_seed=None,
           policy="verified", schedule_enabled=True, native_witness=False,
           cold_start=False, budget_fraction=0.10, **unused):
    """Spend optional certification only on promising, affordable proposals.

    Floating proposals determine ordering and admission ONLY. Exclusion always
    uses a finite outward interval lower endpoint strictly above the verified
    incumbent upper. Budget exhaustion retains all unsolved candidates for
    canonical enumeration. The budget has nonpreemptive checkpoints, not a
    hard wall-clock latency guarantee; see ``theory.md``.
    """
    if mode == "full" or not schedule_enabled:
        result = _legacy_search(model, pool, horizons, seed, mode, gain, bounder,
            verifier=verifier, max_interval_checks=max_interval_checks,
            lookahead_seed=lookahead_seed, policy=policy,
            native_witness=native_witness)
        result.trace["certification_scheduler"] = {
            "enabled": False, "native_witness": bool(native_witness),
            "cold_start": bool(cold_start)}
        return result
    search_started = perf_counter_ns()
    candidate_call_ns = 0
    if mode != "paces" or policy != "verified":
        raise ValueError("Expected verified PACES")
    original = tuple(horizons)
    if (not original or any(isinstance(h, (bool, np.bool_)) or
            not isinstance(h, (int, np.integer)) for h in original)):
        raise ValueError("Expected an integer horizon domain")
    horizons = tuple(sorted(set(map(int, original))))
    if min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Horizon outside frozen model")
    limit = 2*len(horizons)+1 if max_interval_checks is None else max_interval_checks
    if type(limit) is not int or limit < 0:
        raise ValueError("Expected a nonnegative lower-check budget")
    if not np.isfinite(budget_fraction) or not 0 <= budget_fraction <= 1:
        raise ValueError("Budget fraction must lie in [0,1]")
    if verifier is None:
        raise ValueError("Prepare the verifier before timing")
    if lookahead_seed is not None and (isinstance(lookahead_seed,(bool,np.bool_)) or
            not isinstance(lookahead_seed,(int,np.integer)) or lookahead_seed < 1):
        raise ValueError("Invalid causal horizon hint")
    seed = min(horizons, key=lambda n:(abs(n-seed), n))
    pilot = None if lookahead_seed is None else min(horizons,
        key=lambda n:(abs(n-lookahead_seed), n))
    pending, solved, rejected = set(horizons), {}, {}
    floors = {n:-inf for n in horizons}
    proposals, face_proposals = {}, {}
    free_checked, face_checked = set(), set()
    order, failures, evaluations, events, face_diagnostics = [], [], [], [], []
    face_estimates = []
    selected, upper = None, inf
    lower_calls = upper_calls = free_attempts = face_attempts = witness_count = 0
    native_hits = skipped_unpromising = admitted = 0
    unit_cost = initial_budget = earned_budget = optional_spent = max_atomic = 0
    bootstrap_ns = validation_credit_ns = initial_free_targets = 0
    stopped, stop_reason, budget_exhausted = False, None, False
    times = dict(floor_ns=0, witness_generation_ns=0, dual_validation_ns=0,
                 face_generation_ns=0, upper_validation_ns=0, screening_ns=0,
                 scheduling_ns=0)
    native_rollout = getattr(getattr(pool,"native",None),"affine_rollout",None)
    rollout = native_rollout if callable(native_rollout) else bounds.rollout

    def measured(kind, function, atomic=True):
        nonlocal optional_spent, max_atomic
        tick = perf_counter_ns()
        try:
            return function()
        finally:
            duration = perf_counter_ns()-tick
            times[kind] += duration
            optional_spent += duration
            if atomic: max_atomic = max(max_atomic, duration)

    def affordable(estimate=0):
        nonlocal stopped, stop_reason, budget_exhausted
        if stopped:
            return False
        if lower_calls >= limit or optional_spent >= initial_budget+earned_budget:
            stopped, budget_exhausted = True, True
            stop_reason = "lower_call_limit" if lower_calls >= limit else "optional_cost_budget"
            events.append({"kind":"enumeration_fallback", "reason":stop_reason,
                "spent_ns":optional_spent,"budget_ns":initial_budget+earned_budget,
                "remaining":sorted(pending)})
            return False
        # A cost estimate declines optional work without ever excluding a task.
        return optional_spent+estimate <= initial_budget+earned_budget

    def exclude():
        nonlocal earned_budget
        tick = perf_counter_ns()
        for n in sorted(pending):
            if np.isfinite(floors[n]) and floors[n] > upper:
                rejected[n] = {"lower":floors[n],"upper":upper,"guard":0.,
                    "verified":True,"comparison":"strict_interval_separation"}
                earned_budget += unit_cost
        pending.difference_update(rejected)
        times["screening_ns"] += perf_counter_ns()-tick

    if limit:
        tick = perf_counter_ns()
        lower_calls += 1
        try:
            base = verifier.floor(model,1)
            if not _finite_interval(base):
                failures.append("initial floor: "+str(base.reason))
            else:
                for n in horizons:
                    extra = nextafter(float(model.price)*float(n-1),-inf)
                    value = nextafter(float(base.lower)+extra,-inf)
                    if np.isfinite(value): floors[n] = value
                evaluations.append({"kind":"verified_initial_floor",
                    "lower":float(base.lower),"covered":list(horizons)})
        except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            failures.append(f"initial floor {type(exc).__name__}: {exc}")
        times["floor_ns"] += perf_counter_ns()-tick

    def prepare_free():
        nonlocal free_attempts, initial_budget, bootstrap_ns, initial_free_targets
        if free_attempts or bounder is None or not pending or not affordable():
            return
        free_attempts += 1
        targets=sorted(pending)
        initial_free_targets=len(targets)
        def generate():
            try:
                bounder.evaluate(model,targets,face_passes=0)
                if getattr(bounder,"_cache_model",None) is not model:
                    raise ValueError("Free proposal belongs to another model")
                for n, item in getattr(bounder,"_free_cache",{}).items():
                    if n in pending:
                        proxy = float(item[1])
                        if np.isfinite(proxy): proposals[n] = proxy
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError,TypeError) as exc:
                failures.append(f"free proposal {type(exc).__name__}: {exc}")
        before = optional_spent
        measured("witness_generation_ns",generate)
        # One explicit, fully timed exploration batch. Pay its actual cost
        # separately so preparation cannot consume the first check's credit.
        bootstrap_ns = optional_spent-before
        initial_budget += bootstrap_ns

    def check_proposal(n, kind, raw_witness=None):
        nonlocal lower_calls, witness_count, native_hits, admitted, max_atomic
        if not affordable(): return
        def construct():
            nonlocal native_hits, witness_count
            if raw_witness is None:
                controls = np.asarray(bounder._free_cache[n][2],dtype=float)
                if controls.shape != (n,len(model.r)):
                    raise ValueError("Free controls have the wrong shape")
                y, reused = _free_multiplier(bounder,model,n,controls,rollout,native_witness)
                native_hits += int(reused)
            else:
                y = np.ascontiguousarray(raw_witness,dtype=float)
            if y.shape != (n,len(model.q)) or not np.isfinite(y).all():
                raise ValueError("Invalid finite dynamics multipliers")
            witness_count += 1
            return y
        # Construction and strict repricing form one nonpreemptive logical
        # action. Never pay to construct a witness and stop before validating it.
        before = optional_spent
        try:
            try:
                witness = measured("witness_generation_ns",construct,atomic=False)
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError,KeyError) as exc:
                failures.append(f"{kind} witness {n}: {type(exc).__name__}: {exc}")
                return
            lower_calls += 1
            admitted += 1
            def validate():
                try:
                    value = verifier.lower(model,witness,horizon=n)
                    if _finite_interval(value):
                        floors[n] = max(floors[n],float(value.lower))
                        evaluations.append({"kind":"verified_"+kind+"_dual", "horizon":n,
                            "lower":float(value.lower),"upper":float(value.upper)})
                    else: failures.append(f"{kind} dual {n}: {value.reason}")
                except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
                    failures.append(f"{kind} dual {n}: {type(exc).__name__}: {exc}")
            measured("dual_validation_ns",validate,atomic=False)
        finally:
            max_atomic=max(max_atomic,optional_spent-before)
        exclude()

    def certify_free():
        nonlocal skipped_unpromising
        tick = perf_counter_ns()
        targets = [n for n in pending if n in proposals and n not in free_checked]
        targets.sort(key=lambda n:(-proposals[n],n))
        promising = [n for n in targets if proposals[n] > upper]
        skipped_unpromising += len(targets)-len(promising)
        times["scheduling_ns"] += perf_counter_ns()-tick
        for n in promising:
            if not affordable(): break
            free_checked.add(n)
            check_proposal(n,"free")

    def prepare_face():
        nonlocal face_attempts
        kernel = getattr(bounder,"shared_face",None)
        # Defer stronger proposals until an improved incumbent is available.
        # No second pass is performed after a failed construction.
        if face_attempts or kernel is None or len(solved)<2 or not pending:
            return
        cache = getattr(bounder,"_free_cache",{})
        targets = [n for n in sorted(pending) if n in cache]
        if not targets or not initial_free_targets: return
        # Estimate one new batch from the measured first batch's work only.
        # Later multiplier construction is not part of a face-batch forecast.
        # Integer ceiling preserves the explicit recorded accounting relation.
        estimate=(bootstrap_ns*len(targets)+initial_free_targets-1)//initial_free_targets
        allowed=affordable(estimate)
        face_estimates.append({"targets":targets,"target_count":len(targets),
            "initial_free_targets":initial_free_targets,"bootstrap_ns":bootstrap_ns,
            "estimated_ns":estimate,"remaining_budget_ns":initial_budget+earned_budget-optional_spent,
            "admitted":allowed,"reason":None if allowed else stop_reason or "face_cost_estimate"})
        if not allowed: return
        face_attempts += 1
        def generate():
            try:
                if getattr(bounder,"_cache_model",None) is not model:
                    raise ValueError("Face proposal belongs to another model")
                shared = kernel.evaluate(model,targets,
                    np.ascontiguousarray(solved[selected]["controls"],dtype=float),cache,
                    passes=2,face_tolerance=bounder.face_tolerance,
                    cutoff=np.inf,diagnostics=True)
                values, multipliers = shared["raw_face_dual"], shared["multipliers"]
                if len(values)!=len(targets) or len(multipliers)!=len(targets):
                    raise ValueError("Face proposal census mismatch")
                for n, proxy, witness in zip(targets,values,multipliers):
                    if np.isfinite(proxy): face_proposals[n]=(float(proxy),witness)
                face_diagnostics.append({"targets":targets,"passes":2,
                    "kernel_counters":shared.get("counters",{}),
                    "kernel_status":np.asarray(shared.get("shared_status",[])).tolist(),
                    "cutoff":"infinity","legacy_bounds_used":False,
                    "legacy_face_fallback":False})
            except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError,KeyError,TypeError) as exc:
                failures.append(f"face proposal {type(exc).__name__}: {exc}")
        measured("face_generation_ns",generate)

    def certify_face():
        nonlocal skipped_unpromising
        tick = perf_counter_ns()
        targets = [n for n in pending if n in face_proposals and n not in face_checked]
        targets.sort(key=lambda n:(-face_proposals[n][0],n))
        promising = [n for n in targets if face_proposals[n][0] > upper]
        skipped_unpromising += len(targets)-len(promising)
        times["scheduling_ns"] += perf_counter_ns()-tick
        for n in promising:
            if not affordable(): break
            face_checked.add(n)
            check_proposal(n,"face",face_proposals[n][1])

    next_horizon = pilot if pilot is not None else seed
    while pending:
        n = next_horizon
        began_candidate = perf_counter_ns()
        answer = pool.solve(model,n)
        candidate_call_ns += perf_counter_ns()-began_candidate
        if answer.get("error") or answer.get("status")!=0:
            raise ArithmeticError(f"Unresolved canonical horizon {n}")
        if not np.isfinite(answer.get("J",np.nan)):
            raise ArithmeticError("Nonfinite diagnostic objective")
        tick = perf_counter_ns()
        upper_calls += 1
        value = verifier.upper(model,answer["controls"])
        if not _finite_interval(value):
            raise ArithmeticError(f"Unresolved feasible upper at horizon {n}: {value.reason}")
        answer = dict(answer,verified_cost_lower=float(value.lower),verified_cost_upper=float(value.upper))
        times["upper_validation_ns"] += perf_counter_ns()-tick
        if not order:
            unit_cost = perf_counter_ns()-began_candidate
            validation_credit_ns = (int(max(unit_cost,
                budget_fraction*unit_cost*(len(horizons)-1))) if budget_fraction else 0)
            initial_budget = validation_credit_ns
        solved[n] = answer
        order.append(n)
        pending.remove(n)
        if selected is None or (value.upper,n)<(upper,selected):
            selected,upper=n,float(value.upper)
        exclude()
        prepare_free()
        certify_free()
        prepare_face()
        certify_face()
        if pending:
            tick=perf_counter_ns()
            next_horizon=min(pending,key=lambda k:(proposals.get(k,floors[k]),k))
            times["scheduling_ns"] += perf_counter_ns()-tick

    gap_lower=min(floors.values())
    gap=max(0.,nextafter(upper-gap_lower,inf)) if np.isfinite(gap_lower) else None
    work={"lower_calls":lower_calls,"upper_calls":upper_calls,
        "free_witness_passes":free_attempts,"constructed_witnesses":witness_count,
        "face_witness_passes":face_attempts,"max_lower_calls":limit,
        "max_upper_calls":len(horizons),"max_free_witness_passes":1,
        "max_face_witness_passes":1,"budget_exhausted":budget_exhausted,
        "budget_respected":lower_calls<=limit and upper_calls<=len(horizons)
            and free_attempts<=1 and face_attempts<=1}
    scheduler={"enabled":True,"cold_start":bool(cold_start),
        "native_witness":bool(native_witness),"native_witness_hits":native_hits,
        "budget_fraction":budget_fraction,"initial_budget_ns":initial_budget,
        "bootstrap_ns":bootstrap_ns,"validation_credit_ns":validation_credit_ns,
        "initial_free_targets":initial_free_targets,"face_estimates":face_estimates,
        "earned_budget_ns":earned_budget,"budget_ns":initial_budget+earned_budget,
        "optional_spent_ns":optional_spent,"max_atomic_optional_ns":max_atomic,
        "budget_check_overshoot_ns":max(0,optional_spent-initial_budget-earned_budget),
        "budget_bound_respected":optional_spent<=initial_budget+earned_budget+max_atomic,
        "estimated_candidate_ns":unit_cost,"strict_checks_admitted":admitted,
        "skipped_unpromising":skipped_unpromising,"stopped":stopped,
        "stop_reason":stop_reason,"events":events,
        "cost_budget_scope":"free proposal, multiplier construction, strict lower, face proposal; floor, mandatory upper and scheduling separately timed",
        "admission":"noncertified dual proxy strictly above incumbent; cost checkpoint",
        "timing_guarantee":"nonpreemptive budget accounting only; not a P95 guarantee"}
    trace={"horizons":horizons,"selected_horizon":selected,
        "local_QP_J":float(solved[selected]["J"]),"selected_upper_score":upper,
        "ranking":"verified_feasible_cost_upper_then_earliest_horizon",
        "global_gap_upper":gap,"global_gap_scope":"frozen affine optimum; not nonlinear optimality",
        "order":order,"candidate_solves":len(solved),"excluded":rejected,
        "certificate_ns":sum(times.values()),"certificate_components_ns":times,
        "certificate_failures":failures,"bound_evaluations":evaluations,
        "screening_policy":"verified","free_attempts":free_attempts,"face_attempts":face_attempts,
        "face_witness_diagnostics":face_diagnostics,"witness_rollout":"native_affine" if callable(native_rollout) else "python_affine",
        "tight_attempts":free_attempts+face_attempts,"adjoint_attempts":0,
        "frontloaded_free_pass":False,"certificate_work":work,
        "certification_scheduler":scheduler,
        "fallback_to_enumeration":bool(failures or stopped or skipped_unpromising),
        "causal_pilot":{"requested_seed":lookahead_seed,"grid_seed":pilot,"active":pilot is not None},
        "native_qp_ns":sum(v.get("wall_ns",0) for v in solved.values()),
        "solved":[{"N":n,"J":float(solved[n]["J"]),
            "verified_cost_lower":solved[n]["verified_cost_lower"],
            "verified_cost_upper":solved[n]["verified_cost_upper"],
            "iterations":solved[n].get("iterations"),"residuals":solved[n].get("residuals"),
            "raw_controls":np.asarray(solved[n].get("raw_controls",solved[n]["controls"])),
            "controls":np.asarray(solved[n]["controls"])} for n in order]}
    # Attribute request-dependent scheduling, decisions and trace construction
    # to certification too. Candidate calls are measured once as an inclusive
    # block; their native sub-timer is diagnostic, never subtracted twice.
    accounted=sum(times.values())+candidate_call_ns
    times["scheduling_ns"] += max(0,perf_counter_ns()-search_started-accounted)
    trace["certificate_ns"]=sum(times.values())
    trace["canonical_candidate_call_ns"]=candidate_call_ns
    return SearchResult(selected,solved[selected],trace)

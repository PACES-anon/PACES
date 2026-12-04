"""Lazy certificates for an unchanged canonical local-QP horizon family.

Near the target, first solve one canonical seed.  Its feasible objective enables
the inexpensive nonnegative-cost floor; only unresolved candidates need numerical
witnesses.  An objective-scale comparison retains eager scheduling far away.
Adjoints of a bounded-gain continuation cost O(sum(N)*n**2), without a forward
factorization.  If these witnesses are weak, the established forward/face engine
remains a fallback.  A weak or failed certificate never removes a candidate.
"""
import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.nonlinear_screen.controller import MARGIN, SearchResult

SOURCE = Path(__file__).with_suffix(".c")
DP, IP = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)


def _dp(a):
    return a.ctypes.data_as(DP)


def _ip(a):
    return a.ctypes.data_as(IP)


class AdjointBounds:
    """Serial, dimension-only workspace; no witnesses cached across inputs."""

    def __init__(self, generated, *, max_horizon=60, max_states=12, max_controls=4):
        self.capacity = (int(max_horizon), int(max_states), int(max_controls))
        if min(self.capacity) < 1:
            raise ValueError("Invalid adjoint workspace capacity")
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("A C compiler is required for adjoint witnesses")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fPIC",
                 "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()
        directory = Path(generated).resolve()/"adjoint_bounds"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/f"adjoint_{key[:20]}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        if not library.exists():
            temporary = library.with_name(f".{library.name}.{os.getpid()}.tmp")
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ct.CDLL(str(library))
        sizing = self.library.hp_adjoint_workspace_size
        sizing.argtypes, sizing.restype = [ct.c_int]*3, ct.c_size_t
        self.workspace = np.empty(sizing(*self.capacity), dtype=np.float64)
        self.function = self.library.hp_adjoint_bounds
        self.function.argtypes = ([ct.c_int]*4+[IP]+[DP]*10+[ct.c_double, ct.c_int]
                                  +[DP]*3+[IP, DP, ct.c_size_t])
        self.function.restype = ct.c_int
        self.metadata = {
            "engine": "native target-specific adjoints with original-box dual repricing",
            "scope": "one frozen affine local-QP family; no nonlinear global bound",
            "source_sha256": source_hash,
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "compiler": compiler, "compiler_version": version, "flags": flags,
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "workspace_capacity": self.capacity, "thread_safe": False,
            "cache_scope": "none; all input-dependent work is online",
            "numeric_guard": "empirical downward relative 1e-10; not directed rounding"}

    def evaluate(self, model, horizons, source_states, gain):
        began = perf_counter_ns()
        if not isinstance(model, bounds.LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        targets = list(horizons)
        if not targets or any(not isinstance(h, (int, np.integer)) for h in targets):
            raise ValueError("Expected a nonempty integer horizon list")
        cap, n, m = model.cap, len(model.q), len(model.r)
        if (cap > self.capacity[0] or n > self.capacity[1] or m > self.capacity[2]
                or min(targets) < 1 or max(targets) > cap):
            raise ValueError("Model or targets exceed prepared workspace")
        states = np.ascontiguousarray(source_states, dtype=np.float64)
        gain = np.ascontiguousarray(gain, dtype=np.float64)
        if (states.ndim != 2 or states.shape[1] != n or not 1 <= len(states) <= cap+1
                or not np.isfinite(states).all() or gain.shape != (m, n)
                or not np.isfinite(gain).all()):
            raise ValueError("Invalid adjoint seed or continuation gain")
        hs = np.ascontiguousarray(targets, dtype=np.int32)
        arrays = [np.ascontiguousarray(getattr(model, key), dtype=np.float64)
                  for key in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")]
        raw = np.empty(len(hs))
        status = np.empty(len(hs), dtype=np.int32)
        prepared = perf_counter_ns()
        rc = self.function(cap, n, m, len(hs), _ip(hs), *map(_dp, arrays),
                           float(model.price), len(states)-1, _dp(states), _dp(gain),
                           _dp(raw), _ip(status), _dp(self.workspace), len(self.workspace))
        solved = perf_counter_ns()
        if rc:
            raise ArithmeticError(f"Native adjoint interface failed: {rc}")
        values = bounds.guarded(raw)
        done = perf_counter_ns()
        return {"kind": "adjoint", "horizons": hs, "values": values,
                "raw_values": raw, "status": status, "wall_ns": done-began,
                "native_ns": solved-prepared,
                "component_ns": {"prepare": prepared-began, "native": solved-prepared,
                                 "recover": done-solved},
                "counters": {"tail_stages": max(0, int(max(hs))-len(states)+1),
                             "adjoint_stages": int(np.sum(hs)),
                             "original_box_dual_evaluations": int(np.count_nonzero(status == 0))}}


def search(model, pool, horizons, seed, mode, gain, bounder=None, *,
           cheap_bounder=None, policy="adjoint"):
    """Exact finite-family selection; scheduling alone changes between modes.

    ``lazy`` uses an objective-scale gate and the inexpensive fixed-initial-cost
    floor before deciding when to run the established expensive certificate.
    ``adjoint`` inserts one native witness transfer in the lazy branch.  Neither policy changes
    the QP, horizon grid, objective order, or numerical acceptance thresholds.
    """
    if mode not in ("full", "paces") or policy not in ("lazy", "adjoint"):
        raise ValueError("Unknown horizon-screening mode or policy")
    horizons = tuple(sorted({int(n) for n in horizons}))
    if not horizons or min(horizons) < 1 or max(horizons) > model.cap:
        raise ValueError("Invalid local horizon domain")
    seed = min(horizons, key=lambda n: (abs(n-seed), n))
    initial = .5*np.sum((model.x0-model.goal)**2*model.q)
    floors = {n: float(initial+model.price*n) for n in horizons}
    pending, solved, rejected = set(horizons), {}, {}
    selected, upper, next_horizon = None, np.inf, seed
    certificate_ns = 0
    order, certificate_failures, evaluations = [], [], []
    cheap_attempts, tight_attempts, free_attempts, face_attempts = 0, 0, 0, 0
    # Spending one unnecessary seed QP is costly away from the target.  Use the
    # unavoidable initial-state charge relative to the ENTIRE grid time-price
    # spread to choose between eager and lazy scheduling.  This dimensionless
    # objective comparison never excludes a horizon and has no fitted threshold.
    frontloaded = bool(mode == "paces" and bounder is not None
                      and initial >= model.price*(max(horizons)-min(horizons)))
    if mode == "paces" and not frontloaded:
        # The lazy region is selected by current objective scales, so prioritize
        # the smallest current floor, not a stale previous-horizon incumbent.
        next_horizon = min(pending, key=lambda n: (floors[n], n))

    def exclude():
        guard = MARGIN*max(1., abs(upper))
        for n in sorted(pending):
            if floors[n] > upper+guard:
                rejected[n] = {"lower": floors[n], "upper": upper, "guard": guard}
        pending.difference_update(rejected)

    def accept(evaluated, targets):
        values = np.asarray(evaluated["values"], dtype=float)
        if values.shape != (len(targets),):
            raise ValueError("Certificate does not cover requested targets")
        evaluations.append(evaluated)
        for n, value in zip(targets, values, strict=True):
            # NaN/+inf are failed evidence, never numerical infeasibility proofs.
            if np.isfinite(value):
                floors[n] = max(floors[n], float(value))
        exclude()

    if frontloaded:
        began = perf_counter_ns()
        free_attempts += 1
        tight_attempts += 1
        try:
            evaluated = bounder.evaluate(model, horizons, face_passes=0)
            accept(evaluated | {"kind": "forward"}, horizons)
            next_horizon = min(pending, key=lambda n: (floors[n], n))
        except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            certificate_failures.append(f"free {type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began

    while pending:
        N = next_horizon
        answer = pool.solve(model, N)
        if answer.get("error") or answer["status"] != 0:
            raise ArithmeticError(f"Unresolved local horizon {N}: {answer.get('error', answer['status'])}")
        J = float(answer["J"])
        if not np.isfinite(J):
            raise ArithmeticError("Nonfinite local-QP objective")
        solved[N] = answer
        order.append(N)
        pending.remove(N)
        if selected is None or (J, N) < (upper, selected):
            selected, upper = N, J
        began = perf_counter_ns()
        if mode == "paces":
            exclude()
            if (pending and not frontloaded and policy == "adjoint"
                    and cheap_bounder is not None and cheap_attempts < 1):
                targets = sorted(pending)
                cheap_attempts += 1
                try:
                    accept(cheap_bounder.evaluate(model, targets, answer["states"], gain), targets)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"adjoint {type(exc).__name__}: {exc}")
            # With only one or two unresolved candidates, enumerate directly.
            # The threshold only schedules computation; it is not a prune rule.
            if len(pending) >= 3 and bounder is not None and face_attempts < 1:
                targets = sorted(pending)
                tight_attempts += 1
                try:
                    if free_attempts == 0:
                        free_attempts += 1
                        evaluated = bounder.evaluate(model, targets, face_passes=0)
                        accept(evaluated | {"kind": "forward"}, targets)
                    else:
                        face_attempts += 1
                        evaluated = bounder.evaluate(model, targets, answer["controls"])
                        accept(evaluated | {"kind": "face"}, targets)
                except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    certificate_failures.append(f"tight {type(exc).__name__}: {exc}")
        certificate_ns += perf_counter_ns()-began
        if pending:
            next_horizon = (min(pending, key=lambda n: (floors[n], n))
                            if mode == "paces" else min(pending))
    trace = {"horizons": horizons, "selected_horizon": selected, "local_QP_J": upper,
             "order": order, "candidate_solves": len(solved), "excluded": rejected,
             "certificate_ns": certificate_ns, "certificate_failures": certificate_failures,
             "bound_evaluations": evaluations, "screening_policy": policy,
             "adjoint_attempts": cheap_attempts, "tight_attempts": tight_attempts,
             "frontloaded_free_pass": frontloaded, "free_attempts": free_attempts,
             "face_attempts": face_attempts,
             "native_qp_ns": sum(v.get("wall_ns", 0) for v in solved.values()),
             "solved": [{"N": n, "J": solved[n]["J"], "iterations": solved[n]["iterations"],
                         "residuals": solved[n]["residuals"],
                         "raw_controls": np.asarray(solved[n]["raw_controls"]),
                         "controls": np.asarray(solved[n]["controls"])} for n in order]}
    return SearchResult(selected, solved[selected], trace)

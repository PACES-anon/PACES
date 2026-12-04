"""Allow an inexpensive shared-face check when only one warm candidate remains."""
import hashlib
import inspect
from pathlib import Path


FROZEN = "395f6e5ecc4055df96e26b33657d9b4b4a420592612f7dc562c08b2ad760353f"
GUARD = '''        if face_attempts or kernel is None or len(solved)<cold_ordering["face_min_solved"] or not pending:
            return'''
NEW_GUARD = '''        if face_attempts or kernel is None or not pending:
            return
        early_singleton = not cold_start and len(solved) == 1 and len(pending) == 1
        if not early_singleton and len(solved) < cold_ordering["face_min_solved"]:
            return'''
ADMISSION = '''        allowed=affordable(estimate)
        face_estimates.append({"targets":targets,"target_count":len(targets),'''
NEW_ADMISSION = '''        # Use only this request's observed free-batch, strict-lower and
        # canonical-call times. Never prune on these estimates.
        expected_lower = (times["dual_validation_ns"] // max(admitted,1)) if early_singleton else 0
        cheaper = not early_singleton or estimate + expected_lower < unit_cost
        allowed = cheaper and affordable(estimate + expected_lower)
        face_estimates.append({"targets":targets,"target_count":len(targets),
            "early_singleton":early_singleton,"estimated_lower_ns":expected_lower,
            "estimated_cheaper_than_solve":cheaper,'''


def specialize(source, filename, namespace):
    # Keeping a copy of the 400-line search here would allow the production
    # comparator and acceptance code to diverge. Change two admission sites.
    for before, after in ((GUARD, NEW_GUARD), (ADMISSION, NEW_ADMISSION)):
        if source.count(before) != 1:
            raise ValueError("Unrecognized shared-face admission site")
        source = source.replace(before, after)
    names = dict(namespace)
    exec(compile(source, filename+"#early_singleton_face", "exec"), names)
    return names["search"]


def install():
    from experiments.strict_runtime import bootstrap
    search_module = bootstrap.frozen
    path = Path(search_module.__file__)
    if (hashlib.sha256(path.read_bytes()).hexdigest() != FROZEN
            or search_module.search.__code__.co_filename != str(path)):
        raise ValueError("Expected the registered strict search")
    search_module.search = specialize(inspect.getsource(search_module.search), str(path),
                                      search_module.search.__globals__)

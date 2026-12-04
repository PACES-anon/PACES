"""Admit one warm shared-face pass for a pair of remaining horizons.

Only the scheduling decision changes. The original search still prices each
admitted witness on its own model and enumerates all unresolved candidates.
"""

from . import single_face


def specialize(source, filename, namespace):
    # Reuse the previous singleton policy and all the original proof code.
    guard = single_face.NEW_GUARD.replace(
        '        if not early_singleton and len(solved)',
        '        early_pair = not cold_start and len(solved) == 1 and len(pending) == 2\n'
        '        if not (early_singleton or early_pair) and len(solved)')
    admission = single_face.NEW_ADMISSION.replace(
        '        expected_lower = (times["dual_validation_ns"] // max(admitted,1)) if early_singleton else 0',
        '        early_check = early_singleton or early_pair\n'
        '        expected_lower = len(targets) * (times["dual_validation_ns"] // max(admitted,1)) if early_check else 0'
    ).replace(
        'cheaper = not early_singleton or',
        'cheaper = not early_check or'
    ).replace(
        '"early_singleton":early_singleton,',
        '"early_singleton":early_singleton,"early_pair":early_pair,'
    )
    if guard.count("early_pair") != 2 or admission.count("early_pair") != 3:
        raise ValueError("Unexpected singleton-face expansion")
    for before, after in ((single_face.GUARD,guard),(single_face.ADMISSION,admission)):
        if source.count(before) != 1:
            raise ValueError("Unexpected phase-three face scheduling site")
        source = source.replace(before,after)
    names = dict(namespace)
    exec(compile(source,filename+"#early_pair_face","exec"),names)
    return names["search"]

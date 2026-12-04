"""Apply lifecycle and return-status fixes to the pinned author source before compilation."""
from hashlib import sha256
from pathlib import Path

PRISTINE = "139a88c15cde81f7632595ef810256cacce569e7f6792ae2ea04d6233af4a9bf"


def corrected(source):
    changes = (
        # The recursive variant never constructs the monolithic KKT object.
        ("csc * KKT_temp;     // Temporary KKT pointer",
         "csc * KKT_temp = OSQP_NULL;     // No monolithic KKT in the recursive solver"),
        # pivot_final fills Lp[n]; its following optional sentinel is out of range at the cap.
        ("    Lmat->p[Lmat_col+1] = Lmat_ptr;","    Lmat->p[Lmat_col] = Lmat_ptr;"),
        # Let a failed pivot reach the caller before the new matrices are installed.
        ("    LDL_update_from_pivot(s->L, s->Dinv, s->P, X_even,",
         "    c_int status = LDL_update_from_pivot(s->L, s->Dinv, s->P, X_even,"),
        ("    update_problem_size(s, Nnew*(nx+nu), Nnew*(nx+ny)+nt);",
         "    if (status != 0) return status;\n    return update_problem_size(s, Nnew*(nx+nu), Nnew*(nx+ny)+nt);"),
        ("    update_AP_matrices( data_rldl, work->data, data_rldl->N, N);",
         "    if (result != 0) return result;\n    update_AP_matrices( data_rldl, work->data, data_rldl->N, N);"),
    )
    for before, after in changes:
        if source.count(before) != 1:
            raise ValueError(f"Unexpected recursive LDL source near {before!r}")
        source = source.replace(before, after)
    return source


def prepare_source(root: Path, destination: Path):
    """Write the build-local correction, accepting a pristine or previously corrected checkout."""
    import subprocess

    relative = "src/recursive_ldl.c"
    pristine = subprocess.check_output(["git", "-C", str(root), "show", "HEAD:" + relative])
    if sha256(pristine).hexdigest() != PRISTINE:
        raise ValueError("Unrecognized upstream solver file")
    patched = corrected(pristine.decode("utf-8")).encode("utf-8")
    path = root / relative
    current = path.read_bytes()
    if current not in (pristine, patched):
        raise ValueError("Unexpected local modifications to upstream solver")
    destination.write_bytes(patched)
    return sha256(patched).hexdigest()

"""Same-AVX certificate implementation; complete decisions must stay bitwise.

The frozen dispatch accounting helpers retain every comparison and error.
Only the declared gate is strengthened: previous/current identity is mandatory.
"""
from experiments.dispatch_latency import audit_policy as previous

MODES = previous.MODES
acceptance = previous.acceptance
verify_nonlinear_queue = previous.verify_nonlinear_queue
diagnostics = previous.diagnostics


def policy(config):
    from .controller import configuration
    configuration(config)
    return previous.policy(config) | {
        "name":"shared_face_same_runtime",
        "old_new_bitwise_required":True,
        "scope":"All arms share the frozen AVX backend, objective, constraints, initialization, tolerance and iteration caps. Only PACES certificate propagation changes. New Full/PACES, previous/current PACES and source replay require complete bitwise decision identity."}


def check_metadata(mode, metadata, config):
    if metadata.get("qp_warm_start_contract") != policy(config)["qp_warm_start_contract"]:
        raise ValueError("Every arm must retain the original cold-QP initialization")


def summarize(result, rows, config):
    saved = previous.summarize(result, rows, config)
    rule = policy(config)
    gates = dict(saved["verification_gates"])
    gates["old_new_identity_when_required"] = (
        result["old_backend_regression_matches"] ==
        result["old_backend_regression_bitwise_matches"] == len(rows))
    return saved | {"comparison_policy":rule, "verification_gates":gates,
        "verified":bool(all(gates.values())),
        "old_new_identity_scope":"Required complete bitwise identity on the shared AVX runtime",
        "raw_failures_scope":"Every original comparison mismatch retained; prior/current bitwise mismatches are mandatory gate failures"}

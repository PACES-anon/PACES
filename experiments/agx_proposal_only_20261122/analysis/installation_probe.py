"""Local native installation/ownership probe; no planner or latency samples."""
import gc
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

# Local Mac lacks Clarabel. Its unused import is stubbed only for constructing
# the controller's class; no canonical QP, SQP, request or timing is executed.
sys.modules.setdefault('clarabel', ModuleType('clarabel'))
from experiments.agx_proposal_only_20261122 import kernels
from experiments.certificate_reuse.controller import RequestVerifier
from experiments.first_tick.native_forward import ForwardBounds
from experiments.hover_p95_acyclic.backend import translation
from experiments.strict_latency.interval_bounds import IntervalBounds, BoundModel
from experiments.strict_latency.interval_probe import case, signature
from experiments.strict_runtime.bootstrap import LeanController
from experiments.strict_runtime.certificate import PairedBounds

root = Path(__file__).resolve().parents[3]
out = root / 'build/agx-proposal-only-installation-probe'
out.mkdir(parents=True, exist_ok=True)
paired = PairedBounds(IntervalBounds(out, variant='neighbors'), out)
forward = ForwardBounds(out)
controller = LeanController.__new__(LeanController)
controller.mode = 'paces'
controller.horizons = list(kernels.HORIZONS)
controller.config = {'untouched_policy_sentinel': [1, 2, 3]}
controller.verification_max_checks = 16
controller.cold_bootstrap = controller.schedule_enabled = controller.native_witness = True
controller.pool = object()
controller.native = object()
controller.bounder = SimpleNamespace(forward=SimpleNamespace(engine=forward))
controller.refiners = {h: object() for h in controller.horizons}
controller.verifier = RequestVerifier(paired)
controller.metadata = {'numerical_certificate': dict(paired.metadata)}
model, witness, controls = next(case())
old_bound = paired.bind(model)
expected = [signature(old_bound.floor(model, 1)), signature(old_bound.lower(model, witness)),
            signature(old_bound.upper(model, controls))]
old_function, old_library = forward.function, forward.library
old_verifier = controller.verifier
old_forward_state = vars(forward).copy()
old_gc = gc.isenabled(), gc.get_threshold()
assert kernels.install(controller, out, 'reference') is controller
assert controller.metadata == {'numerical_certificate': paired.metadata}
assert forward.function is old_function
assert kernels.install(controller, out, 'proposal_only') is controller
assert controller.verifier is old_verifier and controller.verifier.engine is paired
bound = paired.bind(model)
assert type(bound) is BoundModel
assert all(bound._functions[k] is old_bound._functions[k] for k in ('lower', 'upper', 'floor'))
actual = [signature(bound.floor(model, 1)), signature(bound.lower(model, witness)),
          signature(bound.upper(model, controls))]
assert actual == expected
assert forward.function is not old_function and forward.library is not old_library
assert all(getattr(forward, k) is v for k, v in old_forward_state.items()
           if k not in ('library', 'function'))
assert old_gc == (gc.isenabled(), gc.get_threshold())
assert controller.metadata['agx_proposal_kernel']['translation_sha256'] == hashlib.sha256(translation().encode()).hexdigest()
try:
    kernels.install(controller, out, 'proposal_only')
except ValueError:
    pass
else:
    raise AssertionError('Duplicate installation accepted')
result = dict(passed=True, scope='Local Mac native installation and ownership only; no controller requests, QP/SQP solves or latency sampling; unused Clarabel import stubbed',
              unchanged_verifier=True, unchanged_paired_binding=True, unchanged_three_interval_function_identities=True,
              unchanged_forward_buffers_and_model_owners=True, unchanged_gc=True, unchanged_policy=True,
              interval_endpoint_checks=3, duplicate_install_rejected=True,
              proposal_translation_sha256=controller.metadata['agx_proposal_kernel']['translation_sha256'],
              sources=kernels.source_manifest())
(out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'sources'}, indent=2))

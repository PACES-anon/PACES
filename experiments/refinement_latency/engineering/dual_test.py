"""Constructor/options checks without executing an optimization problem."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import alloc_backend, dual_backend as dual


class Wrapper:
    def __init__(self, solver, horizon, bridge):
        self._solver, self.horizon, self.bridge = solver, horizon, bridge

    def __getattr__(self, name):
        return getattr(self._solver, name)


class DualOptionsTests(unittest.TestCase):
    def options(self, hessian="EXACT"):
        return SimpleNamespace(**dual.COLD_OPTIONS, hessian_approx=hessian,
                               qp_solver_cond_N=5, nlp_solver_max_iter=20, qp_tol=1e-7, tol=1e-6)

    def test_exact_only_three_options_and_first_qp_remains_cold(self):
        options=self.options(); before=vars(options).copy()
        self.assertEqual(dual.apply_exact_policy(SimpleNamespace(solver_options=options)), dual.EXACT_OPTIONS)
        self.assertEqual(vars(options), before | dual.EXACT_OPTIONS)
        self.assertFalse(options.nlp_solver_warm_start_first_qp)
        self.assertFalse(options.nlp_solver_warm_start_first_qp_from_nlp)

    def test_gauss_newton_and_unexpected_defaults(self):
        options=self.options("GAUSS_NEWTON"); before=vars(options).copy()
        self.assertEqual(dual.apply_exact_policy(SimpleNamespace(solver_options=options)), dual.COLD_OPTIONS)
        self.assertEqual(vars(options), before)
        options.nlp_solver_warm_start_first_qp=True
        with self.assertRaises(ValueError):
            dual.apply_exact_policy(SimpleNamespace(solver_options=options))
        del options.nlp_solver_warm_start_first_qp
        with self.assertRaises(AttributeError):
            dual.warm_options(options)

    def test_constructor_keeps_compiled_cold_gn_and_metadata_matches_actual_options(self):
        built=[]; reset_calls=[]

        def ocp(horizon, directory, hessian, cond):
            options=self.options(hessian)
            options.qp_solver_cond_N=min(horizon,cond)
            options.regularize_method="NO_REGULARIZE"
            options.qp_solver_ric_alg=options.qp_solver_cond_ric_alg=0 if hessian=="EXACT" else 1
            options.reg_epsilon=1e-4
            return SimpleNamespace(
                model=SimpleNamespace(name=f"model_{hessian}_{horizon}"),
                solver_options=options,
                code_gen_options=SimpleNamespace(code_export_directory=str(Path(directory)/"generated"),
                                                  ext_fun_compile_flags="-O2"))

        class Solver:
            def __init__(self, problem, verbose=False):
                self.ocp=problem; built.append(self)
                directory=Path(problem.code_gen_options.code_export_directory)
                directory.mkdir(parents=True,exist_ok=True)
                (directory/"ocp.json").write_text(json.dumps(vars(problem.solver_options)))

            def reset(self, reset_qp_solver_mem):
                reset_calls.append((self.ocp.solver_options.hessian_approx,reset_qp_solver_mem))

        provenance=lambda problem,solver,compiler:{
            "requested_flags":problem.code_gen_options.ext_fun_compile_flags,
            "directory":problem.code_gen_options.code_export_directory,
            "model_source_identity":"test-fixture"}
        case=SimpleNamespace(q=np.ones(12),r=np.ones(4),qf=np.ones(12))
        native=SimpleNamespace(metadata={"native":"unchanged"})
        with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", {
                "casadi":SimpleNamespace(__version__=dual.reference.CASADI_VERSION),
                "acados_template":SimpleNamespace(AcadosOcpSolver=Solver)}))
            stack.enter_context(patch.dict("os.environ",{"ACADOS_SOURCE_DIR":temporary}))
            stack.enter_context(patch.object(dual.subprocess,"check_output",return_value=dual.reference.ACADOS_COMMIT+"\n"))
            stack.enter_context(patch.object(dual.reference,"case_for",return_value=case))
            stack.enter_context(patch.object(dual,"build_ocp",side_effect=lambda n,d,c:ocp(n,d,c["hessian"],c["condensing_horizon"])))
            stack.enter_context(patch.object(dual.reference,"build_ocp",side_effect=lambda n,s,d:ocp(n,d,"GAUSS_NEWTON",10)))
            stack.enter_context(patch.object(dual,"provenance",return_value={"compiler":"fixture"}))
            stack.enter_context(patch.object(dual,"compiled_provenance",side_effect=provenance))
            stack.enter_context(patch.object(alloc_backend,"compiled_provenance",side_effect=provenance))
            stack.enter_context(patch.object(dual,"NativeIO",return_value=SimpleNamespace(metadata={"io":"unchanged"})))
            stack.enter_context(patch.object(dual,"BatchedIO",Wrapper))
            stack.enter_context(patch.object(alloc_backend,"BatchedIO",Wrapper))
            instance=dual.Refiner(40,generated=temporary,native=native,
                                  config={"hessian":"EXACT","condensing_horizon":5,"regularization":"NO_REGULARIZE"})
            self.assertEqual(len(built),2)
            self.assertEqual(dual.warm_options(built[0].ocp.solver_options),dual.EXACT_OPTIONS)
            self.assertEqual(dual.warm_options(built[1].ocp.solver_options),dual.COLD_OPTIONS)
            self.assertEqual([s.ocp.solver_options.qp_solver_cond_N for s in built],[5,10])
            for solver in built:
                self.assertEqual(solver.ocp.code_gen_options.ext_fun_compile_flags,dual.FLAGS)
                self.assertIn("dual_hot_start_",solver.ocp.code_gen_options.code_export_directory)
            self.assertEqual(instance.metadata["qp_warm_start"],2)
            self.assertEqual(instance.fallback.metadata["qp_warm_start"],0)
            for owner,expected in ((instance,dual.EXACT_OPTIONS),(instance.fallback,dual.COLD_OPTIONS)):
                self.assertEqual(owner.metadata["qp_warm_start_contract"],
                                 {"first_qp":False,"from_nlp":False,"EXACT":2,
                                  "GAUSS_NEWTON":0,"scope":"within-request"})
                for key,value in expected.items():
                    self.assertEqual(owner.metadata["qp_initialization"][key],value)
            self.assertIs(instance.native,instance.fallback.native)
            self.assertEqual(reset_calls,[("GAUSS_NEWTON",1),("EXACT",1),("GAUSS_NEWTON",1)])
            self.assertIsNone(instance.previous)
            self.assertIsNone(instance.fallback.previous)

    def test_request_reset_and_fallback_policy_are_inherited_without_override(self):
        for name in ("request","reset","invalidate","_unusable","_attempt_summary"):
            self.assertIs(getattr(dual.Refiner,name),getattr(dual.ReferenceRefiner,name))
        for kwargs in ({"io_mode":"prepared"},{"output_mode":"legacy"},{"pointer_mode":"legacy"}):
            with self.assertRaises(ValueError):
                dual.Refiner(**kwargs)


if __name__=="__main__":
    unittest.main()

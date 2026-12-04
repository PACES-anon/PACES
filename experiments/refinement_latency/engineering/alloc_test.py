"""Portable provenance tests; numerical integration belongs to the acados run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import alloc_build as build


class CompilationProvenanceTests(unittest.TestCase):
    def test_only_declared_flags_change(self):
        model, options = object(), object()
        ocp = SimpleNamespace(model=model, solver_options=options,
                              code_gen_options=SimpleNamespace(ext_fun_compile_flags="-O2"))
        self.assertEqual(build.set_flags(ocp), "-O2")
        self.assertIs(ocp.model, model)
        self.assertIs(ocp.solver_options, options)
        self.assertEqual(ocp.code_gen_options.ext_fun_compile_flags, build.FLAGS)
        with self.assertRaises(ValueError):
            build.set_flags(ocp)

    def test_full_compiler_and_both_target_expansions_are_preserved(self):
        build.compiler_provenance.cache_clear()

        def command(args, **kwargs):
            if args[0] == "make":
                return "CC = cc\n" if "-np" in args else "GNU Make full version\n"
            if "--version" in args:
                return "GCC full version\nCopyright detail\n"
            if "-dumpmachine" in args:
                return "x86_64-linux-gnu\n"
            return " ".join(args)+"\ncomplete option expansion\n"

        with patch.object(build, "_command", side_effect=command):
            item = build.compiler_provenance(None, None)
        self.assertIn("Copyright detail", item["version_full"])
        for name in ("reference", "candidate"):
            for group in ("target", "optimizers"):
                self.assertIn("complete option expansion", item["flags"][name][group]["stdout"])
        self.assertNotIn("-march=native", item["flags"]["reference"]["target"]["command"])
        self.assertIn("-ffp-contract=off", item["flags"]["candidate"]["target"]["command"])
        build.compiler_provenance.cache_clear()

    def _fixture(self, directory):
        directory=Path(directory)
        (directory/"Makefile").write_text(f"CFLAGS = -fPIC -std=c99 {build.FLAGS}\n")
        (directory/"ocp.json").write_text("{}\n")
        (directory/"model_model").mkdir()
        (directory/"model_model/model_dyn.c").write_text("/* identical generated numerical source */\n")
        (directory/"acados_solver_model.c").write_text("/* generated wrapper */\n")
        for name in ("solver.so", "libacados.so", "libhpipm.so", "libblasfeo.so"):
            (directory/name).write_bytes(name.encode())
        ocp=SimpleNamespace(model=SimpleNamespace(name="model"), name="ocp_model",
                            code_gen_options=SimpleNamespace(code_export_directory=str(directory),
                                                             acados_lib_path=str(directory)))
        solver=SimpleNamespace(shared_lib_name=str(directory/"solver.so"))
        compiler={"command":["cc"], "version_full":"complete compiler version\n"}
        return ocp,solver,compiler

    def test_manifest_keeps_model_and_dependency_identity(self):
        with TemporaryDirectory() as directory:
            args=self._fixture(directory)
            with patch.object(build, "_command", side_effect=[
                f"cc -fPIC -std=c99 {build.FLAGS} -Iinclude -c -o model.o model.c\n", "ldd full output\n"]):
                item=build.compiled_provenance(*args)
            complete=json.loads(Path(item["provenance_path"]).read_text())
            self.assertEqual(set(complete["dependencies"]), {"libacados.so", "libhpipm.so", "libblasfeo.so"})
            self.assertEqual(complete["generated_model_c_sha256"]["model_model/model_dyn.c"],
                             build.sha256(Path(directory)/"model_model/model_dyn.c"))
            self.assertEqual(item["provenance_sha256"], build.sha256(item["provenance_path"]))

    def test_effective_unsafe_or_overridden_flags_are_rejected(self):
        for extra in ("-ffast-math", "-ffp-contract=fast", "-O2"):
            with self.subTest(extra=extra), TemporaryDirectory() as directory:
                args=self._fixture(directory)
                with patch.object(build, "_command", return_value=
                                  f"cc -fPIC -std=c99 {build.FLAGS} {extra} -c -o model.o model.c\n"):
                    with self.assertRaises(ValueError):
                        build.compiled_provenance(*args)


if __name__ == "__main__":
    unittest.main()

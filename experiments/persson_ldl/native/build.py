"""Build the pinned Persson recursive LDL implementation locally using a C/C++ toolchain."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from .upstream import prepare_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ROOT / "build/persson_ldl"
ORIGIN = "https://github.com/laperss/osqp-recursive-ldl"
COMMIT = "5b2f9bc612be2f923bdd34f32a002d0586820fbd"
QDLDL = "7d16b70a10a152682204d745d814b6eb63dc5cd2"
EXAMPLE = "50a3b2202fd8d90ad0aef694766d794d128d5d5b"
LIB = "libpersson.dylib" if sys.platform == "darwin" else "libpersson.so"


def run(*args, cwd=None):
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def output(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out, source=None):
    if sys.platform not in ("darwin", "linux"):
        raise ValueError("Build tested on macOS; the compiler recipe also supports Linux.")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tree = Path(source).resolve() if source else out/"osqp"
    if not tree.exists():
        with TemporaryDirectory(dir=out) as td:
            stage = Path(td)/"source"
            run("git","init","-q",stage)
            run("git","fetch","-q","--depth=1",ORIGIN,COMMIT,cwd=stage)
            run("git","checkout","-q","--detach","FETCH_HEAD",cwd=stage)
            run("git","submodule","update","--init","--recursive","--depth=1",cwd=stage)
            stage.rename(tree)
    direct = tree/"lin_sys/direct/qdldl"
    qd = direct/"qdldl_sources"
    if output("git","rev-parse","HEAD",cwd=tree)!=COMMIT or output("git","rev-parse","HEAD",cwd=qd)!=QDLDL:
        raise ValueError("Upstream solver or QDLDL revision differs")
    for checkout, allowed in ((tree, {"src/recursive_ldl.c"}), (qd, set())):
        tracked = set(output("git","diff","--name-only","HEAD",cwd=checkout).splitlines())
        if tracked - allowed:
            raise ValueError(f"Unpinned changes in solver checkout {tracked - allowed}")
    cc = os.environ.get("CC","cc")
    cxx = os.environ.get("CXX","c++")
    with TemporaryDirectory(dir=out) as td:
        stage = Path(td)
        patched = stage/"recursive_ldl.c"
        patch_hash = prepare_source(tree, patched)
        system = "IS_MAC" if sys.platform=="darwin" else "IS_LINUX"
        (stage/"osqp_configure.h").write_text(f"#pragma once\n#define {system}\n#define PRINTING\n#define PROFILING\n")
        (stage/"qdldl_types.h").write_text("#pragma once\n#include <limits.h>\ntypedef int QDLDL_int;\n"
                                           "typedef double QDLDL_float;\ntypedef unsigned char QDLDL_bool;\n"
                                           "#define QDLDL_INT_MAX INT_MAX\n")
        includes = [stage,tree/"include",tree/"lin_sys",direct,direct/"amd/include",qd/"include"]
        flags = ["-O3","-fPIC","-fcommon",*["-I"+str(d) for d in includes]]
        src = sorted((tree/"src").glob("*.c"))
        src = [patched if p.name == "recursive_ldl.c" else p for p in src if p.name!="ctrlc.c"] + sorted((direct/"amd/src").glob("*.c"))
        src += [tree/"lin_sys/lib_handler.c", direct/"qdldl_interface.c", qd/"src/qdldl.c"]
        def compile_c(p):
            # Legacy source aliases the opaque linear-solver pointer with the QDLDL instance.
            run(cc, "-std=gnu99", "-Wno-int-conversion", "-Wno-incompatible-pointer-types", "-Wno-format",
                "-Wno-implicit-function-declaration", *flags, "-c",p,"-o",stage/(p.stem+".o"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(compile_c,src))
        run(cxx,"-std=c++11",*flags,"-c",HERE/"bridge.cpp","-o",stage/"bridge.o")
        link = ["-dynamiclib"] if sys.platform=="darwin" else ["-shared","-Wl,-Bsymbolic"]
        run(cxx,*link,*sorted(stage.glob("*.o")),"-lm",*(["-ldl"] if sys.platform=="linux" else []),"-o",stage/LIB)
        info=dict(upstream=ORIGIN,commit=COMMIT,qdldl_commit=QDLDL,example_commit=EXAMPLE,platform=platform.platform(),
                  compiler=output(cc,"--version").splitlines()[0],cpp_compiler=output(cxx,"--version").splitlines()[0],
                  precision="double",index_bits=32,optimization="-O3",patched_recursive_ldl_sha256=patch_hash,
                  adapter_sha256=sha(HERE/"bridge.cpp"),binary_sha256=sha(stage/LIB))
        (stage/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
        (stage/LIB).replace(out/LIB)
        (stage/"manifest.json").replace(out/"manifest.json")
    return info


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT)
    p.add_argument("--source",type=Path,help="Optional cache of the exact author revision with its pinned submodule")
    a=p.parse_args()
    print(json.dumps(build(a.out,a.source)))

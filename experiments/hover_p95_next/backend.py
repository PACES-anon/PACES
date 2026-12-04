"""Batch independent horizon adjoints and construct proposals for strict verification."""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile

from experiments.hover_p95 import backend as prior

SOURCE = Path(__file__).with_name("adjoints.c")
INVERSE = Path(__file__).with_name("inverse.c")


def translation():
    text = prior._proposal_translation()
    begin = text.index("    for(int t=0;t<count;t++) {\n        int h=horizons[t];", text.index("int fast_ns_forward_bounds("))
    end = text.index("    return 0;\n}", begin)
    replacement = SOURCE.read_text()
    replacement = re.sub(r"\b(factor|solve|dual_pair)\b", r"fast_\1", replacement)
    text = text[:begin] + replacement + text[end:]
    # This exact-real inverse identity only constructs candidate multipliers.
    # Canonical primal solves and strict outward verification retain their own
    # arithmetic. The same per-row scaling is shared for all covariance entries.
    begin = text.index("static void proposal_inverse(")
    end = text.index("static int proposal_covariance(", begin)
    text = text[:begin] + INVERSE.read_text() + "\n" + text[end:]
    prefix, fast = text.split("static void proposal_inverse(", 1)
    fast = fast.replace("for(int i=0;i<n;i++)qh[i]=sqrt(q[i]);",
                        "double inverse_qh[12];for(int i=0;i<n;i++){qh[i]=sqrt(q[i]);inverse_qh[i]=1./qh[i];}", 1)
    fast = fast.replace("/(qh[i]*qh[j]);", "*inverse_qh[i]*inverse_qh[j];")
    text = prefix + "static void proposal_inverse(" + fast
    # Retain the original generic batch for capacities beyond this SIMD pack.
    text = text.replace("if(n!=12 || m!=4) return", "if(n!=12 || m!=4 || count>8) return")
    return text


def install(controller, generated):
    prior.install(controller, generated)
    engine = controller.bounder.forward.engine
    metadata = controller.metadata["hover_p95_proposal"]
    text = translation()
    source_hash = hashlib.sha256(text.encode()).hexdigest()
    compiler, flags = metadata["compiler"], metadata["flags"]
    key = hashlib.sha256(repr((source_hash,compiler,metadata["compiler_version"],flags)).encode()).hexdigest()[:24]
    folder = Path(generated)/"batched_adjoints"/key
    folder.mkdir(parents=True,exist_ok=True)
    lib = folder/("proposal.dylib" if platform.system()=="Darwin" else "proposal.so")
    source = folder/"proposal.c"
    if source.exists() and source.read_text()!=text:
        raise ValueError("Generated adjoint translation changed")
    source.write_text(text)
    if not lib.exists():
        fd,name=tempfile.mkstemp(dir=folder,prefix=".proposal-")
        os.close(fd)
        temporary=Path(name)
        try:
            subprocess.run([compiler,*flags,str(source),"-lm","-o",str(temporary)],check=True)
            temporary.replace(lib)
        finally:
            temporary.unlink(missing_ok=True)
    library=ctypes.CDLL(str(lib))
    function=library.ns_forward_bounds
    function.argtypes=engine.function.argtypes
    function.restype=engine.function.restype
    engine.library,engine.function=library,function
    controller.metadata["hover_p95_next_proposal"]=dict(
        translation_sha256=source_hash,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,INVERSE)},
        library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),compiler=compiler,flags=flags,
        scope="Independent adjoints retain each ordered triangular solve; symmetric inverse products construct proposals validated by original strict intervals")
    from .binding import install as install_binding
    install_binding(controller)
    return controller

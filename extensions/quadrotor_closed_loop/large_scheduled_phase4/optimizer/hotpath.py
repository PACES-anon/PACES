"""PACES-only preparation for the Orange Pi's 12-state, four-motor workload."""
import ctypes
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys


HERE = Path(__file__).resolve().parent
FORWARD_HASH = "9fee9d3ba4bb7c6ac7c6d7be7e20e1ef364d6478f1834c29568f48067ccf0c6c"
SOURCES = {
    "interval_bounds.c": "3d0b374fb3ffe5a2ee911c5aa3fe7ae48ec2c0623de2ffad32157d0e205ee125",
    "paired_lower.c": "3c8b1cacf35733ff58c80a947b39081f526fa3bb5675feb668ffa45c9da2583e",
    "arm_interval.c": "21e50b22e2d65909060346f596840b6fde0aa09ab1ec73e6988a4dd5abfe24c3",
    "arm_lower.c": "54559ab80dad035cfd6bdd82f84c74ca2b0e2c3962fda0eddd0c982b46995588",
}


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def interval_source(scalar, paired):
    # Use the actual running scalar and paired C sources for the generic paths.
    def checked(path):
        data = path.read_bytes()
        if fingerprint(data) != SOURCES[path.name]:
            raise ValueError(f"Unexpected native certificate source: {path}")
        return data.decode()

    base = checked(scalar)
    for path, include in ((paired, "../strict_latency/interval_bounds.c"),
                          (HERE/"arm_interval.c", "../strict_runtime/paired_lower.c"),
                          (HERE/"arm_lower.c", "../agx_arm_cert_20261122/arm_interval.c")):
        source = checked(path)
        directive = f'#include "{include}"'
        if source.count(directive) != 1:
            raise ValueError(f"Unexpected C include: {path}")
        base = source.replace(directive, base)
    return base


def proposal_source(original):
    """Specialize loop dimensions only. Keep every accumulator's operation order."""
    if fingerprint(original.encode()) != FORWARD_HASH:
        raise ValueError("Unexpected original proposal translation")
    entry = re.search(r"int ns_forward_bounds\((.*?)\) \{", original, re.S)
    params = entry[1]
    args = ",".join(re.search(r"(\w+)$", arg.strip())[1] for arg in params.split(","))
    names = ["factor", "solve", "solve_columns", "forward", "dual_pair",
             "ns_forward_workspace_size", "ns_forward_bounds"]
    fast = original
    for name in names:
        pattern = r"(\b(?:int|void|size_t) " + name + r"\()([^)]*)(\)\s*\{)"
        def specialize(match):
            signature = match[2]
            constants = []
            for dim, value in (("n", 12), ("m", 4)):
                signature, changed = re.subn(r"\bint "+dim+r"\b", "int "+dim+"_argument", signature)
                if changed:
                    constants.append(f"const int {dim}={value};")
            return match[1]+signature+match[3]+"".join(constants)
        fast, replacements = re.subn(pattern, specialize, fast)
        if replacements != 1:
            raise ValueError(f"Unrecognized proposal function: {name}")
    # Originally the inner loop strides down a matrix column. Traverse its
    # independent output rows first and contiguous columns last. For each
    # individual result, z remains strictly increasing; preserve the zero skip.
    before = """for(int z=0;z<n;z++)for(int j=0;j<n;j++)if(Ak[j*n+z]!=0.)
            for(int i=0;i<n;i++)next[i*n+j]+=PA[i*n+z]*Ak[j*n+z];"""
    after = """for(int z=0;z<n;z++)for(int i=0;i<n;i++)
            for(int j=0;j<n;j++)if(Ak[j*n+z]!=0.)next[i*n+j]+=PA[i*n+z]*Ak[j*n+z];"""
    if fast.count(before) != 1:
        raise ValueError("Unexpected covariance loop")
    fast = fast.replace(before, after)
    symbols = r"\b("+"|".join(names)+r")\b"
    # The fast functions only receive (n,m)=(12,4); all their factor/solve
    # calls are over the n-state coordinates, including solve_columns.
    return (re.sub(symbols, r"old_\1", original)+"\n"+
            re.sub(symbols, r"fixed_\1", fast)+"\n"+
            f"int ns_forward_bounds({params}) {{\n"
            f"  if(n==12 && m==4) return fixed_ns_forward_bounds({args});\n"
            f"  return old_ns_forward_bounds({args});\n}}\n")


def compile_library(directory, name, source, compiler, flags):
    # The generated directory is unique to this serialized worker session.
    folder = directory / "opi_paces_hotpath"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".c")
    path.write_text(source)
    target = folder / (name + (".dylib" if sys.platform == "darwin" else ".so"))
    subprocess.run([compiler, *flags, str(path), "-lm", "-o", str(target)], check=True)
    return ctypes.CDLL(str(target)), dict(source_sha256=fingerprint(source.encode()),
        binary_sha256=fingerprint(target.read_bytes()), flags=flags)


def same_signature(library, name, original):
    fn = getattr(library, name)
    fn.argtypes, fn.restype = original.argtypes, original.restype
    return fn


def attach(controller, generated):
    from experiments.first_tick import native_forward
    from experiments.strict_runtime import certificate, bootstrap
    if type(controller) is not bootstrap.LeanController or tuple(controller.horizons) != tuple(range(30,61,5)):
        raise ValueError("Unexpected PACES controller or horizon domain")
    paired = controller.verifier.engine
    if type(paired) is not certificate.PairedBounds or paired.reference.variant != "neighbors":
        raise ValueError("Unexpected certificate path")
    reference = paired.reference
    compiler = reference.metadata["compiler"]
    flags = [*reference.metadata["compiler_flags"], "-O3"]
    interval, bounds_meta = compile_library(Path(generated), "interval",
        interval_source(certificate.scalar.SOURCE, certificate.SOURCE), compiler, flags)
    if interval.paces_arm_upper_lane_count() != 2 or interval.paces_restore_lower_lane_count() != 2:
        raise ValueError("Two-lane AArch64 certificate kernels are required")
    forward = controller.bounder.forward.engine
    proposal_flags = ["-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off", "-fPIC",
                      "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    if fingerprint(native_forward.source_text().encode()) != FORWARD_HASH:
        raise ValueError("Unexpected original proposal source")
    proposal, forward_meta = compile_library(Path(generated), "forward",
        (HERE/"batched_proposal.c").read_text(), compiler, proposal_flags)
    old_lower, old_upper, old_forward = paired.function, reference.library.paces_interval_upper, forward.function
    lower = same_signature(interval, "paces_restore_lower", old_lower)
    upper = same_signature(interval, "paces_arm_upper", old_upper)
    dispatch = same_signature(proposal, "ns_forward_bounds", old_forward)
    if directory := os.environ.get("PACES_OPI_PROBE_DIR"):
        from . import shadow
        lower, upper, dispatch = shadow.attach(directory, (lower,old_lower), (upper,old_upper),
                                                (dispatch,old_forward))
    paired.function, reference.library.paces_interval_upper, forward.function = lower, upper, dispatch
    # Keep original and new CDLLs alive for as long as any C pointer is used.
    controller.opi_paces_libraries = (interval, proposal)
    controller.metadata["opi_paces_hotpath"] = {
        "source_sha256": fingerprint(Path(__file__).read_bytes()), "interval": bounds_meta,
        "forward": forward_meta, "seven_horizons": list(controller.horizons),
        "shadow_replay": bool(os.environ.get("PACES_OPI_PROBE_DIR")),
        "singleton_face": True, "pair_face": True, "strict_zero_terminal_suffix": True,
        "cold_order_sha256": fingerprint((HERE/"cold_order.py").read_bytes()),
        "direct_face_sha256": fingerprint((HERE/"direct_face.py").read_bytes()),
        "prefix_sha256": fingerprint((HERE/"prefix_cert.py").read_bytes()),
        "face_order_sha256": fingerprint((HERE/"face_order.py").read_bytes()),
        "interval_baseline_sources": SOURCES, "original_forward_sha256": FORWARD_HASH,
    }
    from . import cold_order
    cold_order.prepare(controller)
    return controller


def install():
    # Hook precisely the PACES worker's factory. Do not change the fixed-SQP
    # process, search scheduler, validation, candidate solver, or SQP settings.
    from experiments.gc_lifetime_confirmation import factory
    from . import single_face, prefix_cert, face_order, direct_face, cold_order
    def combined(source, filename, namespace):
        return face_order.specialize(cold_order.specialize(direct_face.specialize(prefix_cert.specialize(source))), filename, namespace)
    single_face.specialize = combined
    single_face.install()
    baseline = factory.prior.make_controller
    def make(mode, config, generated):
        if mode != "paces":
            raise ValueError("The Orange Pi adapter is only for the PACES worker")
        return attach(baseline(mode, config, generated), generated)
    factory.prior.make_controller = make

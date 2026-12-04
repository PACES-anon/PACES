"""Pack and restore the complete closed-loop campaign with per-file SHA-256 checks."""
import argparse
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory
import zlib


INDEX = "index.json"
SCHEMA = "piper-campaign-archive-v1"
GZIP_MODE = "gzip-9-sync-finish"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gzip_bytes(plain, header, trailer):
    # gzip.open(..., "wt") flushes the text writer before closing the gzip stream.
    compressor = zlib.compressobj(9, wbits=-15)
    compressed = compressor.compress(plain) + compressor.flush(zlib.Z_SYNC_FLUSH) + compressor.flush()
    return header + compressed + trailer


def payload(path, original):
    """Use cross-episode XZ redundancy only if exact GZIP reconstruction is verified."""
    if path.name == "replans.jsonl.gz" and original[:4] == b"\x1f\x8b\x08\x08":
        end_name = original.find(b"\0", 10)
        if end_name >= 10:
            header, trailer = original[:end_name+1], original[-8:]
            plain = gzip.decompress(original)
            if gzip_bytes(plain,header,trailer) == original:
                return plain, dict(mode=GZIP_MODE, header=header.hex(), trailer=trailer.hex())
    return original, {"mode":"literal"}


def add(tar, name, data, metadata=None):
    member = tarfile.TarInfo(name)
    member.size = len(data)
    if metadata:
        member.pax_headers["PACES.encoding"] = json.dumps(metadata, separators=(",",":"))
    tar.addfile(member, io.BytesIO(data))


def pack(source, destination):
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a fresh archive path outside the source directory")
    if not (source/"sha256.json").is_file():
        raise ValueError("Expected a complete experiment folder with its producer manifest")
    destination.parent.mkdir(parents=True,exist_ok=True)
    files = sorted(source.rglob("*"), key=lambda p:(p.name,str(p.relative_to(source))))
    hashes = {}
    encoded = 0
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive_path = Path(tmp)/"archive.tar.xz"
        with lzma.open(archive_path,"wb",preset=3) as compressed, tarfile.open(fileobj=compressed,mode="w|") as tar:
            for path in files:
                if path.is_symlink():
                    raise ValueError(f"Source contains a symbolic link: {path}")
                if path.is_dir():
                    continue
                name = path.relative_to(source).as_posix()
                original = path.read_bytes()
                hashes[name] = sha(original)
                data, metadata = payload(path,original)
                encoded += metadata["mode"] == GZIP_MODE
                add(tar,"files/"+name,data,metadata)
            index = dict(schema=SCHEMA, zlib=zlib.ZLIB_RUNTIME_VERSION, files=hashes)
            add(tar,INDEX,json.dumps(index,sort_keys=True,separators=(",",":")).encode())
        # Publish only a finished file, with no replacement if the destination appeared mid-run.
        os.link(archive_path,destination)
    return dict(files=len(hashes), expanded_gzip_streams=encoded, archive_bytes=destination.stat().st_size)


def unpack(archive_path, destination):
    if destination.exists():
        raise ValueError("Choose a fresh directory for the restored campaign")
    destination.parent.mkdir(parents=True,exist_ok=True)
    hashes = {}
    index = None
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)/"restored"
        root.mkdir()
        with lzma.open(archive_path,"rb") as compressed, tarfile.open(fileobj=compressed,mode="r|") as tar:
            for member in tar:
                if not member.isfile() or index is not None:
                    raise ValueError("Unexpected archive entry")
                data = tar.extractfile(member).read()
                if member.name == INDEX:
                    index = json.loads(data)
                    continue
                parts = PurePosixPath(member.name).parts
                if len(parts) < 2 or parts[0] != "files" or ".." in parts:
                    raise ValueError("Invalid archive path")
                relative = PurePosixPath(*parts[1:]).as_posix()
                if relative in hashes:
                    raise ValueError("Duplicate archive path")
                metadata = json.loads(member.pax_headers["PACES.encoding"])
                if metadata["mode"] == GZIP_MODE:
                    data = gzip_bytes(data, bytes.fromhex(metadata["header"]), bytes.fromhex(metadata["trailer"]))
                elif metadata["mode"] != "literal":
                    raise ValueError("Unknown archive encoding")
                target = root.joinpath(*parts[1:])
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(data)
                hashes[relative] = sha(data)
        if index is None or index["schema"] != SCHEMA or hashes != index["files"]:
            raise ValueError("Restored files differ from the original digests; check the archive and zlib version")
        root.rename(destination)
    return dict(verified_files=len(hashes), source_zlib=index["zlib"], restored_zlib=zlib.ZLIB_RUNTIME_VERSION)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    create = commands.add_parser("pack")
    create.add_argument("--data",type=Path,required=True)
    create.add_argument("--out",type=Path,required=True)
    restore = commands.add_parser("unpack")
    restore.add_argument("--archive",type=Path,required=True)
    restore.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.command == "pack":
        print(json.dumps(pack(args.data,args.out)))
    else:
        print(json.dumps(unpack(args.archive,args.out)))

"""Verify the complete additive overlay before writing any project file."""
from pathlib import Path
import hashlib
import json
import sys
import tarfile
base=Path('/home/zzxnb/paces-onboard/20261122')
repo=base/'runtime/repo'
archive=base/'restore-p95-deploy/source-overlay.tar.gz'
old_hash='88d462fdd358a216d04c4c42279f91bbd0ad7e76d67ca5ac982c6d8a27cc82f3'
prefix='experiments/agx_restore_p95_20261122/'
extras={'agx-restore-p95-source-manifest.json','agx-restore-p95-run-stage.sh'}
def sha(data): return hashlib.sha256(data).hexdigest()
def require(ok,message):
    if not ok: raise ValueError(message)
require(len(sys.argv)==2 and len(sys.argv[1])==64,'Pass expected archive SHA-256')
require(sha(archive.read_bytes())==sys.argv[1],'Archive checksum differs')
old=json.loads((repo/'agx-arm-cert-source-manifest.json').read_text())
require(len(old)==775 and sha(json.dumps(old,sort_keys=True,separators=(',',':'),allow_nan=False).encode())==old_hash,'Accepted source closure differs')
for name,expected in old.items(): require(sha((repo/name).read_bytes())==expected,'Predecessor changed: '+name)
with tarfile.open(archive) as tar:
    members=tar.getmembers(); names=[m.name for m in members]
    require(len(names)==len(set(names)) and extras.issubset(names),'Duplicate or missing archive members')
    pending={}
    for member in members:
        name=Path(member.name)
        require(member.isfile() and not name.is_absolute() and '..' not in name.parts,'Unsafe tar member')
        require(member.name in extras or member.name.startswith(prefix),'Unexpected overlay path')
        path=repo/name
        require(all(not p.is_symlink() for p in (path,*path.parents)),'Symlink in target path')
        data=tar.extractfile(member).read()
        require(not path.exists() or path.read_bytes()==data,'Would replace existing bytes: '+str(path))
        pending[member.name]=data
    sources=json.loads(pending['agx-restore-p95-source-manifest.json'])
    overlay={name:value for name,value in sources.items() if name not in old}
    require(overlay and set(names)==set(overlay)|extras,'New source closure differs')
    require(all(sources.get(name)==value for name,value in old.items()),'Old source hashes changed')
    for name,expected in overlay.items(): require(sha(pending[name])==expected,'Overlay hash differs: '+name)
    for name,data in pending.items():
        path=repo/name
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream: stream.write(data)
for name,expected in sources.items(): require(sha((repo/name).read_bytes())==expected,'Installed source hash differs: '+name)
print(json.dumps({'verified_sources':len(sources),'preserved_sources':775,'new_sources':len(overlay)}),flush=True)

#!/usr/bin/env bash
set -euo pipefail
base=/home/zzxnb/paces-onboard/20261122
root="$base/runtime"
test -f "$root/deployment-ready.json"
cd "$base"
echo 'b4644980b9c31bdfa3c46521a7a45c66cef8f6ebdf3b1c20d825085026a03739  source.tar.gz' | sha256sum --check
tar --no-same-owner -xzf source.tar.gz -C "$root/repo"
source "$root/activate.sh"
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
cd "$root/repo"
"$root/native-reference/env/bin/python" -B -m experiments.onboard_three_arm.replay manifest > "$base/deployed-source-manifest.json"
"$root/native-reference/env/bin/python" -B - "$base" <<'PY'
import hashlib,json,sys
from pathlib import Path
base=Path(sys.argv[1])
expected=json.loads((base/'source_manifest.json').read_text())
actual=json.loads((base/'deployed-source-manifest.json').read_text())
assert len(actual)==742 and actual==expected
binding=json.loads((base/'pre_run_binding.json').read_text())
for name,digest in binding['files'].items():
    path=base/Path(name).name
    if name.endswith('kit/SHA256SUMS'):
        path=base/'kit-http/SHA256SUMS'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
print('Pre-registered input code, hardware addendum and kit hashes verified.')
PY
"$root/native-reference/env/bin/python" -B -m experiments.onboard_hover_replay.runtime --check "$root/worker_runtimes.json" > "$base/final-native-preflight.json"
bash "$base/run_registered.sh"

#!/bin/sh
# Recreate the upstream baseline at the revision checked by inclined_flight/run.py.
# Usage: sh third_party/prepare_hop.sh [destination] [local-upstream-checkout]
set -eu
commit=6efd35e2b468b1e4e07f1c177b15129a9d56516f
destination=${1:-upstream_hop}
source=${2:-https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial.git}
if [ -e "$destination" ]; then
    printf '%s\n' "Choose an unused destination: $destination" >&2
    exit 1
fi
case "$source" in
    https://*) ;;
    *) source=$(cd "$source" && pwd -P) ;;
esac
parent=$(dirname "$destination")
mkdir -p "$parent"
stage=$(mktemp -d "$parent/.hop-setup.XXXXXX")
trap 'rm -rf "$stage"' EXIT
git init -q "$stage"
git -C "$stage" fetch -q --update-shallow --depth=1 "$source" "$commit"
git -C "$stage" checkout -q --detach FETCH_HEAD
test "$(git -C "$stage" rev-parse HEAD)" = "$commit"
mv "$stage" "$destination"
trap - EXIT
printf '%s\n' "Upstream HOP $commit ready at $destination"

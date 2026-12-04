#!/bin/sh
# Restore the two pinned Git snapshots from plain source archives without network access.
set -eu
here=$(cd "$(dirname "$0")" && pwd -P)
destination=${1:-build/persson_ldl/osqp}
if [ -e "$destination" ]; then
    echo "Choose a new destination: $destination" >&2
    exit 1
fi
parent=$(dirname "$destination")
mkdir -p "$parent"
stage=$(mktemp -d "$parent/.recursive-ldl.XXXXXX")
trap 'rm -rf "$stage"' EXIT
tar -xzf "$here/osqp-source.tar.gz" -C "$stage"
qdldl="$stage/lin_sys/direct/qdldl/qdldl_sources"
mkdir -p "$qdldl"
tar -xzf "$here/qdldl-source.tar.gz" -C "$qdldl"

restore_revision() {
    directory=$1
    name=$2
    commit=$3
    git init -q "$directory"
    git -C "$directory" -c core.autocrlf=false -c advice.addEmbeddedRepo=false add --force --all -- .
    # The historical OSQP tree stores the Windows build helper with raw CRLF.
    if [ "$name" = osqp ]; then
        batch_blob=$(git -C "$directory" hash-object --no-filters -w docs/make.bat)
        git -C "$directory" update-index --cacheinfo 100644,"$batch_blob",docs/make.bat
    fi
    tree=$(git -C "$directory" write-tree)
    expected_tree=$(sed -n '1s/^tree //p' "$here/$name.commit")
    if [ "$tree" != "$expected_tree" ]; then
        echo "Tracked source tree differs from pinned $name revision" >&2
        exit 1
    fi
    actual_commit=$(git -C "$directory" hash-object -t commit -w --stdin < "$here/$name.commit")
    test "$commit" = "$actual_commit"
    printf '%s\n' "$commit" > "$directory/.git/shallow"
    git -C "$directory" update-ref --no-deref HEAD "$commit"
}
restore_revision "$qdldl" qdldl 7d16b70a10a152682204d745d814b6eb63dc5cd2
restore_revision "$stage" osqp 5b2f9bc612be2f923bdd34f32a002d0586820fbd
mv "$stage" "$destination"
trap - EXIT
printf '%s\n' "Verified upstream OSQP and QDLDL source at $destination"

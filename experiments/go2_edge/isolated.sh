#!/bin/sh
# Usage: sh isolated.sh ABSOLUTE_KIT ABSOLUTE_OUTPUT python_arguments...
set -eu
kit=$(realpath "$1")
out=$(realpath "$2")
shift 2
test -x "$kit/python/bin/python3"
test -d "$out"
exec /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 \
    /usr/bin/bwrap --unshare-all --die-with-parent --new-session \
    --ro-bind /usr /usr --ro-bind /lib /lib --ro-bind /etc/ld.so.cache /etc/ld.so.cache \
    --proc /proc --dev /dev --tmpfs /tmp --dir /run \
    --ro-bind "$kit" /bench --bind "$out" /out --chdir /bench \
    --setenv PYTHONPATH /bench --setenv PYTHONNOUSERSITE 1 --setenv PYTHONDONTWRITEBYTECODE 1 \
    --setenv MUJOCO_GL disable --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 \
    --setenv MKL_NUM_THREADS 1 --setenv XDG_CACHE_HOME /tmp/cache \
    -- /bench/python/bin/python3 -B "$@"

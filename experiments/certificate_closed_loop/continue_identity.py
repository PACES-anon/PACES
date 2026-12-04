"""Append the originally declared identity audit without replacing a failed launch.

The immediate source cohort must have passed the original independent replay.
This action does not admit the measured physical evidence or change its failure.
"""
import argparse
import os
from pathlib import Path
import subprocess
import traceback

from .campaign import snapshot, now, read, write, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    directory = root / 'campaigns' / args.name
    launch = read(directory / 'launch_status.json')
    validation = read(directory / 'data/validation.json')
    if launch.get('exit_code') != 1 or not validation['cohorts']['immediate']['verified']:
        raise ValueError('Require the retained failed launch and verified immediate source')
    if (directory/'identity_continuation.json').exists() or (directory/'audit').exists():
        raise FileExistsError('Do not replace continuation or identity evidence')
    addendum = read(directory/'platform_addendum.json')
    command = dict(addendum['commands'])['same_input']
    os.sched_setaffinity(0, {addendum['cpu']})
    before = snapshot(addendum['cpu'], quiet=True)
    if before['quiet_probe']['unexpected_active_processes']:
        raise RuntimeError('Allocated container is not quiet')
    write(directory/'resources_before_same_input.json', before)
    (directory/'identity_continuation_source.py').write_bytes(Path(__file__).read_bytes())
    record = dict(schema=1, started_utc=now(), command=command,
                  original_launch_sha256=sha(directory/'launch_status.json'),
                  original_validation_sha256=sha(directory/'data/validation.json'),
                  source_sha256=sha(__file__),
                  purpose='Complete unchanged same-input protocol; original physical replay failure retained')
    write(directory/'identity_continuation.json', record)
    environment = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        environment[key] = '1'
    try:
        with (directory/'same_input.log').open('w') as log:
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2],
                                    env=environment, stdout=log, stderr=subprocess.STDOUT)
        record['exit_code'] = result.returncode
    except BaseException as exc:
        record.update(exit_code=1, error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(directory/'resources_after_same_input.json', snapshot(addendum['cpu'], quiet=True))
        record['finished_utc'] = now()
        record['files'] = {name: sha(directory/name) for name in
                           ('resources_before_same_input.json', 'resources_after_same_input.json',
                            'same_input.log', 'identity_continuation_source.py')}
        write(directory/'identity_continuation.json', record)
    if record['exit_code']:
        raise RuntimeError('Identity audit failed; evidence retained')


if __name__ == '__main__':
    main()

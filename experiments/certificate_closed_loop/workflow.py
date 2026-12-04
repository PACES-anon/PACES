"""Reproduce unchanged measurements and explicitly add nonlinear replay checks.

The legacy verdict remains authoritative for its own comparison and is never
overwritten. A completed measurement with a legacy replay mismatch can proceed
only to the separate, fully checked supplementary verification route.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

from . import run, supplemental


def measure(args):
    record_path = Path(args.data).parent / 'measurement_workflow.json'
    if record_path.exists():
        raise FileExistsError('Use a fresh workflow output directory')
    caught = None
    try:
        original = run.run(SimpleNamespace(out=Path(args.data), generated=Path(args.generated)/'physical',
                           hop=Path(args.hop), runtimes=Path(args.runtimes), smoke=False))
    except RuntimeError as exc:
        if str(exc) != 'Physical integrity validation incomplete; evidence retained':
            raise
        original = run.read(Path(args.data)/'validation.json')
        if original.get('verified') is not False:
            raise
        # This checks the pre-existing measurement completion hashes and flags;
        # it cannot turn a partial or altered experiment into a completed one.
        supplemental.source_evidence(Path(args.data))
        caught = str(exc)
    record = dict(schema=1, original_validation_verified=original['verified'],
                  original_validation_sha256=run.digest(Path(args.data)/'validation.json'),
                  original_exception=caught, supplementary_requested=True,
                  source_sha256=run.digest(__file__), supplementary_complete=False)
    run.write(record_path, record)
    proof = supplemental.measure(Path(args.data), Path(args.supplemental), Path(args.hop),
                                 Path(args.generated)/'supplemental-native')
    if record['original_validation_sha256'] != run.digest(Path(args.data)/'validation.json'):
        raise ValueError('Original validation changed during supplementary replay')
    record.update(supplementary_complete=bool(proof['verified']),
                  supplementary_summary_sha256=run.digest(Path(args.supplemental)/'summary.json'))
    run.write(record_path, record)
    if not proof['verified']:
        raise RuntimeError('Supplementary verification failed; original evidence and failure retained')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'generated', 'hop', 'runtimes', 'supplemental'):
        parser.add_argument('--'+name, type=Path, required=True)
    measure(parser.parse_args())


if __name__ == '__main__':
    main()

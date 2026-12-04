"""Verify complete-output pairing in the retained engineering evidence."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ARMS=('full','reference_off','reference_on','prepared_off','prepared_on','specialized_off','specialized_on')


def verify(directory):
    directory=Path(directory)
    records={arm:[json.loads(line) for line in gzip.open(directory/arm/'observations.jsonl.gz','rt')] for arm in ARMS}
    counts={'canonical_requests':0,'full_paces_pairs':0,'prepared_specialized_reference_pairs':0,'canonical_array_byte_matches':0}
    for arm,rows in records.items():
        assert len(rows)==640
        for row,full in zip(rows,records['full'],strict=True):
            assert (row['order'],row['case'],row['cycle'])==(full['order'],full['case'],full['cycle'])
            assert row['decision_match'] and row['array_byte_match']
            assert row['decision_sha256']==row['source_decision_sha256']==full['decision_sha256']
            counts['canonical_requests']+=1;counts['canonical_array_byte_matches']+=1
            counts['full_paces_pairs']+=int(arm!='full')
        if arm.startswith(('prepared_','specialized_')):
            reference=records['reference_'+arm.split('_')[1]]
            for row,original in zip(rows,reference,strict=True):
                assert row['semantic_sha256']==original['semantic_sha256']
                counts['prepared_specialized_reference_pairs']+=1
    return counts|{'all_canonical_match_frozen_archive':True,
        'semantic_scope':'Complete records include all numerical arrays, residuals, statuses, work, guarded bounds and exclusions; timing telemetry excluded',
        'timing_scope':'Eight original development starts only; serial arm blocks; engineering evidence, not formal selection',
        'runs':{arm:hashlib.sha256((directory/arm/'summary.json').read_bytes()).hexdigest() for arm in ARMS}}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--write',action='store_true');args=parser.parse_args()
    result=verify(args.directory);target=args.directory/'verification.json'
    if args.write:target.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(target.read_text())
    print(json.dumps(result,indent=2))

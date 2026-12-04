"""Verify the published formal evidence and bind its reviewed manuscript/figures.

This reads immutable reports already independently reconstructed by report.py;
it does not rerun solvers or replace any failed numerical/performance gate.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
from . import selection

ROOT=selection.ROOT
BASE=ROOT/'experiments/algorithm_confirmation'


def check(out):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    checks={};bindings={}
    def bind(path):
        path=Path(path);bindings[str(path.relative_to(ROOT))]=selection.digest(path)
        return selection.read(path) if path.suffix=='.json' else path.read_text()
    for label,path,nested,count in [('physical',BASE/'data/registration.json',False,188),
                                     ('identity',BASE/'same_input/registration.json',True,190)]:
        reg=bind(path);sources=reg['provenance']['sources'] if nested else reg['sources']
        checks[label+'_source_count']=len(sources)==count
        checks[label+'_sources_unchanged']=all(selection.digest(ROOT/name)==digest for name,digest in sources.items())
    for label in ('data','same_input','report'):
        folder=BASE/label;completion=bind(folder/'completion.json')
        checks[label+'_artifact_hashes']=all(selection.digest(folder/name)==digest for name,digest in completion['files'].items())
        for name in completion['files']:bindings[str((folder/name).relative_to(ROOT))]=completion['files'][name]
    physical=bind(BASE/'data/physical_summary.json');proof=bind(BASE/'same_input/summary.json')
    report=bind(BASE/'report/publication_metrics.json')
    checks['physical_replay']=physical['complete_physical_validation'] is True
    checks['report_ready']=report['ready'] is True
    checks['complete_identity']=proof['verified'] and proof['pairs']==864 and proof['bitwise_matches']==864 and proof['source_replay_bitwise_matches']==864
    checks['all_identity_gates']=all(proof['verification_gates'].values())
    checks['six_p95_gains_with_intervals']=proof['previous_paces_repeat_sensitivity']['wall_p95_delta_ci_below_zero_every_pass'] is True
    for phase in ('formal','formal_retry','retained_audit'):
        folder=BASE/'resources'/phase
        checks[phase+'_restored']=bind(folder/'restore_exit_code').strip()=='0'
        if phase!='formal':
            for boundary in ('pre','post'):
                p=bind(folder/(boundary+'_verification.json'))
                checks[phase+'_'+boundary+'_verified']=p['verified'] is True and p['exclusive_verified'] is False
    for kind in ('paper','same_input'):
        path=ROOT/'presentation/supplementary'/('algorithm_confirmation_'+kind+'.provenance.json')
        proof_fig=bind(path)
        checks[kind+'_figure_verified']=proof_fig['publication_ready'] and all(selection.digest(path.parent/name)==digest for name,digest in proof_fig['artifacts'].items())
        for name,digest in proof_fig['artifacts'].items():bindings[str((path.parent/name).relative_to(ROOT))]=digest
    test=bind(BASE/'validation/tests.log');extra=bind(BASE/'validation/lifetime_review_tests.log')
    checks['tests_passed']=bool(re.search(r'Ran 203 tests .*\n\nOK\s*$',test) and re.search(r'Ran 3 tests .*\n\nOK\s*$',extra))
    paper=ROOT/'docs/manuscript.pdf';bindings[str(paper.relative_to(ROOT))]=selection.digest(paper)
    info=subprocess.check_output(['pdfinfo',str(paper)],text=True)
    checks['eight_pages']=bool(re.search(r'^Pages:\s+8\s*$',info,re.M))
    for p in [ROOT/'main.tex',ROOT/'sections/method.tex',ROOT/'sections/fixed_nmpc.tex',ROOT/'sections/end.tex']:
        bindings[str(p.relative_to(ROOT))]=selection.digest(p)
    result={'schema':1,'passed':all(checks.values()),'checks':checks,'files':bindings,
        'source_sha256':selection.digest(__file__),
        'scope':'Artifact integrity and reviewed eight-page layout; retained reverse P95 failures remain failures.',
        'visual_review':'Main figures and manuscript pages 1,4,6,7,8 checked for overlaps/cropping; no overfull boxes in build log.',
        'formal_conclusion':'Same-input tail gains and first-tick delivery established for this population; uniform closed-loop P95 improvement and fixed-SQP cost parity not established.',
        'runtime_ownership_candidate':'Separate engineering evidence, not admitted or included in formal claims.'}
    selection.write(out,result)
    if not result['passed']:raise ValueError('Publication validation failed: '+str({k:v for k,v in checks.items() if not v}))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);args=p.parse_args();r=check(args.out)
    print(json.dumps({'passed':r['passed'],'checks':len(r['checks']),'bound_files':len(r['files'])}))


if __name__=='__main__':main()

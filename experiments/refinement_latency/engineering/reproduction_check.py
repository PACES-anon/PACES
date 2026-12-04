"""Verify the published refinement-latency archive without solving or retiming.

Run from the repository root after make refinement-latency-check and the five
figure tests. Requires the retained numerical commit in local Git history.
"""
import hashlib,json,re,subprocess
from pathlib import Path
root=Path.cwd();study=root/'experiments/refinement_latency';data=study/'data';rep=data/'reproduction'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=read(data/'registration.json');m=read(data/'publication_metrics.json');freeze=read(study/'engineering/source_freeze.json')
commit=freeze['numerical_commit']
for p,h in r['sources'].items():
 assert sha(root/p)==h,p
 assert hashlib.sha256(subprocess.check_output(['git','show',commit+':'+p])).hexdigest()==h,p
old=read(root/'experiments/first_tick/data/registration.json')['sources']
assert all(r['sources'][p]==h for p,h in old.items())
assert freeze['sources']==r['sources']
assert read(rep/'publication_metrics.json')==m
assert (rep/'publication_metrics.json').read_bytes()==(data/'publication_metrics.json').read_bytes()
matched={}
for kind in ('confirmation','immediate','measured'):
 for p in sorted((data/kind/'report').iterdir()):
  if p.suffix in ('.csv','.tex'):
   q=rep/kind/'report'/p.name
   assert p.read_bytes()==q.read_bytes(),p
   matched[str(p.relative_to(data))]=sha(p)
logs={p.name:sha(p) for p in rep.glob('*.log')}
counts={p.name:[int(n) for n in re.findall(r'Ran (\d+) tests?',p.read_text())] for p in rep.glob('*.log')}
assert counts['reproduction.log']==[73] and counts['figure-tests.log']==[5]
assert '\nOK\n' in (rep/'reproduction.log').read_text()
assert '\nOK\n' in (rep/'figure-tests.log').read_text()
assert int((rep/'formal_exit_code').read_text())==0
compilation=read(rep/'compilation_audit.json')
assert compilation['recorded_numerical_build_identity_verified'] and all(compilation['verification_gates'].values())
assert compilation['script_sha256']==sha(study/'engineering/compilation_audit.py')
assert all(m['same_input']['verification_gates'].values())
layout=read(rep/'layout_check.json')
assert layout['manuscript_sha256']==sha(root/'docs/manuscript.pdf')
assert layout['figure_provenance_sha256']==sha(root/'presentation/supplementary/refinement_latency.provenance.json')
result={'schema':1,'status':'Reproduction passed; performance conclusions follow the complete recorded groups',
 'numerical_commit':commit,'numerical_sources':len(r['sources']),'prior_numerical_sources_unchanged':len(old),
 'all_registered_sources_match_commit_and_worktree':True,'source_freeze_sha256':sha(study/'engineering/source_freeze.json'),
 'tests':{'distinct_passed':78,'formal_make_check':73,'additional_figure_tests':5,'complete_formal_exit_code':int((rep/'formal_exit_code').read_text()),'counts_by_log':counts,'logs':logs,'preflight_note':'Initial 73-test run had one missing-file error; the historical configuration was copied and that unchanged test then passed. The final complete 73-test run and five additional figure tests both passed in the pinned runtime.'},
 'physical_replay':read(rep/'replay/verification.json'),
 'same_input':m['same_input']['correctness'],
 'report_regeneration':{'csv_tex_byte_matches':len(matched),'sha256':matched,'publication_metrics_byte_match':True,
 'publication_metrics_sha256':sha(data/'publication_metrics.json')},
 'formal_registration_sha256':sha(data/'registration.json'),'timing_scope':m['timing_scope'],
 'record_source_sha256':sha(Path(__file__)),
 'compilation_archive':{'audit_sha256':sha(rep/'compilation_audit.json'),
   'recorded_numerical_build_identity_verified':True,
   'historical_full_document_integrity_verified':compilation['historical_full_document_integrity_verified'],
   'historical_full_provenance_bytes_not_retained':compilation['historical_full_provenance_bytes_not_retained']},
 'publication':{'manuscript_sha256':sha(root/'docs/manuscript.pdf'),
   'figure_provenance_sha256':sha(root/'presentation/supplementary/refinement_latency.provenance.json'),
   'layout_review_record_sha256':sha(rep/'layout_check.json'),'pdf_pages':layout['pages'],'pdf_review':layout['manual_visual_review']}}
(rep/'publication_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({'sources':len(r['sources']),'csv_tex_matches':len(matched),'tests':counts}))

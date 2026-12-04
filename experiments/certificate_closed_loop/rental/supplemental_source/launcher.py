"""Additive launcher; original failed campaign evidence is never rewritten."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

root = Path('/root/gpufree-data/paces-strict-20261116')
repo = root/'repo'
sys.path.insert(0, str(repo))
from experiments.certificate_closed_loop.campaign import snapshot
from experiments.certificate_closed_loop import run
campaign = root/'campaigns/strict-closed-loop-formal'
status_path = campaign/'supplemental_continuation.json'
if status_path.exists():raise FileExistsError(status_path)
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
os.sched_setaffinity(0,{23})
original = {'launch_status.json':sha(campaign/'launch_status.json'),
            'data/validation.json':sha(campaign/'data/validation.json'),
            'data/registration.json':sha(campaign/'data/registration.json')}
sources = {name:sha(repo/'experiments/certificate_closed_loop'/name) for name in ('supplemental.py','supplemental_queue.py')}
directory = campaign/'supplemental_source'
directory.mkdir()
for name in sources:(directory/name).write_bytes((repo/'experiments/certificate_closed_loop'/name).read_bytes())
(directory/'launcher.py').write_bytes(Path(__file__).read_bytes())
sources['launcher.py']=sha(directory/'launcher.py')
spec=json.loads((root/'native-avx/worker_runtimes.json').read_text())['current']
env=os.environ.copy()|spec['env']
env['PYTHONPATH']=str(repo)+os.pathsep+env.get('PYTHONPATH','')
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):env[name]='1'
command=[spec['python'],'-B','-m','experiments.certificate_closed_loop.supplemental','measure',
         '--data',str(campaign/'data'),'--out',str(campaign/'supplemental'),
         '--hop',str(root/'hop'),'--generated',str(root/'generated/strict-closed-loop-supplemental')]
write(campaign/'resources_before_supplemental.json',snapshot(23,quiet=True))
status={'schema':1,'started_utc':now(),'command':command,'original_evidence':original,
        'supplemental_source_snapshot':sources,'numerical_sources':run.source_map(),
        'physical_host_exclusive':None,'exclusive_physical_host_verified':False,
        'scope':'Untimed supplemental numerical replay; original failed launch/legacy verdict retained'}
write(status_path,status)
try:
    with (campaign/'supplemental.log').open('w') as log:
        result=subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=False)
    status['exit_code']=result.returncode
finally:
    write(campaign/'resources_after_supplemental.json',snapshot(23,quiet=True))
    status['finished_utc']=now()
    status['original_evidence_unchanged']=all(sha(campaign/n)==v for n,v in original.items())
    status['numerical_sources_unchanged']=status['numerical_sources']==run.source_map()
    status['evidence_sha256']={n:sha(campaign/n) for n in ('resources_before_supplemental.json','resources_after_supplemental.json','supplemental.log')}
    for n in ('registration.json','summary.json','completion.json','failure.json'):
        if (campaign/'supplemental'/n).exists():status['evidence_sha256']['supplemental/'+n]=sha(campaign/'supplemental'/n)
    write(status_path,status)
print(json.dumps({k:status.get(k) for k in ('exit_code','finished_utc','original_evidence_unchanged','numerical_sources_unchanged')}))
raise SystemExit(status.get('exit_code',1))

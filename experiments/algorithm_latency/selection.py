"""Verify one pre-formal engineering choice; never select from retained results."""
import hashlib
import argparse
import gzip
import importlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
ENVIRONMENT='ALGORITHM_LATENCY_SELECTION'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def locate(path=None):
    result=Path(path or os.environ.get(ENVIRONMENT) or HERE/'engineering/selection/selection.json')
    if not result.is_absolute():result=ROOT/result
    if not result.is_file():
        raise ValueError('A sealed engineering_selection file is required before formal registration')
    return result.resolve()


def child(root,name):
    value=Path(name)
    if value.is_absolute() or '..' in value.parts:
        raise ValueError('Engineering bundle paths must be relative and contained')
    result=(root/value).resolve()
    if not result.is_relative_to(root.resolve()):raise ValueError('Engineering artifact escapes its bundle')
    return result


def reconstruct(stage,directory):
    """Replay pure summaries in scratch space; original raw/summary never written."""
    module=importlib.import_module('experiments.algorithm_latency.engineering.'+stage)
    with TemporaryDirectory(prefix='algorithm-selection-') as temporary:
        target=Path(temporary)
        for source in directory.rglob('*'):
            if not source.is_file() or source.name=='summary.json':continue
            dest=target/source.relative_to(directory);dest.parent.mkdir(parents=True,exist_ok=True)
            # Derived archives (notably diagnostics.json.gz) are rewritten by
            # summarize. A hard link would mutate the original sealed bundle.
            shutil.copyfile(source,dest)
        fresh=module.summarize(target)
    if fresh!=read(directory/'summary.json'):
        raise ValueError('Engineering '+stage+' summary differs from independent raw reconstruction')


def diagnostic_archive(directory,summary):
    descriptor=summary.get('complete_diagnostics',{})
    if descriptor.get('file')!='diagnostics.json.gz':
        raise ValueError('Complete probe diagnostics archive is missing')
    archive=directory/'diagnostics.json.gz'
    payload=gzip.decompress(archive.read_bytes())
    if (digest(archive)!=descriptor.get('sha256') or
            hashlib.sha256(payload).hexdigest()!=descriptor.get('uncompressed_sha256') or
            len(payload)!=descriptor.get('uncompressed_bytes') or
            archive.stat().st_size!=descriptor.get('compressed_bytes')):
        raise ValueError('Complete probe diagnostics changed')


def verify(path=None,*,reconstruct_raw=True):
    path=locate(path);record=read(path);bundle=path.parent
    if record.get('schema')!=1 or record.get('role')!='engineering_selection':
        raise ValueError('Only a completed pre-formal engineering selection is admissible')
    from .controller import candidates,configuration
    configs=candidates();selected=record.get('selected_candidate_id')
    if selected not in configs or configuration(record['selected_config'])!=configs[selected]:
        raise ValueError('Selected candidate/configuration is not one of the twelve registered choices')
    evidence=record.get('evidence_files',{})
    if not evidence:raise ValueError('Engineering selection needs its complete evidence bundle')
    for name,expected in evidence.items():
        if not child(bundle,name).is_file() or digest(child(bundle,name))!=expected:
            raise ValueError('Engineering evidence changed: '+name)
    summaries={};source_map={}
    for stage in ('probe','development'):
        directory=child(bundle,record[stage+'_directory'])
        registration,completion,summary=(read(directory/name) for name in
                                          ('registration.json','completion.json','summary.json'))
        mandatory={'registration.json','completion.json','summary.json'}|set(completion['files'])
        if stage=='probe':
            mandatory.add('diagnostics.json.gz')
            diagnostic_archive(directory,summary)
        if completion.get('registration_sha256')!=digest(directory/'registration.json'):
            raise ValueError(stage+' completion refers to another registration')
        if completion.get('run_completed') is not True or completion.get('sources_unchanged') is not True:
            raise ValueError(stage+' did not complete under its registered sources')
        for name in mandatory:
            artifact=child(directory,name)
            relative=str(artifact.relative_to(bundle))
            if evidence.get(relative)!=digest(artifact):
                raise ValueError('Selection omits a registered '+stage+' artifact: '+relative)
        if summary.get('registration_sha256')!=digest(directory/'registration.json'):
            raise ValueError(stage+' summary refers to another registration')
        if not summary.get('common_gates') or not all(value is True for value in summary['common_gates'].values()):
            raise ValueError(stage+' common admission gates failed')
        if selected not in summary.get('admission_candidates',[]):
            raise ValueError('Selected candidate failed '+stage+' admission')
        row=summary['candidates'][selected]
        if row.get('config')!=configs[selected]:raise ValueError(stage+' candidate configuration changed')
        gates=(('quality_gates','latency_gates') if stage=='probe' else ('quality_gates','cost_gates','latency_gates'))
        for key in gates:
            if not row.get(key) or not all(value is True for value in row[key].values()):
                raise ValueError('Selected candidate did not pass '+stage+' '+key)
        if stage=='probe' and (row.get('quality_admitted') is not True or row.get('latency_admitted') is not True):
            raise ValueError('Probe admission flags differ')
        if stage=='development' and (row.get('admitted') is not True or summary['admission_candidates'][0]!=selected or
                summary.get('selected_candidate_id')!=selected or summary.get('selected_config')!=configs[selected]):
            raise ValueError('Selection differs from the declared development ranking')
        for key in ('sources','engineering_sources'):
            for name,expected in registration.get(key,{}).items():
                if name in source_map and source_map[name]!=expected:raise ValueError('Engineering source changed between stages')
                source_map[name]=expected
        if reconstruct_raw:reconstruct(stage,directory)
        summaries[stage]={'directory':record[stage+'_directory'],
            'registration_sha256':digest(directory/'registration.json'),
            'summary_sha256':digest(directory/'summary.json'),'completion_sha256':digest(directory/'completion.json'),
            'admission_candidates':summary['admission_candidates']}
    probe_summary=read(child(bundle,record['probe_directory'])/'summary.json')
    development_directory=child(bundle,record['development_directory'])
    development_registration=read(development_directory/'registration.json')
    from .engineering.development import representatives
    eligible=representatives(probe_summary)
    if (selected not in eligible or set(development_registration['candidates'])!=set(eligible) or
            development_registration['probe_summary_sha256']!=summaries['probe']['summary_sha256'] or
            development_registration['probe_registration_sha256']!=summaries['probe']['registration_sha256']):
        raise ValueError('Development cohort or provenance differs from admitted probe-family representatives')
    if not source_map or record.get('sources')!=source_map:
        raise ValueError('Selection source map must include the complete registered engineering closure')
    for name,expected in source_map.items():
        if digest(child(ROOT,name))!=expected:raise ValueError('Selected engineering source changed: '+name)
    locator=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return {'schema':1,'role':'engineering_selection','locator':locator,'selection_sha256':digest(path),
        'selected_candidate_id':selected,'selected_config':configs[selected],
        'sources':source_map,'evidence_files':evidence,'stages':summaries,
        'formal_selection_performed':False,
        'scope':'One development-selected candidate, frozen before confirmation and retained measurements; no outcome-dependent formal reselection'}


def recheck(registered,path=None):
    actual=verify(path or os.environ.get(ENVIRONMENT) or registered['locator'],reconstruct_raw=False)
    if {k:v for k,v in actual.items() if k!='locator'}!={k:v for k,v in registered.items() if k!='locator'}:
        raise ValueError('Registered engineering selection changed')
    return actual


def seal(probe,development,out):
    """Copy a portable evidence bundle and independently verify its sole winner."""
    probe,development,out=Path(probe).resolve(),Path(development).resolve(),Path(out).resolve()
    if out.exists():raise FileExistsError('Use a fresh engineering selection bundle')
    if out.is_relative_to(probe) or out.is_relative_to(development):
        raise ValueError('Selection output must not be inside a source stage')
    selected=read(development/'summary.json').get('selected_candidate_id')
    if selected is None:raise ValueError('No development-admitted candidate; formal measurement remains disabled')
    out.mkdir(parents=True)
    for stage,directory in (('probe',probe),('development',development)):
        shutil.copytree(directory,out/stage,copy_function=shutil.copyfile)
    summary=read(out/'development/summary.json')
    source_map={}
    for stage in ('probe','development'):
        registration=read(out/stage/'registration.json')
        for key in ('sources','engineering_sources'):
            for name,expected in registration.get(key,{}).items():
                if name in source_map and source_map[name]!=expected:
                    raise ValueError('Engineering source changed between stages')
                source_map[name]=expected
    record={'schema':1,'role':'engineering_selection','selected_candidate_id':selected,
        'selected_config':summary['selected_config'],'probe_directory':'probe','development_directory':'development',
        'sources':source_map,'evidence_files':{str(path.relative_to(out)):digest(path)
            for path in sorted(out.rglob('*')) if path.is_file()},
        'selection_scope':'Sole pre-formal development winner; original eight starts only; no retained outcomes used'}
    destination=out/'selection.json'
    destination.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
    result=verify(destination,reconstruct_raw=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('seal','verify'))
    parser.add_argument('--probe',type=Path);parser.add_argument('--development',type=Path)
    parser.add_argument('--out',type=Path);parser.add_argument('--selection',type=Path)
    args=parser.parse_args()
    if args.action=='seal':
        if any(getattr(args,key) is None for key in ('probe','development','out')):
            parser.error('seal requires --probe --development --out')
        value=seal(args.probe,args.development,args.out)
    else:value=verify(args.selection)
    print(json.dumps(value,indent=2,allow_nan=False))


if __name__=='__main__':main()

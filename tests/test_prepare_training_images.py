import json
from pathlib import Path
import sys

import pytest

from swe_sandbox import prepare_training_images as mod


@pytest.fixture
def preparation(tmp_path,monkeypatch):
    rows=[dict(prompt='not copied into image',task=dict(task_id='task-'+str(i),
        docker_image='fixture/repo@sha256:'+str(i+1)*64,base_commit='a'*40,cwd='/testbed',
        docker_init_command='pip install -e .')) for i in range(3)]
    data=tmp_path/'train.jsonl';data.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    cache,catalog=tmp_path/'cache',tmp_path/'catalog.json'
    state=dict(calls=[],specs=[],fail=True,tags={},interrupt=False,
               native_error='network failed',flat_error=None,tag_error=False)
    monkeypatch.setattr(mod.signal,'signal',lambda *a:None)
    class Docker:
        qualified=True
        def __init__(self,*a,**kw):pass
        def run(self,action,image,tag):
            if state['tag_error']:raise mod.PreparationError('Docker tag failed: fixture')
            state['tags'][tag]=image
        def inspect(self,tag):return dict(Id=state['tags'][tag])
    monkeypatch.setattr(mod,'QualifiedDocker',Docker)
    monkeypatch.setattr(mod,'Docker',Docker)
    def prepare(spec,root,*,docker,stop):
        key=mod.resolve_spec(spec)['key'];state['calls'].append(spec['source_image_ref'])
        state['specs'].append(spec)
        ready=root/'ready'/(key+'.json');failed=root/'failed'/(key+'.json')
        if state['interrupt']:
            stop.set();raise RuntimeError('operator cancelled')
        if ready.exists():return dict(image_id='sha256:'+key,cache_hit=True)
        if failed.exists():raise RuntimeError('Known preparation failure')
        error = state['native_error'] if spec['source_layout']=='native' else state['flat_error']
        if spec['source_image_ref']==rows[0]['task']['docker_image'] and state['fail'] and error:
            mod.atomic_json(failed,dict(error=error))
            log=root/'logs'/key/'prepare.log';log.parent.mkdir(parents=True);log.write_text('original failure')
            mod.atomic_json(root/'specs'/(key+'.json'),spec)
            raise mod.PreparationError(error)
        mod.atomic_json(ready,dict(image_id='sha256:'+key))
        return dict(image_id='sha256:'+key,cache_hit=False)
    monkeypatch.setattr(mod,'prepare_one',prepare)
    def run(*extra):
        monkeypatch.setattr(sys,'argv',[mod.__name__,'--data',str(data),'--cache-root',str(cache),
            '--catalog',str(catalog),'--workers','1',*extra]);return mod.main()
    return state,run,cache,catalog,mod


def test_failure_continues_and_explicit_retry_keeps_successes(preparation):
    state,run,cache,catalog,mod=preparation
    with pytest.raises(RuntimeError,match='1/3'):run()
    assert len(state['calls'])==3 and not catalog.exists()
    before={p.name:p.read_bytes() for p in (cache/'ready').iterdir()}
    state['fail']=False
    with pytest.raises(RuntimeError,match='1/3'):run()
    run('--retry-failed')
    document,entries=__import__('swe_sandbox.offline_train',fromlist=['load_catalog']).load_catalog(catalog)
    assert len(entries)==3
    for name,raw in before.items():assert (cache/'ready'/name).read_bytes()==raw
    archived=list((cache/'runs').glob('*/retried/*/failed.json'))
    assert len(archived)==1 and json.loads(archived[0].read_text())['error']=='network failed'
    assert not (cache/'producer.json').exists()


def test_interrupt_does_not_publish_or_keep_producer(preparation):
    state,run,cache,catalog,_=preparation;state['interrupt']=True
    with pytest.raises(RuntimeError,match='interrupted'):run()
    assert len(state['calls'])==1 and not catalog.exists() and not (cache/'producer.json').exists()


def test_dry_run_never_calls_docker_or_creates_cache(preparation,capsys):
    state,run,cache,catalog,_=preparation
    run('--dry-run')
    result=json.loads(capsys.readouterr().out)
    assert result['environments']==3 and result['docker_called'] is False
    assert not state['calls'] and not cache.exists() and not catalog.exists()


def test_qualification_runs_in_original_prepare_container_before_commit(tmp_path,monkeypatch):
    calls=[]
    def run(self,*args,**kwargs):
        calls.append((args,kwargs.get('data')));self.last_stdout=b'qualified';self.last_stderr=b'';return b''
    monkeypatch.setattr(mod.Docker,'run',run)
    docker=mod.QualifiedDocker(dict(cwd='/testbed',post_patch_steps=['local-build']),tmp_path)
    docker.run('exec','container',data=b'<git-sanitizer>')
    docker.run('stop','container')
    assert docker.qualified and calls[-1][0]==('stop','container')
    args,script=calls[-2]
    assert args[:5]==('exec','-i','-w','/testbed','container')
    assert b'local-build' in script and b'preparation.json' in script
    assert not any(args[0]=='create' for args,_ in calls)


SOURCE_ERROR = ('Docker commit failed: CreateDiff: failed to create diff tar stream: '
    'lstat /var/lib/containerd/tmpmounts/containerd-mount123/usr/share/doc/mount/examples/filesystems: '
    'no such file or directory\n')


def test_recovered_catalog_binds_actual_flat_recipe_and_rerun_skips_native(preparation):
    state,run,cache,catalog,mod=preparation
    state['native_error']=SOURCE_ERROR
    run()
    from swe_sandbox.offline_train import load_catalog
    document,entries=load_catalog(catalog)
    flats=[e for e in entries.values() if e['spec']['source_layout']=='flatten-v1']
    assert len(flats)==1 and len(state['calls'])==4
    flat=flats[0]
    record=json.loads(next((cache/'source-layout-recoveries').glob('*.json')).read_text())
    native_key=record['requested_key']
    assert record['effective_key']==flat['key'] and native_key not in entries
    assert sum(row['key']==flat['key'] for row in document['bindings'].values())==1
    assert (cache/'failed'/(native_key+'.json')).exists()
    assert not (cache/'ready'/(native_key+'.json')).exists()
    assert (cache/'ready'/(flat['key']+'.json')).exists()
    summary=json.loads(next((cache/'runs').glob('*/summary.json')).read_text())
    recovered=[r for r in summary['results'] if r['source_layout_recovered']]
    assert len(recovered)==1 and recovered[0]['requested_key']==native_key
    before={p.name:p.read_bytes() for p in (cache/'ready').iterdir()}
    catalog_before=catalog.read_bytes()
    state['specs'].clear()
    run()
    assert len(state['calls'])==7
    assert len([s for s in state['specs'] if s['source_layout']=='flatten-v1'])==1
    assert all((cache/'ready'/name).read_bytes()==raw for name,raw in before.items())
    assert catalog.read_bytes()==catalog_before


def test_flatten_failure_preserves_catalog_and_explicit_retry_recovers(preparation):
    state,run,cache,catalog,mod=preparation
    catalog.write_text('previous production catalog')
    state['native_error']=SOURCE_ERROR
    state['flat_error']='offline qualification failed'
    with pytest.raises(RuntimeError,match='1/3'):run()
    assert len(state['calls'])==4 and len(list((cache/'failed').iterdir()))==2
    assert catalog.read_text()=='previous production catalog'
    state['flat_error']=None
    with pytest.raises(RuntimeError,match='1/3'):run()
    assert catalog.read_text()=='previous production catalog'
    run('--retry-failed')
    assert len(list((cache/'runs').glob('*/retried/*/failed.json')))==2
    assert not list((cache/'failed').iterdir())
    from swe_sandbox.offline_train import load_catalog
    assert len(load_catalog(catalog)[1])==3


def test_recovered_tag_failure_reports_actual_key_and_keeps_catalog(preparation):
    state,run,cache,catalog,mod=preparation
    state['native_error']=SOURCE_ERROR
    state['tag_error']=True
    with pytest.raises(RuntimeError,match='3/3'):run()
    summary=json.loads(next((cache/'runs').glob('*/summary.json')).read_text())
    recovered=[r for r in summary['results'] if r['source_layout_recovered']]
    assert len(recovered)==1
    assert recovered[0]['key']!=recovered[0]['requested_key']
    assert recovered[0]['source_layout']=='flatten-v1' and 'tag failed' in recovered[0]['error']
    assert not catalog.exists() and len(state['calls'])==4

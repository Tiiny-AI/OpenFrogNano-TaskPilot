"""Offline preparation continues after failures and safely retries with cached successes."""
import json
from pathlib import Path
import sys

import pytest

from swe_sandbox import prepare_verified_images as mod


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / 'data.jsonl'
    data.write_text(json.dumps({'task': {'source': 'SWE-bench_Verified'}})+'\n')
    cache, catalog = tmp_path / 'cache', tmp_path / 'catalog.json'
    entries = [dict(key=str(i)*64, tag=f'test:{i}', spec={'i': i}) for i in range(3)]
    monkeypatch.setattr(mod, 'compile_inputs', lambda *a, **kw: ({'eval': [{'spec': e['spec']} for e in entries]}, {}))
    monkeypatch.setattr(mod, 'make_catalog', lambda *a: {'environments': entries})
    monkeypatch.setattr(mod.signal, 'signal', lambda *a: None)
    state = dict(fail_prepare=False, fail_tag=False, interrupt=False, calls=[], tags={})
    def prepare(spec, root, stop):
        i = spec['i']; key = str(i)*64
        state['calls'].append(i)
        ready = root / 'ready' / (key+'.json')
        failed = root / 'failed' / (key+'.json')
        if state['interrupt']:
            stop.set()
            raise RuntimeError('cancelled by operator')
        if ready.exists():
            return dict(image_id=f'sha256:{i}', cache_hit=True)
        if failed.exists():
            raise RuntimeError('Known preparation failure')
        if i == 0 and state['fail_prepare']:
            mod.atomic_json(failed, {'error': 'download timeout'})
            log = root / 'logs' / key / 'prepare.log'
            log.parent.mkdir(parents=True); log.write_text('original failure evidence')
            mod.atomic_json(root / 'specs' / (key+'.json'), spec)
            raise RuntimeError('download timeout')
        mod.atomic_json(ready, {'image_id': f'sha256:{i}'})
        return dict(image_id=f'sha256:{i}', cache_hit=False)
    class Docker:
        def __init__(self, **kw): pass
        def run(self, action, image_id, tag):
            if tag == 'test:0' and state['fail_tag']:
                raise RuntimeError('tag failed')
            state['tags'][tag] = image_id
        def inspect(self, tag): return {'Id': state['tags'][tag]}
    monkeypatch.setattr(mod, 'prepare_one', prepare)
    monkeypatch.setattr(mod, 'Docker', Docker)
    def run(*extra):
        monkeypatch.setattr(sys, 'argv', [mod.__name__, '--data', str(data), '--cache-root', str(cache),
                                        '--recipes', str(tmp_path / 'recipes.json'), '--catalog', str(catalog), '--workers', '1', *extra])
        mod.main()
    def summaries():
        return [json.loads(p.read_text()) for p in (cache/'runs').glob('*/summary.json')]
    return state, run, cache, catalog, summaries

@pytest.mark.parametrize('failure', ['fail_prepare', 'fail_tag'])
def test_one_failure_does_not_cancel_other_environments(env, failure):
    state, run, cache, catalog, summaries = env
    state[failure] = True
    with pytest.raises(RuntimeError, match='1/3 environments failed'):
        run()
    assert state['calls'] == [0, 1, 2]
    assert set(state['tags']) == {'test:1', 'test:2'}
    assert not catalog.exists() and not (cache/'producer.json').exists()
    summary = summaries()[0]
    assert summary['succeeded'] == 2 and summary['failed'] == 1
    assert not summary['interrupted'] and not summary['catalog_published']


def test_explicit_retry_archives_evidence_and_reuses_successes(env):
    state, run, cache, catalog, summaries = env
    state['fail_prepare'] = True
    with pytest.raises(RuntimeError): run()
    state['fail_prepare'] = False
    ready_before = {p.name: p.read_bytes() for p in (cache/'ready').iterdir()}
    with pytest.raises(RuntimeError, match='1/3 environments failed'): run()
    assert (cache/'failed'/('0'*64+'.json')).exists()
    run('--retry-failed')
    assert catalog.exists() and len(state['tags']) == 3
    assert not (cache/'failed'/('0'*64+'.json')).exists()
    archives = list((cache/'runs').glob('*/retried/'+'0'*64))
    assert len(archives) == 1
    assert json.loads((archives[0]/'failed.json').read_text())['error'] == 'download timeout'
    assert (archives[0]/'logs/prepare.log').read_text() == 'original failure evidence'
    assert (archives[0]/'spec.json').exists()
    for name, data in ready_before.items(): assert (cache/'ready'/name).read_bytes() == data
    good = next(s for s in summaries() if s['catalog_published'])
    assert good['succeeded'] == 3 and good['failed'] == 0
    assert sum(r['cache_hit'] for r in good['results']) == 2
    assert not (cache/'producer.json').exists()


def test_operator_interrupt_stops_queued_work_and_releases_ownership(env):
    state, run, cache, catalog, summaries = env
    state['interrupt'] = True
    with pytest.raises(RuntimeError, match='interrupted'): run()
    assert state['calls'] == [0]
    assert not catalog.exists() and not (cache/'producer.json').exists()
    summary = summaries()[0]
    assert summary['interrupted'] and summary['succeeded'] == 0
    assert all(r['status'] == 'CANCELLED' for r in summary['results'])


def test_dry_run_does_not_touch_docker_or_publish(env, capsys):
    state, run, cache, catalog, _ = env
    run('--dry-run')
    assert json.loads(capsys.readouterr().out)['environments'] == 3
    assert not state['calls'] and not cache.exists() and not catalog.exists()

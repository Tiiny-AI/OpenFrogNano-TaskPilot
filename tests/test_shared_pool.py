"""Shared pool cache publication/reuse, without GPUs, containers or network."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from taskpilot.cli import main
from taskpilot.contracts import ContractError
from taskpilot.contracts.runtime import check_environment_index
from taskpilot.generation import shared_pool
from taskpilot.generation.environments import encoded


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'dataset'
    (root / 'selected').mkdir(parents=True)
    from swe_grader.preparation import build_initialization
    recipe = build_initialization({'install': 'pip install -e .'}, 'true')
    rows = [dict(instance_id='org__repo-' + str(i), source='SWE-rebench',
                 image_ref='registry/image@sha256:' + '1' * 64, docker_init_command=recipe,
                 official=dict(repo='org/repo', base_commit='1' * 40,
                    PASS_TO_PASS=['tests/test_old.py::test_old'], install_config=dict(install='pip install -e .'),
                    problem_statement='SECRET_ISSUE', patch='SECRET_GOLD')) for i in range(3)]
    (root / 'selected/manifest.json').write_bytes(encoded(dict(selection_status='selected', tasks=rows)))
    return root


def test_reuse_reads_no_projected_artifacts_and_does_not_rebuild(dataset, tmp_path, monkeypatch):
    cache = tmp_path / 'cache'
    ref = shared_pool.ensure_pool(dataset, cache)
    pool = Path(ref['path']).parent
    snapshot = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in pool.rglob('*.json')}
    assert len(check_environment_index(Path(ref['path']))['environments']) == 3
    assert not (pool / 'environments').exists()
    assert len(snapshot) == 2 * 3 + 3  # manifests, inventories, index/source/build
    assert 'SECRET_' not in ''.join(raw.decode() for raw, _ in snapshot.values())
    env = json.loads((pool / 'manifests/0000.json').read_text())
    assert env['provenance']['preparation_run_id'].startswith('pool-')

    def forbidden(*args, **kwargs):
        pytest.fail('reuse rebuilt or fully scanned the pool')

    monkeypatch.setattr(shared_pool, '_prepare_pool', forbidden)
    monkeypatch.setattr(shared_pool, 'check_environment_index', forbidden)
    read = Path.read_bytes

    def guarded(self):
        if self.parent.name in ('manifests', 'inventories'):
            pytest.fail('cache hit read a per-environment artifact')
        return read(self)

    with monkeypatch.context() as scoped:
        scoped.setattr(Path, 'read_bytes', guarded)
        assert shared_pool.ensure_pool(dataset, cache) == ref
    assert snapshot == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in pool.rglob('*.json')}


@pytest.mark.parametrize('change', ['data', 'projection'])
def test_data_or_projection_changes_publish_a_new_pool_without_mutating_old(dataset, tmp_path, monkeypatch, change):
    cache = tmp_path / 'cache'
    old = shared_pool.ensure_pool(dataset, cache)
    previous = Path(old['path']).read_bytes()
    if change == 'data':
        path = dataset / 'selected/manifest.json'
        value = json.loads(path.read_text())
        value['tasks'][0]['docker_init_command'] += '\necho updated setup'
        path.write_bytes(encoded(value))
    else:
        modules = shared_pool.projection_fingerprint()
        modules['taskpilot.generation.environments'] = 'a' * 64
        monkeypatch.setattr(shared_pool, 'projection_fingerprint', lambda: modules)
    new = shared_pool.ensure_pool(dataset, cache)
    assert new['path'] != old['path']
    assert Path(old['path']).read_bytes() == previous
    assert shared_pool.ensure_pool(dataset, cache) == new


def test_concurrent_preparations_publish_once(dataset, tmp_path):
    with ThreadPoolExecutor(max_workers=4) as pool:
        refs = list(pool.map(lambda _: shared_pool.ensure_pool(dataset, tmp_path / 'cache'), range(4)))
    assert all(ref == refs[0] for ref in refs)
    assert len(list((tmp_path / 'cache').glob('*/pool-build.json'))) == 1
    assert not list((tmp_path / 'cache').glob('.building-*'))


def test_failed_publication_is_not_reused(dataset, tmp_path, monkeypatch):
    cache = tmp_path / 'cache'
    check = shared_pool.check_environment_index
    monkeypatch.setattr(shared_pool, 'check_environment_index', lambda _: (_ for _ in ()).throw(ContractError('bad build')))
    with pytest.raises(ContractError, match='bad build'):
        shared_pool.ensure_pool(dataset, cache)
    assert not list(cache.glob('*/pool-build.json'))
    assert not list(cache.glob('.building-*'))
    monkeypatch.setattr(shared_pool, 'check_environment_index', check)
    assert shared_pool.ensure_pool(dataset, cache)['path']


def test_changed_published_index_fails_instead_of_overwriting(dataset, tmp_path):
    ref = shared_pool.ensure_pool(dataset, tmp_path / 'cache')
    path = Path(ref['path'])
    path.write_bytes(path.read_bytes() + b'\n')
    with pytest.raises(ContractError, match='index changed'):
        shared_pool.ensure_pool(dataset, tmp_path / 'cache')


def test_cli_returns_a_reusable_run_input_ref(dataset, tmp_path, capsys):
    args = ['prepare-shared-generation-pool', str(dataset), str(tmp_path / 'cache')]
    assert main(args) == 0
    ref = json.loads(capsys.readouterr().out)
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == ref

def test_pool_requires_current_swe_rebench_recipe(dataset, tmp_path):
    manifest = dataset / 'selected/manifest.json'
    value = json.loads(manifest.read_bytes())
    value['tasks'][0]['docker_init_command'] = 'true'
    manifest.write_bytes(encoded(value))
    ref = shared_pool.ensure_pool(dataset, tmp_path / 'cache')
    source = json.loads((Path(ref['path']).parent/'pool-source.json').read_bytes())
    failed = source['sampling_records'][0]
    assert failed['environment_ref'] is None
    assert 'prepared environment recipe' in failed['preparation_error']

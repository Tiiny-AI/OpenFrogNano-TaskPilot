"""Source snapshots are shared without content hashing or mutable run pointers."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from taskpilot.cli import main
from taskpilot.contracts import ContractError
from taskpilot.shared_source import adopt_sources, bind_sources, prepare_sources


@pytest.fixture
def origins(tmp_path):
    result = {}
    for name in ('taskpilot', 'vllm'):
        path = tmp_path / 'origins' / name
        path.mkdir(parents=True)
        (path / '__init__.py').write_text('VERSION = 1\n')
        result[name] = str(path)
    (Path(result['vllm']) / '_C.so').write_bytes(b'native library\0' * 20)
    return result


def test_publish_and_reuse_without_file_hashing_or_copying(origins, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('program snapshot attempted per-file content hashing')
    monkeypatch.setattr(hashlib, 'sha256', forbidden)
    cache = tmp_path / 'cache'
    ref = prepare_sources(origins, cache)
    metadata = json.loads((Path(ref['path']) / 'source-build.json').read_text())
    assert metadata['per_file_hashes'] is False
    assert 'source_files' not in metadata
    import taskpilot.shared_source as module
    original = module._rsync
    def no_copy(*args, **kwargs):
        assert kwargs.get('compare'), 'reuse tried to copy source files'
        return original(*args, **kwargs)
    monkeypatch.setattr(module, '_rsync', no_copy)
    assert prepare_sources(origins, cache) == ref
    assert len(list(cache.glob('*/source-build.json'))) == 1
    assert not list(cache.rglob('frozen-files.json'))


def test_changed_component_only_is_copied_and_old_run_remains_pinned(origins, tmp_path):
    cache = tmp_path / 'cache'
    old = prepare_sources(origins, cache)
    bind_sources(tmp_path / 'run-one', old)
    (Path(origins['taskpilot']) / '__init__.py').write_text('VERSION = 200\n')
    new = prepare_sources(origins, cache)
    assert new != old
    assert (Path(new['path']) / 'taskpilot/__init__.py').read_text() == 'VERSION = 200\n'
    assert (tmp_path / 'run-one/source/taskpilot/__init__.py').read_text() == 'VERSION = 1\n'
    assert (Path(new['path']) / 'vllm').is_symlink()
    assert (Path(new['path']) / 'vllm').resolve() == (Path(old['path']) / 'vllm').resolve()
    assert prepare_sources(origins, cache) == new


def test_add_delete_and_rename_are_detected(origins, tmp_path):
    cache = tmp_path / 'cache'
    first = prepare_sources(origins, cache)
    file = Path(origins['taskpilot']) / 'added.py'
    file.write_text('added')
    second = prepare_sources(origins, cache)
    assert second != first
    file.rename(file.with_name('renamed.py'))
    third = prepare_sources(origins, cache)
    assert third != second
    assert not (Path(third['path']) / 'taskpilot/added.py').exists()
    file.with_name('renamed.py').unlink()
    assert prepare_sources(origins, cache) != third


def test_ignored_cache_and_credentials_are_never_copied(origins, tmp_path):
    root = Path(origins['taskpilot'])
    (root / '__pycache__').mkdir()
    (root / '__pycache__/old.pyc').write_bytes(b'cache')
    (root / '.env').write_text('SECRET=private')
    (root / 'auth.json').write_text('{}')
    ref = prepare_sources(origins, tmp_path / 'cache')
    assert not (Path(ref['path']) / 'taskpilot/.env').exists()
    assert not (Path(ref['path']) / 'taskpilot/auth.json').exists()
    assert not (Path(ref['path']) / 'taskpilot/__pycache__').exists()


def test_adoption_moves_existing_snapshot_without_copy_or_hash(origins, tmp_path, monkeypatch):
    physical = tmp_path / 'run/source'
    shutil.copytree(Path(origins['taskpilot']).parent, physical)
    before = (physical / 'vllm/_C.so').stat().st_ino
    import taskpilot.shared_source as module
    monkeypatch.setattr(module, '_rsync', lambda *a, **k: pytest.fail('adoption copied source'))
    ref = adopt_sources(physical, tmp_path / 'cache', origins)
    bind_sources(physical.parent, ref)
    assert physical.is_symlink()
    assert (physical / 'vllm/_C.so').stat().st_ino == before
    assert (physical / 'vllm/_C.so').read_bytes().startswith(b'native library')


def test_concurrent_preparations_publish_once(origins, tmp_path):
    with ThreadPoolExecutor(max_workers=3) as pool:
        refs = list(pool.map(lambda _: prepare_sources(origins, tmp_path / 'cache'), range(3)))
    assert refs[0] == refs[1] == refs[2]
    assert len(list((tmp_path / 'cache').glob('*/source-build.json'))) == 1


def test_published_component_origins_reuse_without_even_walking_metadata(origins, tmp_path, monkeypatch):
    cache = tmp_path / 'cache'
    ref = prepare_sources(origins, cache)
    fixed = {name: str(Path(ref['path']) / name) for name in origins}
    import taskpilot.shared_source as module
    monkeypatch.setattr(module, '_rsync', lambda *a, **k: pytest.fail('fixed source should not be scanned'))
    assert prepare_sources(fixed, cache) == ref


def test_binding_is_idempotent_but_never_overwrites_an_existing_source(origins, tmp_path):
    ref = prepare_sources(origins, tmp_path / 'cache')
    run = tmp_path / 'run'
    assert bind_sources(run, ref) == bind_sources(run, ref)
    (Path(origins['taskpilot']) / 'new.py').write_text('new')
    new = prepare_sources(origins, tmp_path / 'cache')
    with pytest.raises(ContractError, match='different source'):
        bind_sources(run, new)
    physical = tmp_path / 'physical'
    (physical / 'source').mkdir(parents=True)
    with pytest.raises(ContractError, match='refusing to overwrite'):
        bind_sources(physical, ref)


def test_cli_returns_and_pins_shared_source(origins, tmp_path, capsys):
    mapping = tmp_path / 'origins.json'
    mapping.write_text(json.dumps(origins))
    args = ['prepare-shared-source', str(mapping), str(tmp_path / 'cache'), '--run-root', str(tmp_path / 'run')]
    assert main(args) == 0
    ref = json.loads(capsys.readouterr().out)
    assert json.loads((tmp_path / 'run/source-ref.json').read_text()) == ref
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == ref

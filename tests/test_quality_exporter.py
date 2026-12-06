"""Pure local Git review collector checks; no service, model, Docker or Ray."""

import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from swe_grader.preparation import PROGRAM
from taskpilot.adapters.teacher_hermes import export_request
from taskpilot.generation import quality_exporter
from test_generation import simulate_pre39_pathlib


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo)


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    repo, inputs, output = (tmp_path / name for name in ('repo', 'inputs', 'output'))
    repo.mkdir(); inputs.mkdir(); output.mkdir()
    (repo / 'source.py').write_text('value = 1\n')
    git(repo, 'init', '-q'); git(repo, 'add', 'source.py')
    git(repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'base')
    (inputs / 'parent').mkdir()
    (inputs / 'parent/task.json').write_text('{"task_id":"fixture"}\n')
    (inputs / 'original-statement.md').write_text('Return one.\n')
    manifest = {'snapshot_version': 1, 'files': {
        path.relative_to(inputs).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in inputs.rglob('*') if path.is_file()}}
    (inputs / 'input-manifest.json').write_text(json.dumps(manifest))
    (output / 'review.json').write_text('{"verdict":"clean"}\n')
    journal = tmp_path / 'preparation.json'
    monkeypatch.setattr(quality_exporter, 'PREPARATION_JOURNAL', journal)
    parameters = dict(cwd=str(repo), base_commit=git(repo, 'rev-parse', 'HEAD').decode().strip(),
        artifact_directory=str(output), input_directory=str(inputs),
        input_manifest_sha256=hashlib.sha256((inputs / 'input-manifest.json').read_bytes()).hexdigest())
    from taskpilot.generation import next_protocol
    from taskpilot.generation.data_pipeline import submission_spec
    cid = 'C' + 'a'*12 + '-001'
    parameters.update(artifact_submission=submission_spec('quality', {'current_statement_ids':[cid]},
        input_manifest_sha256=parameters['input_manifest_sha256']), next_protocol_source=Path(next_protocol.__file__).read_text())
    (output/'review.json').write_text(json.dumps(dict(verdict='clean', requirements=[dict(statement_id=cid,
        explanation='Fixture requirement.')], findings=[])))
    return dict(repo=repo, inputs=inputs, output=output, journal=journal, parameters=parameters)


def prepared(review):
    """Run the exact trusted preparation journal producer, not a hand-written mock."""
    x = review
    subprocess.check_call([sys.executable, '-c', PROGRAM, 'begin', str(x['journal']), 'fixture-recipe'], cwd=x['repo'])
    (x['repo'] / 'generated').mkdir()
    generated = x['repo'] / 'generated/version file.py'
    generated.write_bytes(b'version = "fixture"\n')
    subprocess.check_call([sys.executable, '-c', PROGRAM, 'finish', str(x['journal'])], cwd=x['repo'])
    return generated


def test_clean_review_exports_only_sha_bound_text_and_preserves_repository(review):
    x = review
    index = (x['repo'] / '.git/index').read_bytes()
    source = (x['repo'] / 'source.py').read_bytes()
    result = quality_exporter.collect(x['parameters'])
    assert result['status'] == 'exported'
    assert result['input_access'] == dict(readonly_mount=False, verified_files=2)
    assert {item['name'] for item in result['files']} == {'review.json'}
    for item in result['files']:
        raw = base64.b64decode(item['content_b64'], validate=True)
        assert json.loads(raw)['verdict'] == 'clean'
        assert hashlib.sha256(raw).hexdigest() == item['sha256']
    assert (x['repo'] / '.git/index').read_bytes() == index
    assert (x['repo'] / 'source.py').read_bytes() == source


def test_verified_preparation_generated_untracked_does_not_false_reject(review):
    generated = prepared(review)
    x = review
    assert git(x['repo'], 'status', '--porcelain').strip()
    before = {path: path.read_bytes() for path in (generated, x['journal'], x['repo'] / '.git/index')}
    assert quality_exporter.collect(x['parameters'])['status'] == 'exported'
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize('fault', ['content', 'mode', 'delete', 'symlink', 'ancestor_symlink', 'extra_untracked', 'stage_generated'])
def test_preparation_exclusions_do_not_allow_changes(review, fault):
    x = review
    generated = prepared(x)
    if fault == 'content': generated.write_text('version = "tampered"\n')
    elif fault == 'mode': generated.chmod(0o755)
    elif fault == 'delete': generated.unlink()
    elif fault == 'symlink':
        generated.unlink(); generated.symlink_to(x['repo'] / 'source.py')
    elif fault == 'ancestor_symlink':
        directory = generated.parent
        directory.rename(directory.with_name('real-generated'))
        directory.symlink_to(directory.with_name('real-generated'), target_is_directory=True)
    elif fault == 'extra_untracked': (x['repo'] / 'extra.py').write_text('unexpected = True\n')
    else: git(x['repo'], 'add', 'generated/version file.py')
    with pytest.raises(ValueError):
        quality_exporter.collect(x['parameters'])


@pytest.mark.parametrize('fault', ['started', 'source_modified', 'head', 'before_head', 'tracked_hash', 'staged_hash',
    'after_inventory', 'malformed_inventory', 'missing_before', 'duplicate_key', 'journal_symlink', 'traversal'])
def test_journal_must_be_completed_consistent_and_regular(review, fault):
    x = review
    prepared(x)
    journal = json.loads(x['journal'].read_bytes())
    if fault in {'started', 'source_modified'}: journal['status'] = fault
    elif fault == 'head': journal['after']['head'] = 'f' * 40
    elif fault == 'before_head': journal['before']['head'] = 'f' * 40
    elif fault == 'tracked_hash': journal['after']['tracked'] = 'f' * 64
    elif fault == 'staged_hash': journal['before']['staged'] = 'f' * 64
    elif fault == 'after_inventory': journal['after']['untracked'] = {}
    elif fault == 'malformed_inventory': journal['generated_untracked'] = []
    elif fault == 'missing_before': journal.pop('before')
    elif fault == 'duplicate_key':
        x['journal'].write_text('{"status":"started","status":"complete"}')
    elif fault == 'journal_symlink':
        original = x['journal'].with_name('real-journal.json')
        x['journal'].rename(original); x['journal'].symlink_to(original)
    else:
        expected = next(iter(journal['generated_untracked'].values()))
        journal['generated_untracked']['../outside.py'] = expected
    if fault not in {'duplicate_key', 'journal_symlink'}:
        x['journal'].write_text(json.dumps(journal))
    with pytest.raises(ValueError):
        quality_exporter.collect(x['parameters'])


@pytest.mark.parametrize('fault', ['tracked', 'staged', 'deleted', 'renamed', 'new_commit', 'assume_unchanged', 'skip_worktree'])
def test_clean_checkout_cannot_be_weakened_by_preparation_journal(review, fault):
    x = review
    prepared(x)
    if fault in {'tracked', 'staged', 'assume_unchanged', 'skip_worktree'}:
        if fault in {'assume_unchanged', 'skip_worktree'}:
            git(x['repo'], 'update-index', '--' + fault.replace('_', '-'), 'source.py')
        (x['repo'] / 'source.py').write_text('value = 999\n')
        if fault == 'staged': git(x['repo'], 'add', 'source.py')
    elif fault == 'deleted': (x['repo'] / 'source.py').unlink()
    elif fault == 'renamed': git(x['repo'], 'mv', 'source.py', 'renamed.py')
    else:
        git(x['repo'], '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '--allow-empty', '-qm', 'changed head')
    with pytest.raises(ValueError, match='modified repository|HEAD changed'):
        quality_exporter.collect(x['parameters'])


@pytest.mark.parametrize('which', ['cwd', 'input_directory', 'artifact_directory'])
@pytest.mark.parametrize('ancestor', [False, True])
def test_symlink_roots_and_ancestors_are_rejected(review, tmp_path, which, ancestor):
    x = review
    actual = Path(x['parameters'][which])
    alias = tmp_path / 'alias'
    if ancestor:
        alias.symlink_to(actual.parent, target_is_directory=True)
        selected = alias / actual.name
    else:
        alias.symlink_to(actual, target_is_directory=True)
        selected = alias
    with pytest.raises(ValueError, match='Symlink'):
        quality_exporter.collect(dict(x['parameters'], **{which: str(selected)}))


@pytest.mark.parametrize('fault', ['digest', 'manifest', 'added', 'removed', 'dangling_symlink', 'fifo'])
def test_snapshot_inventory_digest_and_regular_files(review, fault):
    x = review
    if fault == 'digest': (x['inputs'] / 'original-statement.md').write_text('changed')
    elif fault == 'manifest':
        path = x['inputs'] / 'input-manifest.json'; path.write_bytes(path.read_bytes() + b' ')
    elif fault == 'added': (x['inputs'] / 'extra.json').write_text('{}')
    elif fault == 'removed': (x['inputs'] / 'original-statement.md').unlink()
    elif fault == 'dangling_symlink': (x['inputs'] / 'dangling').symlink_to('/missing-quality-test-fixture')
    else: os.mkfifo(x['inputs'] / 'pipe')
    with pytest.raises(ValueError):
        quality_exporter.collect(x['parameters'])


@pytest.mark.parametrize('fault', ['extra', 'directory', 'symlink', 'empty', 'nul', 'binary'])
def test_output_whitelist_and_nonempty_regular_text(review, fault):
    x = review
    if fault == 'extra': (x['output'] / 'notes.md').write_text('no')
    elif fault == 'directory': (x['output'] / 'counterexample.py').mkdir()
    elif fault == 'symlink': (x['output'] / 'counterexample.py').symlink_to(x['output'] / 'review.json')
    elif fault == 'empty': (x['output'] / 'review.json').write_bytes(b' \n')
    elif fault == 'nul': (x['output'] / 'review.json').write_bytes(b'{}\x00')
    else: (x['output'] / 'counterexample.py').write_bytes(b'\xff\xfe')
    with pytest.raises((ValueError, UnicodeError)):
        quality_exporter.collect(x['parameters'])


def test_actual_readonly_mount_required_and_unescaped_mountpoint_supported(review, monkeypatch):
    x = review
    params = dict(x['parameters'], require_readonly_mount=True)
    with pytest.raises(ValueError, match='actual read-only mount'):
        quality_exporter.collect(params)
    # Mountinfo escapes whitespace in paths; do not accidentally reject a real
    # read-only bind mount just because its host/container pathname has spaces.
    spaced = x['inputs'].with_name('input directory')
    x['inputs'].rename(spaced)
    params['input_directory'] = str(spaced)
    original = Path.read_text
    def read_text(path, *args, **kwargs):
        if str(path) == '/proc/self/mountinfo':
            return '1 2 0:1 / %s ro,relatime - ext4 /dev/fixture rw\n' % str(spaced).replace(' ', r'\040')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read_text)
    assert quality_exporter.collect(params)['input_access']['readonly_mount'] is True


def test_standalone_export_request_needs_no_repository_imports(review):
    request = export_request(review['parameters'], source_path=quality_exporter.__file__)
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
        cwd=review['repo'], env={**os.environ, 'PYTHONPATH': '', 'RAY_ENABLE_AUTO_CONNECT': '0'},
        capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)['status'] == 'exported'
    assert max(len(argument) for argument in shlex.split(request['command'])) < 4096


def test_standalone_source_accepts_real_preparation_journal_without_imports(review):
    prepared(review)
    # The production constant stays fixed. Override only the private fixture's
    # journal location inside the isolated embedded namespace, never /tmp state.
    code = ("import json,sys; p=json.load(sys.stdin); ns={'__name__':'embedded'}; "
            "exec(compile(p['source'],'<standalone-review>','exec'),ns); "
            "ns['PREPARATION_JOURNAL']=ns['Path'](p['journal']); "
            "print(json.dumps(ns['collect'](p['parameters'])))")
    data = dict(source=Path(quality_exporter.__file__).read_text(), journal=str(review['journal']),
                parameters=review['parameters'])
    process = subprocess.run([sys.executable, '-c', code], input=json.dumps(data).encode(),
        cwd=review['repo'], env={**os.environ, 'PYTHONPATH': '', 'RAY_ENABLE_AUTO_CONNECT': '0'},
        capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)['status'] == 'exported'


@pytest.mark.parametrize('value', [[], None, 'invalid', 1])
def test_nonobject_journal_is_invalid_not_an_infrastructure_error(review, value):
    review['journal'].write_text(json.dumps(value))
    with pytest.raises(ValueError, match='Invalid environment preparation journal'):
        quality_exporter.collect(review['parameters'])


@pytest.mark.parametrize('left,right', [('cwd', 'input_directory'), ('cwd', 'artifact_directory'),
                                      ('input_directory', 'artifact_directory')])
@pytest.mark.parametrize('nested', [False, True])
def test_review_directory_roots_cannot_overlap(review, left, right, nested):
    parameters = dict(review['parameters'])
    root = Path(parameters[left])
    if nested:
        root = root / 'nested'
        root.mkdir()
    parameters[right] = str(root)
    with pytest.raises(ValueError, match='must be separate'):
        quality_exporter.collect(parameters)


@pytest.mark.parametrize('mount', ['rw', 'ancestor_ro'])
def test_readonly_claim_requires_exact_readonly_input_mount(review, monkeypatch, mount):
    params = dict(review['parameters'], require_readonly_mount=True)
    original = Path.read_text
    def read_text(path, *args, **kwargs):
        if str(path) == '/proc/self/mountinfo':
            target = review['inputs'].parent if mount == 'ancestor_ro' else review['inputs']
            mode = 'ro' if mount == 'ancestor_ro' else 'rw'
            return '1 2 0:1 / %s %s - ext4 /dev/fixture rw\n' % (target, mode)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', read_text)
    with pytest.raises(ValueError, match='actual read-only mount'):
        quality_exporter.collect(params)


def test_pre39_pathlib_compatibility(review, monkeypatch):
    prepared(review)
    with monkeypatch.context() as patch:
        simulate_pre39_pathlib(patch)
        assert quality_exporter.collect(review['parameters'])['status'] == 'exported'

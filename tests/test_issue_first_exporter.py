"""Real local Git role collectors; never execute candidate code or use services."""

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from taskpilot.adapters.teacher_hermes import export_request
from taskpilot.generation import exporter, next_protocol as wire
from submission_fixtures import invoke, spec, unpack

pytestmark = pytest.mark.usefixtures('offline_only')


STATEMENT = '  Expose value two.\r\nPreserve Unicode é and the observation 🔎.\n'
TEST = 'tests/test_taskpilot_new.py'


def git(repo, *args):
    return subprocess.check_output(['git', *args], cwd=repo)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    repo, output, inputs = (tmp_path / name for name in ('repo', 'output', 'inputs'))
    for path in (repo / 'lib', repo / 'tests', output, inputs):
        path.mkdir(parents=True)
    (repo / 'lib/code.py').write_text('value = 1\n')
    (repo / 'tests/test_existing.py').write_text('def test_old():\n    assert True\n')
    (repo / 'pyproject.toml').write_text('[project]\nname = "fixture"\n')
    git(repo, 'init', '-q')
    git(repo, 'add', '.')
    git(repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'base')
    base = git(repo, 'rev-parse', 'HEAD').decode().strip()
    monkeypatch.setattr(exporter, 'PREPARATION_JOURNAL', tmp_path / 'preparation.json')
    parameters = dict(cwd=str(repo), artifact_directory=str(output), base_commit=base,
        input_directory=str(inputs), allowed_implementation_roots=['lib'],
        allowed_new_hidden_test_pattern='test_taskpilot_*.py', existing_test_ids=['tests/test_existing.py::test_old'],
        allowed_categories=['feature_request'])
    return dict(repo=repo, output=output, inputs=inputs, parameters=parameters,
                journal=tmp_path / 'preparation.json')


def prepare(x, role, decision='accept'):
    parameters = x['parameters']
    context = dict(allowed_categories=parameters['allowed_categories'], existing_test_ids=parameters['existing_test_ids'])
    if role != 'issue':
        context.update(problem_statement=STATEMENT, statement_sha256=hashlib.sha256(STATEMENT.encode()).hexdigest())
        (x['inputs'] / 'problem_statement.md').write_bytes(STATEMENT.encode())
    context['binding'] = dict(task_id='one', revision=1, base_commit=parameters['base_commit'])
    (x['inputs'] / 'base.json').write_text('{}')
    manifest = dict(files={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in x['inputs'].iterdir()})
    raw = wire.encoded(manifest)
    (x['inputs'] / 'input-manifest.json').write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    parameters.update(artifact_submission=spec(role, context, digest), input_manifest_sha256=digest,
                      next_protocol_source=Path(wire.__file__).read_text())
    if role == 'issue':
        value = dict(category='feature_request', rationale='Public behavior mismatch.')
        (x['output'] / 'problem_statement.md').write_bytes(STATEMENT.encode())
    elif role == 'tests':
        accepted = decision == 'accept'
        value = dict(hidden_test_files=[TEST] if accepted else [], requirements_coverage=[dict(
            requirement='Expose two.', tests=[TEST + '::test_new'])] if accepted else [],
            issue_assessment=dict(decision=decision, reason='Public requirements are sufficient.',
                quotes=['Expose value two.'] if decision == 'solution_disclosure' else []))
        if accepted:
            (x['repo'] / TEST).write_text('def test_new():\n    assert True\n')
    else:
        value = dict(implementation_files=['lib/code.py'], repair_explanation='A private implementation note.')
        (x['repo'] / 'lib/code.py').write_text('value = 2\n')
    (x['output'] / (role + '.json')).write_bytes(wire.encoded(value))
    return parameters


def document(x, role, **changes):
    path = x['output'] / (role + '.json')
    value = json.loads(path.read_bytes())
    value.update(changes)
    path.write_bytes(wire.encoded(value))


@pytest.mark.parametrize('case', ['valid', 'changed', 'untrusted'])
def test_independent_witness_exception_is_host_owned_and_byte_exact(workspace, case):
    x = workspace;parameters = prepare(x, 'tests')
    parameters['allowed_new_hidden_test_pattern'] = 'test_private_*.py'
    if case != 'untrusted':
        parameters['artifact_submission']['context'].update(counterexample_file=TEST,
            counterexample_sha256=hashlib.sha256((x['repo']/TEST).read_bytes()).hexdigest())
    if case == 'changed':(x['repo']/TEST).write_text('def test_changed():\n    assert False\n')
    if case == 'valid':
        assert 'hidden-tests.patch' in unpack(exporter.collect(parameters))
    else:
        with pytest.raises(ValueError, match='counterexample bytes changed|filename does not match'):
            exporter.collect(parameters)


def test_repair_witness_cannot_be_omitted_from_declarations(workspace):
    x = workspace;parameters = prepare(x, 'tests')
    parameters['artifact_submission']['context'].update(counterexample_file='tests/test_taskpilot_quality_required.py',
        counterexample_sha256='a'*64)
    with pytest.raises(ValueError, match='must append'):
        exporter.collect(parameters)


@pytest.mark.parametrize('role', ['issue', 'tests', 'gold'])
def test_real_git_collector_preserves_statement_and_only_generates_owned_patch(workspace, role):
    x = workspace
    parameters = prepare(x, role)
    index = (x['repo'] / '.git/index').read_bytes()
    result = exporter.collect(parameters)
    files = unpack(result)
    assert wire.validate_export(result, parameters['artifact_submission'])['accepted'] is True
    assert json.loads(files[role + '.json'])['schema_version'] == 1
    assert (x['repo'] / '.git/index').read_bytes() == index
    expected = {'issue': {'issue.json', 'problem_statement.md'}, 'tests': {'tests.json', 'hidden-tests.patch'},
                'gold': {'gold.json', 'implementation.patch'}}[role]
    assert set(files) == expected
    if role == 'issue':
        assert files['problem_statement.md'] == STATEMENT.encode()
    else:
        patch = files['hidden-tests.patch' if role == 'tests' else 'implementation.patch']
        assert b'diff --git' in patch
        assert (b'lib/code.py' in patch) == (role == 'gold')
        assert (TEST.encode() in patch) == (role == 'tests')


@pytest.mark.parametrize('role', ['issue', 'tests', 'gold'])
def test_embedded_collector_equals_host_and_never_imports_repository_code(workspace, role):
    x = workspace
    parameters = prepare(x, role)
    request = export_request(parameters)
    assert request['command'].startswith('python3 -I -c ')
    # Execute from a separate hostile cwd, not from the artifact directory.
    hostile = x['repo'].parent / 'hostile'
    hostile.mkdir()
    (hostile / 'json.py').write_text('raise RuntimeError("untrusted import")')
    result = invoke(request, hostile)
    assert result['status'] == 'exported', result
    assert wire.validate_export(result, parameters['artifact_submission'])['accepted'] is True
    assert unpack(result) == unpack(exporter.collect(parameters))


@pytest.mark.parametrize('decision', ['solution_disclosure', 'underspecified', 'uncertain'])
def test_rejecting_tests_never_diffs_empty_path_list(workspace, monkeypatch, decision):
    x = workspace
    parameters = prepare(x, 'tests', decision)
    def denied(*args, **kwargs):
        pytest.fail('Empty role paths must never invoke patch generation')
    monkeypatch.setattr(exporter, 'native_patch', denied)
    assert set(unpack(exporter.collect(parameters))) == {'tests.json'}
    (x['repo'] / 'lib/code.py').write_text('tampered = True\n')
    with pytest.raises(ValueError) as caught:
        exporter.collect(parameters)
    assert not caught.value.recoverable


@pytest.mark.parametrize('role', ['tests', 'gold'])
def test_model_patch_bytes_are_never_used(workspace, role):
    x = workspace
    parameters = prepare(x, role)
    name = 'hidden-tests.patch' if role == 'tests' else 'implementation.patch'
    (x['output'] / name).write_bytes(b'model fabricated patch\xff')
    files = unpack(exporter.collect(parameters))
    assert files[name].startswith(b'diff --git')
    assert b'fabricated' not in files[name]


@pytest.mark.parametrize('fault', ['extra', 'changed', 'manifest', 'symlink', 'readonly', 'statement', 'statement_sha', 'binding'])
def test_snapshot_and_binding_tampering_is_fatal(workspace, fault):
    x = workspace
    parameters = prepare(x, 'gold')
    if fault == 'extra': (x['inputs'] / 'extra').write_text('hidden leak')
    elif fault == 'changed': (x['inputs'] / 'base.json').write_text('changed')
    elif fault == 'manifest': parameters['input_manifest_sha256'] = 'b' * 64
    elif fault == 'symlink':
        (x['inputs'] / 'base.json').unlink()
        (x['inputs'] / 'base.json').symlink_to(x['repo'] / 'lib/code.py')
    elif fault == 'readonly': parameters['require_readonly_mount'] = True
    elif fault == 'statement': parameters['artifact_submission']['context']['problem_statement'] = 'different issue'
    elif fault == 'statement_sha': parameters['artifact_submission']['context']['statement_sha256'] = 'b' * 64
    elif fault == 'binding': parameters['artifact_submission']['context']['binding']['base_commit'] = 'b' * 40
    with pytest.raises(ValueError) as caught:
        exporter.collect(parameters)
    assert caught.value.code == 'integrity_error' and not caught.value.recoverable


@pytest.mark.parametrize('role', ['issue', 'tests', 'gold'])
@pytest.mark.parametrize('fault', ['undeclared', 'head', 'skip_worktree'])
def test_workspace_identity_and_exact_changes_are_fatal(workspace, role, fault):
    x = workspace
    parameters = prepare(x, role)
    if fault == 'undeclared': (x['repo'] / 'lib/private.py').write_text('secret = True\n')
    elif fault == 'head':
        git(x['repo'], '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '--allow-empty', '-qm', 'tamper')
    else: git(x['repo'], 'update-index', '--skip-worktree', 'lib/code.py')
    with pytest.raises(ValueError) as caught:
        exporter.collect(parameters)
    assert not caught.value.recoverable


@pytest.mark.parametrize('path', ['tests/test_existing.py', 'pyproject.toml', 'lib/test_other.py', 'lib/test_taskpilot_secret.py'])
def test_gold_cannot_edit_tests_config_or_trusted_hidden_pattern(workspace, path):
    x = workspace
    parameters = prepare(x, 'gold')
    (x['repo'] / 'lib/code.py').write_text('value = 1\n')
    (x['repo'] / path).write_text('changed = True\n')
    document(x, 'gold', implementation_files=[path])
    with pytest.raises(ValueError, match='protected'):
        exporter.collect(parameters)


@pytest.mark.parametrize('path', ['lib/code.py', 'tests/test_existing.py'])
def test_tests_cannot_edit_implementation_or_existing_tests(workspace, path):
    x = workspace
    parameters = prepare(x, 'tests')
    (x['repo'] / TEST).unlink()
    (x['repo'] / path).parent.mkdir(parents=True, exist_ok=True)
    (x['repo'] / path).write_text('changed = True\n')
    document(x, 'tests', hidden_test_files=[path], requirements_coverage=[dict(requirement='Return two.', tests=[path + '::test_new'])])
    with pytest.raises(ValueError):
        exporter.collect(parameters)


def test_new_hidden_files_can_use_native_nested_project_layout(workspace):
    x = workspace
    parameters = prepare(x, 'tests')
    path = 'lib/tests/new_cases/test_taskpilot_nested.py'
    (x['repo'] / TEST).unlink()
    (x['repo'] / path).parent.mkdir(parents=True)
    (x['repo'] / path).write_text('def test_new():\n    assert True\n')
    document(x, 'tests', hidden_test_files=[path], requirements_coverage=[dict(
        requirement='Expose two.', tests=[path + '::test_new'])])
    patch = unpack(exporter.collect(parameters))['hidden-tests.patch']
    assert path.encode() in patch


def test_custom_hidden_filename_pattern_is_protected_from_gold(workspace):
    x = workspace
    parameters = prepare(x, 'gold')
    parameters['allowed_new_hidden_test_pattern'] = 'regression_*.py'
    (x['repo'] / 'lib/code.py').write_text('value = 1\n')
    (x['repo'] / 'lib/regression_new.py').write_text('value = 2\n')
    document(x, 'gold', implementation_files=['lib/regression_new.py'])
    with pytest.raises(ValueError, match='protected'):
        exporter.collect(parameters)


@pytest.mark.parametrize('fault', [None, 'bytes', 'mode', 'journal', 'after', 'tracked', 'symlink'])
def test_issue_allows_only_exact_preparation_generated_artifacts(workspace, fault):
    x = workspace
    parameters = prepare(x, 'issue')
    artifact = x['repo'] / 'generated.txt'
    artifact.write_bytes(b'prepared baseline')
    item = dict(sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(), mode=artifact.stat().st_mode & 0o7777)
    state = dict(head=parameters['base_commit'], tracked=hashlib.sha256(b'').hexdigest(),
                 staged=hashlib.sha256(b'').hexdigest(), untracked={'generated.txt': item})
    journal = dict(status='complete', before=state, after=state, generated_untracked={'generated.txt': item})
    if fault == 'bytes': artifact.write_text('modified')
    elif fault == 'mode': artifact.chmod(0o755)
    elif fault == 'journal': journal['status'] = 'incomplete'
    elif fault == 'after': journal['after'] = dict(state, untracked={})
    elif fault == 'tracked':
        git(x['repo'], 'add', 'generated.txt')
    elif fault == 'symlink':
        artifact.unlink()
        artifact.symlink_to(x['inputs'] / 'base.json')
    x['journal'].write_bytes(wire.encoded(journal))
    if fault is None:
        assert exporter.collect(parameters)['status'] == 'exported'
    else:
        with pytest.raises(ValueError) as caught:
            exporter.collect(parameters)
        assert not caught.value.recoverable


def test_binary_nonutf8_patch_is_lossless_and_attributes_and_index_restored(workspace):
    x = workspace
    parameters = prepare(x, 'gold')
    content = b'non-UTF8 blob without NUL: \xff\xfe\n'
    (x['repo'] / 'lib/code.py').write_bytes(content)
    attributes = x['repo'] / '.git/info/attributes'
    attributes.write_bytes(b'# preserve exact bytes\n')
    index = (x['repo'] / '.git/index').read_bytes()
    patch = unpack(exporter.collect(parameters))['implementation.patch']
    patch.decode('utf-8')
    assert b'GIT binary patch' in patch
    assert attributes.read_bytes() == b'# preserve exact bytes\n'
    assert (x['repo'] / '.git/index').read_bytes() == index
    git(x['repo'], 'checkout', '--', 'lib/code.py')
    process = subprocess.run(['git', 'apply', '--binary', '-'], input=patch, cwd=x['repo'], capture_output=True)
    assert process.returncode == 0, process.stderr
    assert (x['repo'] / 'lib/code.py').read_bytes() == content


def test_binary_attributes_restore_even_if_second_diff_fails(workspace, monkeypatch):
    x = workspace
    parameters = prepare(x, 'gold')
    (x['repo'] / 'lib/code.py').write_bytes(b'nonutf8 without NUL \xff\n')
    attributes = x['repo'] / '.git/info/attributes'
    attributes.write_bytes(b'# exact original\n')
    original = exporter.subprocess.check_output
    calls = 0
    def fail_second_diff(command, **kwargs):
        nonlocal calls
        if 'diff' in command and '--binary' in command:
            calls += 1
            if calls == 2:
                raise subprocess.CalledProcessError(1, ['git', 'diff'])
        return original(command, **kwargs)
    monkeypatch.setattr(exporter.subprocess, 'check_output', fail_second_diff)
    with pytest.raises(subprocess.CalledProcessError):
        exporter.collect(parameters)
    assert calls == 2 and attributes.read_bytes() == b'# exact original\n'

"""Local Git fixtures only: immutable hidden bytes and full repair revisions."""

import base64
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import pytest

from taskpilot.contracts import ContractError, load_task_package, solver_row
from taskpilot.generation import exporter, quality_repair, quality_repair_exporter
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from taskpilot.generation.environments import encoded, write
from test_generation import author, git, make_config, simulate_pre39_pathlib


@pytest.fixture(autouse=True)
def no_ray(monkeypatch):
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')


def unpack(result):
    return decode_export(dict(patch_export=dict(passed=True, output=json.dumps(result))))


def snapshot(root, task_path, destination, review, counterexample):
    destination.mkdir()
    for path in root.rglob('*'):
        if path.is_file():
            write(destination, 'parent/' + path.relative_to(root).as_posix(), path.read_bytes())
    package = load_task_package(root, task_path)
    write(destination, 'parent/task.json', encoded(package.task))
    write(destination, 'parent/problem_statement.md', package.task['problem_statement'].encode())
    write(destination, 'review.json', encoded(review))
    write(destination, 'counterexample.py', counterexample)
    return seal(destination)


def seal(destination):
    files = {path.relative_to(destination).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in destination.rglob('*') if path.is_file() and path.name != 'input-manifest.json'}
    manifest = destination / 'input-manifest.json'
    manifest.write_bytes(encoded(dict(snapshot_version=1, files=files)))
    return dict(path='input-manifest.json', sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


@pytest.fixture
def repair(author, tmp_path):
    repo, output, parameters = author
    hidden_path = repo / 'tests/test_taskpilot_new.py'
    hidden_path.write_text(hidden_path.read_text() + '\ndef test_regression():\n    assert True\n')
    parent_files = unpack(exporter.collect(dict(parameters, collect_all_hidden_tests=True)))
    config, environment, inventory, prompt = load_config(make_config(tmp_path, parameters))
    root = tmp_path / 'parent-bundle'
    task_path = build_bundle(root, 'quality-task', environment, inventory, config, prompt, parent_files, {})
    # A validated parent has authored P2P beyond the original environment. Those
    # must not be mistaken for the frozen original P2P during rediscovery.
    package = load_task_package(root, task_path)
    grading = deepcopy(package.grading)
    grading.update(revision=2, f2p_tests=['tests/test_taskpilot_new.py::test_new'],
        p2p_tests=inventory['tests'] + ['tests/test_taskpilot_new.py::test_regression'],
        authored_tests=['tests/test_taskpilot_new.py::test_new', 'tests/test_taskpilot_new.py::test_regression'])
    (root / package.task['grading_ref']['path']).write_bytes(encoded(grading))
    task = deepcopy(package.task)
    task['grading_ref']['revision'] = 2
    (root / task_path).write_bytes(encoded(task))
    package = load_task_package(root, task_path)
    regression = 'tests/test_taskpilot_quality.py'
    review = dict(counterexample=dict(test_file=regression, test_ids=[regression + '::test_quality']))
    counterexample = b'def test_quality():\n    import lib\n    assert getattr(lib, "quality_fix", False) is True\n'
    inputs = tmp_path / 'repair-input'
    ref = snapshot(root, task_path, inputs, review, counterexample)
    # Prepare a clean fresh teacher workspace, as the normal Hermes bootstrap does.
    git(repo, 'reset', '--hard', parameters['base_commit'])
    git(repo, 'clean', '-fd')
    for path in output.iterdir():
        path.unlink()
    params = dict(parameters, collect_all_hidden_tests=True, exporter_source=Path(exporter.__file__).read_text(),
        input_directory=str(inputs), input_manifest_sha256=ref['sha256'], require_readonly_mount=False,
        parent_task_id=package.task['task_id'], parent_revision=package.task['revision'])
    quality_repair_exporter.prepare(params)
    (repo / 'lib/__init__.py').write_text('value = 2\nquality_fix = True\n')
    records = dict(config=encoded(config), prompt=encoded(prompt), review=encoded(review), counterexample=counterexample)
    records = {name + ('.py' if name == 'counterexample' else '.json'): raw for name, raw in records.items()}
    generator = dict(package.provenance['generator'], config_ref='quality-repair/config.json')
    return dict(repo=repo, output=output, params=params, root=root, task_path=task_path,
        package=package, inputs=inputs, ref=ref, config=config, prompt=prompt, records=records,
        parent_files=parent_files, generator=generator, review=review, counterexample=counterexample)


def test_bootstrap_applies_full_parent_and_appends_independent_regression(repair):
    x = repair
    assert (x['repo'] / 'tests/test_taskpilot_new.py').read_bytes() == quality_repair._hidden(
        x['parent_files']['hidden-tests.patch'], ['tests/test_taskpilot_new.py'])['tests/test_taskpilot_new.py']
    assert (x['repo'] / x['review']['counterexample']['test_file']).read_bytes() == x['counterexample']
    candidate = json.loads((x['output'] / 'candidate.json').read_text())
    assert len(candidate['hidden_test_files']) == 2
    assert not {'authored_tests', 'f2p_tests', 'p2p_tests'} & set(candidate)
    assert (x['output'] / 'problem_statement.md').read_bytes() == x['parent_files']['problem_statement.md']


def test_standalone_collector_exports_full_base_patches_without_mutating_worktree(repair):
    from taskpilot.adapters.teacher_hermes import export_request
    x = repair
    request = export_request(x['params'], source_path=quality_repair_exporter.__file__)
    assert max(len(arg) for arg in shlex.split(request['command'])) < 4096
    assert base64.b64decode(json.loads(request['stdin_data'])['source_b64']) == Path(quality_repair_exporter.__file__).read_bytes()
    before = (x['repo'] / '.git/index').read_bytes()
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
        cwd=x['repo'], env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result['status'] == 'exported', result
    files = unpack(result)
    candidate = json.loads(files['candidate.json'])
    assert 'f2p_tests' not in candidate and 'authored_tests' not in candidate
    assert candidate['p2p_tests'] == x['params']['existing_test_ids']
    assert result['input_access']['verified_files'] > 5
    clean = x['repo'].parent / 'standalone-clean'
    git(x['repo'], 'clone', '-q', str(x['repo']), str(clean))
    for patch in ('implementation.patch', 'hidden-tests.patch'):
        subprocess.run(['git', 'apply', '-'], input=files[patch], cwd=clean, check=True)
    assert (clean / 'lib/__init__.py').read_bytes() == (x['repo'] / 'lib/__init__.py').read_bytes()
    for name in candidate['hidden_test_files']:
        assert (clean / name).read_bytes() == (x['repo'] / name).read_bytes()
    assert (x['repo'] / '.git/index').read_bytes() == before


def test_payload_uses_original_inventory_readonly_mount_and_independent_collector(repair):
    x = repair
    rendered = dict(prompt_version='fixture-repair', system='Repair independently.', user='Keep all regressions.')
    body, episode = quality_repair.payload(x['config'], x['package'], rendered, x['inputs'], x['ref'])
    assert episode == 'quality-task-r2-quality-repair'
    task = body['tasks'][0]
    params = json.loads(task['patch_export']['stdin_data'])['parameters']
    assert params['existing_test_ids'] == x['params']['existing_test_ids']
    assert len(params['existing_test_ids']) == 1  # Not the classified parent P2P.
    assert params['input_manifest_sha256'] == x['ref']['sha256'] and params['require_readonly_mount']
    assert task['docker_volumes'] == [str(x['inputs']) + ':/taskpilot-input:ro']
    assert 'TASKPILOT_QUALITY_REPAIR' in task['docker_init_command']
    assert task['task_id'] == episode
    assert body['max_turns'] == x['config']['generation']['max_turns']
    assert 'taskpilot.generation' not in base64.b64decode(json.loads(task['patch_export']['stdin_data'])['source_b64']).decode()


def test_large_inventory_stays_out_of_argv_and_bootstrap_consumes_snapshot(repair, tmp_path):
    x = repair
    package = x['package']
    inventory = json.loads((x['root'] / package.environment['existing_tests']['path']).read_bytes())
    # Comparable to the 2,316-ID Flax inventory which exceeded 230 KiB in a
    # production pool. No external pool or optional harness fixture is required.
    added = ['tests/test_layers.py::LayerBehaviorTest::test_parameterized_behavior_%04d'
             '[float32-batch16-features128-use_bias_true]' % index for index in range(2316)]
    inventory['tests'].extend(added)
    assert len(encoded(inventory)) > 128 * 1024
    raw = encoded(inventory)
    (x['root'] / package.environment['existing_tests']['path']).write_bytes(raw)
    inventory_ref = dict(package.environment['existing_tests'], sha256=hashlib.sha256(raw).hexdigest())
    environment = dict(package.environment, existing_tests=inventory_ref)
    raw = encoded(environment)
    (x['root'] / package.task['environment_ref']['path']).write_bytes(raw)
    task = deepcopy(package.task)
    task['environment_ref']['sha256'] = hashlib.sha256(raw).hexdigest()
    (x['root'] / x['task_path']).write_bytes(encoded(task))
    grading = dict(package.grading, p2p_tests=package.grading['p2p_tests'] + added)
    (x['root'] / package.task['grading_ref']['path']).write_bytes(encoded(grading))
    package = load_task_package(x['root'], x['task_path'])
    inputs = tmp_path / 'large-repair-input'
    ref = snapshot(x['root'], x['task_path'], inputs, x['review'], x['counterexample'])
    body, _ = quality_repair.payload(x['config'], package,
        dict(prompt_version='fixture', system='Repair.', user='Preserve tests.'), inputs, ref)
    task = body['tasks'][0]
    # Hermes quotes the initialization inside one login-shell argv argument.
    assert len(shlex.quote(task['docker_init_command']).encode()) < 128 * 1024
    assert added[-1] not in task['docker_init_command']
    parameters = json.loads(task['patch_export']['stdin_data'])['parameters']
    assert parameters['existing_test_ids'] == inventory['tests']

    # Execute the actual standalone bootstrap consumer in a clean local Git
    # checkout. Only container mount/output paths are adapted; no TaskPilot
    # imports, Docker, model, network, or pytest execution occurs in the child.
    git(x['repo'], 'reset', '--hard', x['params']['base_commit'])
    git(x['repo'], 'clean', '-fd')
    for path in x['output'].iterdir():
        path.unlink()
    parameters.update(cwd=str(x['repo']), input_directory=str(inputs), artifact_directory=str(x['output']),
                      require_readonly_mount=False)
    program = quality_repair._bootstrap(parameters)
    program += "print(json.dumps(parameters['existing_test_ids']))\n"
    command = shlex.quote(sys.executable) + " - <<'TASKPILOT_REPAIR_TEST'\n" + program + 'TASKPILOT_REPAIR_TEST\n'
    assert len(command.encode()) < 128 * 1024
    result = subprocess.run(['bash', '-c', command], cwd=x['repo'],
        env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == inventory['tests']
    assert (x['repo'] / x['review']['counterexample']['test_file']).read_bytes() == x['counterexample']
    assert (x['output'] / 'problem_statement.md').read_bytes() == x['parent_files']['problem_statement.md']
    candidate = json.loads((x['output'] / 'candidate.json').read_bytes())
    assert x['review']['counterexample']['test_file'] in candidate['hidden_test_files']
    assert (x['repo'] / 'lib/__init__.py').read_text() == 'value = 2\n'


@pytest.mark.parametrize('fault', ['manifest', 'input', 'mount'])
def test_bootstrap_rejects_unverified_snapshot_before_applying_parent(repair, fault):
    x = repair
    parameters = dict(x['params'])
    if fault == 'manifest':
        parameters['input_manifest_sha256'] = '0' * 64
    elif fault == 'input':
        (x['inputs'] / 'parent/problem_statement.md').write_text('tampered')
    else:
        parameters['require_readonly_mount'] = True
    git(x['repo'], 'reset', '--hard', parameters['base_commit'])
    git(x['repo'], 'clean', '-fd')
    result = subprocess.run([sys.executable, '-c', quality_repair._bootstrap(parameters)],
        cwd=x['repo'], env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, timeout=30)
    assert result.returncode != 0
    expected = {'manifest': b'Input manifest changed', 'input': b'Read-only resource changed',
                'mount': b'actual read-only mount'}[fault]
    assert expected in result.stderr
    assert (x['repo'] / 'lib/__init__.py').read_text() == 'value = 1\n'
    assert not (x['repo'] / x['review']['counterexample']['test_file']).exists()


@pytest.mark.parametrize('fault', ['hidden_edit', 'hidden_delete', 'hidden_remove_declaration', 'regression_edit',
    'regression_remove', 'statement', 'extra_output', 'extra_directory', 'existing_test', 'extra_impl', 'symlink'])
def test_collector_refuses_weakening_and_undeclared_changes(repair, fault):
    x = repair
    if fault == 'hidden_edit':
        (x['repo'] / 'tests/test_taskpilot_new.py').write_text('def test_new():\n    assert True\n')
    elif fault == 'hidden_delete':
        (x['repo'] / 'tests/test_taskpilot_new.py').unlink()
    elif fault in {'hidden_remove_declaration', 'regression_remove'}:
        path = x['output'] / 'candidate.json'
        candidate = json.loads(path.read_text())
        candidate['hidden_test_files'].remove('tests/test_taskpilot_new.py' if fault == 'hidden_remove_declaration'
                                              else x['review']['counterexample']['test_file'])
        path.write_text(json.dumps(candidate))
    elif fault == 'regression_edit':
        (x['repo'] / x['review']['counterexample']['test_file']).write_text('def test_quality():\n    assert True\n')
    elif fault == 'statement':
        path = x['output'] / 'problem_statement.md'
        path.write_bytes(path.read_bytes() + b' ')
    elif fault == 'extra_output':
        (x['output'] / 'notes.txt').write_text('no')
    elif fault == 'extra_directory':
        (x['output'] / 'implementation.patch').mkdir()
    elif fault == 'existing_test':
        (x['repo'] / 'tests/test_existing.py').write_text('def test_existing():\n    assert True\n# edit\n')
    elif fault == 'extra_impl':
        (x['repo'] / 'lib/undeclared.py').write_text('extra = True\n')
    else:
        path = x['repo'] / 'tests/test_taskpilot_new.py'
        path.unlink()
        path.symlink_to(x['repo'] / 'tests/test_existing.py')
    with pytest.raises((ValueError, FileNotFoundError)):
        quality_repair_exporter.collect(x['params'])


@pytest.mark.parametrize('fault', ['manifest', 'input', 'new_input', 'dangling_symlink', 'root_symlink'])
def test_input_inventory_digest_and_symlink_checks(repair, fault):
    x = repair
    if fault == 'manifest':
        path = x['inputs'] / 'input-manifest.json'
        path.write_bytes(path.read_bytes() + b' ')
    elif fault == 'input':
        (x['inputs'] / 'parent/problem_statement.md').write_text('tampered')
    elif fault == 'new_input':
        (x['inputs'] / 'late-file').write_text('tampered')
    elif fault == 'dangling_symlink':
        (x['inputs'] / 'missing-link').symlink_to('/nonexistent-taskpilot-fixture')
    else:
        alias = x['inputs'].with_name('inputs-alias')
        alias.symlink_to(x['inputs'], target_is_directory=True)
        x['params']['input_directory'] = str(alias)
    with pytest.raises(ValueError):
        quality_repair_exporter.collect(x['params'])


def test_actual_readonly_mount_is_required_and_reported(repair, monkeypatch):
    x = repair
    params = dict(x['params'], require_readonly_mount=True)
    with pytest.raises(ValueError, match='actual read-only mount'):
        quality_repair_exporter.collect(params)
    original = Path.read_text
    def mountinfo(path, *args, **kwargs):
        if str(path) == '/proc/self/mountinfo':
            return '1 2 0:1 / %s ro,relatime - ext4 /dev/fixture rw\n' % x['inputs']
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', mountinfo)
    assert quality_repair_exporter.collect(params)['input_access']['readonly_mount']


def test_binary_original_hidden_bytes_are_preserved_without_utf8_decoding(repair):
    x = repair
    name = 'tests/test_taskpilot_binary.py'
    raw = b'\x00\xff\xfe\x00' * 100
    (x['repo'] / name).write_bytes(raw)
    parent_candidate = json.loads((x['inputs'] / 'parent/generation/candidate.json').read_bytes())
    parent_candidate['hidden_test_files'].append(name)
    originals = parent_candidate['hidden_test_files']
    with tempfile_index(x['repo'], x['params']['base_commit']) as env:
        git_args = ['git', 'add', '--'] + originals
        subprocess.check_output(git_args, cwd=x['repo'], env=env)
        patch = subprocess.check_output(['git', 'diff', '--cached', '--binary', x['params']['base_commit'], '--'] + originals,
                                       cwd=x['repo'], env=env)
    manifest_path = x['inputs'] / 'parent' / x['package'].task['grading_ref']['path']
    grading = json.loads(manifest_path.read_bytes())
    grading['hidden_test_patch']['sha256'] = hashlib.sha256(patch).hexdigest()
    manifest_path.write_bytes(encoded(grading))
    (x['inputs'] / 'parent' / grading['hidden_test_patch']['path']).write_bytes(patch)
    (x['inputs'] / 'parent/generation/candidate.json').write_bytes(encoded(parent_candidate))
    candidate_path = x['output'] / 'candidate.json'
    candidate = json.loads(candidate_path.read_bytes())
    candidate['hidden_test_files'].append(name)
    candidate_path.write_bytes(encoded(candidate))
    x['params']['input_manifest_sha256'] = seal(x['inputs'])['sha256']
    result = quality_repair_exporter.collect(x['params'])
    assert result['status'] == 'exported'
    assert quality_repair._hidden(unpack(result)['hidden-tests.patch'], candidate['hidden_test_files'])[name] == raw
    (x['repo'] / name).write_bytes(raw + b'x')
    with pytest.raises(ValueError, match='Original hidden file changed'):
        quality_repair_exporter.collect(x['params'])


@contextmanager
def tempfile_index(repo, base):
    with tempfile.TemporaryDirectory() as directory:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory) / 'index'))
        subprocess.check_output(['git', 'read-tree', base], cwd=repo, env=env)
        yield env


def test_fresh_revision_preserves_parent_and_reclassifies_all_hidden_files(repair, tmp_path):
    x = repair
    files = unpack(quality_repair_exporter.collect(x['params']))
    before = {path.relative_to(x['root']).as_posix(): path.read_bytes() for path in x['root'].rglob('*') if path.is_file()}
    destination = tmp_path / 'new-revision/bundle'
    task_path = quality_repair.build_revision(x['root'], x['task_path'], destination, files, x['records'],
                                             x['generator'], 'quality-run')
    package = load_task_package(destination, task_path)
    assert task_path == 'tasks/quality-task/r2.json'
    assert package.task['parent_revision'] == 1
    assert package.task['problem_statement'] == x['package'].task['problem_statement']
    assert package.environment == x['package'].environment
    assert package.gold['revision'] == 2 and package.grading['revision'] == 3
    assert package.provenance['revision'] == 2 and package.provenance['parent_revision'] == 1
    assert package.grading['p2p_tests'] == x['params']['existing_test_ids']
    assert package.grading['f2p_tests'] == [] and 'authored_tests' not in package.grading
    assert package.grading['hidden_test_files'] == json.loads(files['candidate.json'])['hidden_test_files']
    assert all(name in package.grading['commands']['f2p'] for name in package.grading['hidden_test_files'])
    assert json.loads((destination / 'solver/tasks.jsonl').read_bytes()) == solver_row(package)
    assert {path.relative_to(x['root']).as_posix(): path.read_bytes() for path in x['root'].rglob('*') if path.is_file()} == before
    assert not (destination / 'tasks/quality-task/r1.json').exists()
    records = {ref['path'] for ref in package.provenance['records']}
    assert {'quality-repair/config.json', 'quality-repair/prompt.json', 'quality-repair/review.json',
            'quality-repair/counterexample.py', 'quality-repair/parent-task.json', 'generation/candidate.json'} <= records
    # The normal validator, not the author, classifies every old and new test.
    from test_authored_tests import LocalClient
    from taskpilot.adapters.http_grader import HTTPGrader
    from taskpilot.validation.executable import ExecutableValidator
    client = LocalClient(destination, x['repo'])
    grader = HTTPGrader(destination, task_path, client, tmp_path / 'http', dict(timeout_s=30, cpus=1, memory_mb=256))
    result, _ = ExecutableValidator(grader).validate_sync('repair-validation')
    assert result['valid'], result
    assert len(client.requests) == 2
    assert len(grader.package.grading['authored_tests']) == 3
    assert 'tests/test_taskpilot_quality.py::test_quality' in grader.package.grading['f2p_tests']
    with pytest.raises(FileExistsError):
        quality_repair.build_revision(x['root'], x['task_path'], destination, files, x['records'], x['generator'], 'same')
    # Another repair needs a fresh counterexample; replaying the same export
    # must still fail even though the chain may now have Q > 1.
    with pytest.raises(ContractError, match='exact independent counterexample regression'):
        quality_repair.build_revision(destination, grader.task_path, tmp_path / 'again', files, x['records'], x['generator'], 'again')


@pytest.mark.parametrize('fault', ['hidden_patch', 'statement', 'regression', 'extra_file'])
def test_revision_builder_rejects_tampered_export_independently(repair, tmp_path, fault):
    x = repair
    files = unpack(quality_repair_exporter.collect(x['params']))
    if fault == 'hidden_patch':
        raw = files['hidden-tests.patch']
        files['hidden-tests.patch'] = raw.replace(b'+    assert value == 2', b'+    assert value != 2')
    elif fault == 'statement':
        files['problem_statement.md'] += b'\n'
    elif fault == 'regression':
        files['hidden-tests.patch'] = files['hidden-tests.patch'].replace(b'+    assert getattr(lib, "quality_fix", False) is True', b'+    assert True')
    else:
        files['notes.txt'] = b'no'
    destination = tmp_path / 'invalid-repair'
    with pytest.raises(ContractError):
        quality_repair.build_revision(x['root'], x['task_path'], destination, files, x['records'], x['generator'], 'bad')
    assert not destination.exists()


@pytest.mark.parametrize('fault', ['source_root', 'source_patch', 'destination'])
def test_revision_builder_rejects_symlink_paths(repair, tmp_path, fault):
    x = repair
    files = unpack(quality_repair_exporter.collect(x['params']))
    root, destination = x['root'], tmp_path / 'new-repair'
    if fault == 'source_root':
        root = tmp_path / 'parent-alias'
        root.symlink_to(x['root'], target_is_directory=True)
    elif fault == 'source_patch':
        patch = root / x['package'].grading['hidden_test_patch']['path']
        copy = patch.with_name('original.patch')
        copy.write_bytes(patch.read_bytes())
        patch.unlink()
        patch.symlink_to(copy)
    else:
        link = tmp_path / 'output-alias'
        link.symlink_to(tmp_path, target_is_directory=True)
        destination = link / 'new-repair'
    with pytest.raises(ContractError, match='[Ss]ymlink'):
        quality_repair.build_revision(root, x['task_path'], destination, files, x['records'], x['generator'], 'bad')
    assert not destination.exists()


def custom_hidden_pattern(repair):
    # Legacy directory prefixes are deliberately ignored. This basename accepts
    # the original test and future n* additions, but not the quality regression.
    pattern = 'different-layout/test_taskpilot_n*.py'
    repair['params']['allowed_new_hidden_test_pattern'] = pattern
    repair['config']['author_environment']['allowed_new_hidden_test_pattern'] = pattern
    repair['records']['config.json'] = encoded(repair['config'])


def append_hidden(repair, name):
    path = repair['repo'] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('def test_extra():\n    assert True\n')
    candidate_path = repair['output'] / 'candidate.json'
    candidate = json.loads(candidate_path.read_bytes())
    candidate['hidden_test_files'].append(name)
    candidate_path.write_bytes(encoded(candidate))


def test_custom_pattern_retains_originals_and_exact_reviewed_regression(repair, tmp_path):
    from taskpilot.adapters.teacher_hermes import export_request
    x = repair
    custom_hidden_pattern(x)
    append_hidden(x, 'lib/test_taskpilot_next.py')
    request = export_request(x['params'], source_path=quality_repair_exporter.__file__)
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
        cwd=x['repo'], env={**os.environ, 'PYTHONPATH': ''}, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result['status'] == 'exported', result
    files = unpack(result)
    candidate = json.loads(files['candidate.json'])
    contents = quality_repair._hidden(files['hidden-tests.patch'], candidate['hidden_test_files'])
    original = 'tests/test_taskpilot_new.py'
    assert contents[original] == quality_repair._hidden(x['parent_files']['hidden-tests.patch'], [original])[original]
    assert contents[x['review']['counterexample']['test_file']] == x['counterexample']
    assert set(contents) == {original, x['review']['counterexample']['test_file'], 'lib/test_taskpilot_next.py'}
    destination = tmp_path / 'custom-revision'
    task_path = quality_repair.build_revision(x['root'], x['task_path'], destination, files,
                                             x['records'], x['generator'], 'custom-run')
    package = load_task_package(destination, task_path)
    assert package.grading['hidden_test_files'] == candidate['hidden_test_files']
    assert quality_repair._hidden((destination / package.grading['hidden_test_patch']['path']).read_bytes(),
                                 candidate['hidden_test_files']) == contents


@pytest.mark.parametrize('name', ['tests/test_other.py', 'nested/test_taskpilot_quality.py',
                                 'tests/test_taskpilot_quality_extra.py'])
def test_custom_pattern_exception_does_not_allow_other_nonmatching_tests(repair, tmp_path, name):
    x = repair
    custom_hidden_pattern(x)
    append_hidden(x, name)
    with pytest.raises(ValueError, match='filename does not match allowed pattern'):
        quality_repair_exporter.collect(x['params'])
    # Simulate an untrusted collector which skipped the filename check. The host
    # revision builder must reject these independently, before creating a bundle.
    files = unpack(exporter.collect(dict(x['params'], allowed_new_hidden_test_pattern='*')))
    destination = tmp_path / 'nonmatching-revision'
    with pytest.raises(ContractError, match='filename does not match allowed pattern'):
        quality_repair.build_revision(x['root'], x['task_path'], destination, files,
                                     x['records'], x['generator'], 'bad-custom-run')
    assert not destination.exists()


def test_collector_supports_pre39_pathlib(repair, monkeypatch):
    with monkeypatch.context() as patch:
        simulate_pre39_pathlib(patch)
        assert quality_repair_exporter.collect(repair['params'])['status'] == 'exported'

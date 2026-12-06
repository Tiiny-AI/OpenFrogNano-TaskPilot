"""Exactly two authoritative executions; export only archives materials."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from swe_grader.authored_tests import PROGRAM
from swe_grader.protocol import binding, sha
from swe_grader.resources import ResourceLoader
from swe_grader.service import JobManager
from taskpilot.adapters.http_grader import HTTPGrader
from taskpilot.contracts import load_task_package
from taskpilot.contracts.dataset import _Reader, _validation
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.config import load_config
from round_inputs import fixture_export as collect
from taskpilot.validation.executable import ExecutableValidator
from test_generation import author, make_config


class LocalClient:
    """Fresh workspaces and real pytest, with grading transport substituted."""
    def __init__(self, bundle, original):
        self.root, self.original = bundle, original
        self.calls, self.requests = [], []
        self.pins = object.__new__(JobManager)
        self.pins.pinned_resources = {}

    def evaluate(self, request):
        self.requests.append(deepcopy(request))
        self.calls.append(dict(method='POST', path='/v1/evaluations'))
        snapshot = ResourceLoader([self.root]).load(request)
        self.pins._pin_resources(request)
        work = self.root.parent / ('execution-' + str(len(self.requests)))
        subprocess.run(['git', 'clone', '-q', str(self.original), str(work)], check=True)
        for patch in (snapshot.patch, snapshot.hidden_patch):
            if patch is not None:
                subprocess.run(['git', 'apply', '-'], input=patch, cwd=work, check=True)
        grading = snapshot.grading
        authored = set(grading.get('authored_tests', []))
        files = grading['hidden_test_files'] + [t for t in grading['p2p_tests'] if t not in authored]
        output = work.parent / (work.name + '.json')
        process = subprocess.run([sys.executable, '-c', PROGRAM, json.dumps(dict(
            files=files, output=str(output), collect_only=False))], cwd=work, capture_output=True,
            env={**os.environ, 'PYTHONPATH': str(work), 'PYTHONDONTWRITEBYTECODE': '1',
                 'PYTEST_DISABLE_PLUGIN_AUTOLOAD': '1'}, timeout=30)
        parsed = json.loads(output.read_text())
        error = None
        if process.returncode not in (0, 1) or parsed['collection_errors'] or parsed['deselected']:
            error = dict(category='invalid_task', code='test_collection', message='Incomplete collection', retryable=False)
        tests = []
        for test in parsed['ids']:
            reports = [r for r in parsed['reports'] if r['nodeid'] == test]
            if any(r['xfail'] for r in reports):
                outcome = 'xfail'
            elif any(r['outcome'] == 'skipped' for r in reports):
                outcome = 'skip'
            elif any(r['outcome'] == 'failed' and r['when'] != 'call' for r in reports):
                outcome = 'error'
            elif any(r['outcome'] == 'failed' for r in reports):
                outcome = 'fail'
            else:
                outcome = 'pass'
            tests.append(dict(test_id=test, outcome=outcome))
        report = dict(tests=tests, logs=[], error=error, outcome='execution_error' if error else 'tests_complete',
                      success=None if error else all(t['outcome'] == 'pass' for t in tests))
        return dict(state='error' if error else 'completed', binding=binding(request), report=report)


def prepare(author, tmp_path):
    repo, output, params = author
    path = output / 'candidate.json'
    candidate = json.loads(path.read_text())
    candidate.pop('f2p_tests', None)
    path.write_text(json.dumps(candidate))
    result = collect(dict(params, collect_all_hidden_tests=True))
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(result))))
    config, environment, inventory, prompt = load_config(make_config(tmp_path, params))
    bundle = tmp_path / 'bundle'
    task = build_bundle(bundle, 'all-tests', environment, inventory, config, prompt, files, {})
    client = LocalClient(bundle, repo)
    grader = HTTPGrader(bundle, task, client, tmp_path / 'http', dict(timeout_s=30, cpus=1, memory_mb=256))
    return grader, client, files


def test_export_never_executes_pytest_or_switches_source(author, monkeypatch):
    repo, _, params = author
    original_run = subprocess.run
    def git_only(args, **kwargs):
        assert args[0] == 'git', args
        return original_run(args, **kwargs)
    monkeypatch.setattr(subprocess, 'run', git_only)
    path = repo / 'lib/__init__.py'
    before = (path.read_bytes(), path.stat().st_mtime_ns, (repo / '.git/index').read_bytes())
    result = collect(dict(params, collect_all_hidden_tests=True))
    files = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(result))))
    candidate = json.loads(files['candidate.json'])
    assert 'f2p_tests' not in candidate and 'authored_tests' not in candidate
    assert (path.read_bytes(), path.stat().st_mtime_ns, (repo / '.git/index').read_bytes()) == before


@pytest.mark.parametrize('reference', ['existing_unselected', 'unknown_generated_annotation'])
def test_diagnostic_coverage_does_not_gate_or_expand_actual_selection(author, tmp_path, reference):
    repo, output, params = author
    # A real original test outside the frozen P2P subset must not be selected
    # merely because the author mentions it in a diagnostic coverage annotation.
    original = repo/'tests/test_existing.py'
    original.write_text(original.read_text() + '\ndef test_unselected():\n    assert False\n')
    subprocess.run(['git', 'add', 'tests/test_existing.py'], cwd=repo, check=True)
    subprocess.run(['git', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                    'commit', '-qm', 'unselected original test'], cwd=repo, check=True)
    params['base_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo).decode().strip()
    test_id = ('tests/test_existing.py::test_unselected' if reference == 'existing_unselected'
               else 'tests/test_taskpilot_new.py::test_annotation_only')
    path = output/'candidate.json'
    candidate = json.loads(path.read_text())
    candidate['requirements_coverage'].append(dict(requirement='Diagnostic additional coverage', tests=[test_id]))
    path.write_text(json.dumps(candidate))
    grader, client, _ = prepare(author, tmp_path)
    archived = grader.root/'generation/candidate.json'
    candidate_raw = archived.read_bytes()
    record, _ = ExecutableValidator(grader).validate_sync()
    assert record['valid'], record
    receipt_path = grader.root/'validation/test-selection.json'
    receipt_raw = receipt_path.read_bytes()
    warnings = json.loads(receipt_raw)['warnings']
    assert any(row['code'] == 'undeclared_requirement_tests' and test_id in row['test_ids'] for row in warnings)
    assert dict(path=str(receipt_path.resolve()), sha256=sha(receipt_raw)) in record['logs']
    assert len(client.requests) == 2
    assert grader.package.grading['f2p_tests'] == ['tests/test_taskpilot_new.py::test_new']
    assert grader.package.grading['p2p_tests'] == params['existing_test_ids']
    assert grader.package.grading['authored_tests'] == ['tests/test_taskpilot_new.py::test_new']
    assert archived.read_bytes() == candidate_raw
    assert all(test_id not in command for command in grader.package.grading['commands'].values())


def test_collected_parameterized_coverage_is_not_a_warning(author, tmp_path):
    hidden = author[0]/'tests/test_taskpilot_new.py'
    hidden.write_text('import pytest\n@pytest.mark.parametrize("case", [0, 1])\n'
                      'def test_new(case):\n    from lib import value\n    assert value == 2\n')
    grader, client, _ = prepare(author, tmp_path)
    record, _ = ExecutableValidator(grader).validate_sync()
    assert record['valid'] and len(client.requests) == 2
    receipt = json.loads((grader.root/'validation/test-selection.json').read_text())
    assert not receipt.get('warnings')
    assert grader.package.grading['f2p_tests'] == [
        'tests/test_taskpilot_new.py::test_new[0]', 'tests/test_taskpilot_new.py::test_new[1]']


def test_diagnostic_coverage_does_not_hide_bad_authored_test(author, tmp_path):
    repo, output, _ = author
    path = output/'candidate.json'
    candidate = json.loads(path.read_text())
    candidate['requirements_coverage'].append(dict(requirement='Diagnostic only',
        tests=['tests/test_existing.py::test_not_selected']))
    path.write_text(json.dumps(candidate))
    hidden = repo/'tests/test_taskpilot_new.py'
    hidden.write_text(hidden.read_text() + '\ndef test_actual_gold_failure():\n    assert False\n')
    grader, client, _ = prepare(author, tmp_path)
    record, _ = ExecutableValidator(grader).validate_sync()
    assert not record['valid'] and record['error']['kind'] == 'invalid_task'
    assert len(client.requests) == 2
    assert 'authored_tests' not in grader.package.grading


@pytest.mark.parametrize('workspace_publisher', [False, True])
def test_two_calls_classify_bind_publish_and_allow_solver_grading(author, tmp_path, workspace_publisher):
    publisher = None
    if workspace_publisher:
        sdk = next((p for p in Path(__file__).resolve().parents if (p/'packages/swe-grader').is_dir()), None)
        if sdk is None:
            pytest.skip('SDK publisher integration requires an SDK checkout')
        script = sdk/'scripts/export_taskpilot_selected.py'
        spec = importlib.util.spec_from_file_location('authored_export_test', script)
        publisher = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = publisher
        spec.loader.exec_module(publisher)
    path = author[0] / 'tests/test_taskpilot_new.py'
    path.write_text(path.read_text() + '''
import pytest
def test_regression():
    from lib import value
    assert value > 0
@pytest.mark.parametrize('case', [0, 1])
def test_extra(case):
    from lib import value
    assert value == 2
''')
    grader, client, files = prepare(author, tmp_path)
    pending = deepcopy(grader.package.grading)
    input_path = grader.root / grader.package.task['grading_ref']['path']
    input_raw = input_path.read_bytes()
    assert pending['f2p_tests'] == [] and 'authored_tests' not in pending
    before = sha((grader.root / grader.package.task['grading_ref']['path']).read_bytes())
    record, _ = ExecutableValidator(grader).validate_sync('validate')
    assert record['valid'], record
    assert len(client.requests) == 2
    assert [r['mode'] for r in client.requests] == ['baseline', 'patch']
    assert all(r['grading_ref']['sha256'] == before for r in client.requests)
    grading = grader.package.grading
    assert grading['revision'] == pending['revision'] + 1
    assert grader.package.task['grading_ref']['revision'] == grading['revision']
    assert input_path.read_bytes() == input_raw
    assert record['task_sha256'] == sha((grader.root / grader.task_path).read_bytes())
    from taskpilot.contracts import solver_row
    assert json.loads((grader.root / 'solver/tasks.jsonl').read_text()) == solver_row(grader.package)
    assert len(grading['authored_tests']) == 4 and len(grading['f2p_tests']) == 3
    assert grading['p2p_tests'] == [author[2]['existing_test_ids'][0],
                                   'tests/test_taskpilot_new.py::test_regression']
    assert grading['commands'] == pending['commands']
    assert record['grading_sha256'] != before
    assert record['grading_sha256'] == next(d for k, _, _, d in grader.package.identities if k == 'grading')
    validation = grader.root / 'validation/validation.json'
    validation.write_text(json.dumps(record))
    _validation(_Reader(grader.root), dict(path='validation/validation.json', sha256=sha(validation.read_bytes())),
                grader.package, sha((grader.root / grader.task_path).read_bytes()))
    receipt = json.loads((grader.root / 'validation/test-selection.json').read_text())
    assert receipt['input_grading_sha256'] == before
    assert receipt['grading_sha256'] == record['grading_sha256']
    assert load_task_package(grader.root, grader.task_path).grading == grading
    from swe_grader.datasets import GRADING_KEYS, load_grading
    published = {k: grading[k] for k in GRADING_KEYS | {'authored_tests', 'hidden_test_files'}}
    if publisher is not None:
        assert publisher.GRADING_KEYS == GRADING_KEYS
        publisher.validate_grading(published)
    dataset = tmp_path / 'dataset'
    directory = dataset / 'grading/all-tests'
    directory.mkdir(parents=True)
    (directory / 'grading.json').write_text(json.dumps(published))
    (directory / 'hidden-tests.patch').write_bytes(files['hidden-tests.patch'])
    assert load_grading(dataset, 'all-tests')[0] == published
    job = grader.execute('solver', grader.gold_artifact())
    assert job['report']['success'] is True and len(client.requests) == 3
    assert client.requests[-1]['grading_ref']['sha256'] == record['grading_sha256']
    # A full refinement advances from the finalized grading revision and must
    # rediscover tests while sharing the service's immutable resource registry.
    from taskpilot.generation.refinement import build_revision
    revised_root = tmp_path / 'refined/bundle'
    revised_path = build_revision(grader.root, grader.task_path, revised_root,
        files, {'prompt.json': b'{}', 'config.json': (grader.root/'generation/config.json').read_bytes()},
        dict(grader.package.provenance['generator'], config_ref='refinement/config.json'), 'refined-run')
    revised_client = LocalClient(revised_root, author[0])
    revised_client.pins = client.pins
    revised = HTTPGrader(revised_root, revised_path, revised_client, tmp_path / 'refined-http',
                         dict(timeout_s=30, cpus=1, memory_mb=256))
    assert revised.package.grading['revision'] == grading['revision'] + 1
    assert revised.package.grading['f2p_tests'] == [] and 'authored_tests' not in revised.package.grading
    revised_validation, _ = ExecutableValidator(revised).validate_sync('refined-validation')
    assert revised_validation['valid'], revised_validation
    assert revised.package.grading['revision'] == grading['revision'] + 2
    assert revised.package.grading['authored_tests'] == grading['authored_tests']
    assert revised.execute('refined-solver', revised.gold_artifact())['report']['success'] is True


@pytest.mark.parametrize('extra', [
    'def test_bad_gold():\n    assert False\n',
    'import pytest\n@pytest.mark.skip(reason="no")\ndef test_skip():\n    pass\n',
    'import pytest\n@pytest.mark.xfail(reason="no")\ndef test_xfail():\n    assert False\n',
    'import pytest\n@pytest.fixture\ndef bad_setup():\n    raise RuntimeError("setup")\n'
    'def test_bad_setup(bad_setup):\n    pass\n',
    'from lib import value\nimport pytest\n@pytest.mark.parametrize("x", range(value))\n'
    'def test_unstable_inventory(x):\n    assert True\n',
])
def test_bad_tests_fail_validation_without_reexecution_or_finalizing(author, tmp_path, extra):
    path = author[0] / 'tests/test_taskpilot_new.py'
    path.write_text(path.read_text() + '\n' + extra)
    grader, client, _ = prepare(author, tmp_path)
    record, _ = ExecutableValidator(grader).validate_sync()
    assert not record['valid'] and record['error']['kind'] == 'invalid_task'
    assert len(client.requests) == 2
    assert 'authored_tests' not in load_task_package(grader.root, grader.task_path).grading
    assert not (grader.root / 'validation/test-selection.json').exists()


def test_no_f2p_is_rejected_in_validation_not_export(author, tmp_path):
    (author[0] / 'tests/test_taskpilot_new.py').write_text('def test_new():\n    assert True\n')
    grader, client, _ = prepare(author, tmp_path)
    record, _ = ExecutableValidator(grader).validate_sync()
    assert not record['valid'] and 'At least one' in record['error']['message']
    assert len(client.requests) == 2


def test_pending_task_cannot_enter_solver_grading(author, tmp_path):
    import asyncio
    from taskpilot.adapters.interfaces import AdapterError, GradeRequest
    grader, client, _ = prepare(author, tmp_path)
    request = GradeRequest('request', 'attempt', grader.package.grading, grader.package.environment, grader.gold_artifact())
    with pytest.raises(AdapterError, match='classified'):
        asyncio.run(grader.grade(request))
    from taskpilot.contracts import ContractError
    with pytest.raises(ContractError, match='classified'):
        _validation(_Reader(grader.root), {}, grader.package, '')
    assert not client.requests


def test_baseline_collection_failure_stops_after_one_formal_execution(author, tmp_path):
    (author[0] / 'lib/__init__.py').write_text('value = 2\nnew_symbol = 2\n')
    (author[0] / 'tests/test_taskpilot_new.py').write_text('from lib import new_symbol\n'
                                                       'def test_new():\n    assert new_symbol == 2\n')
    grader, client, _ = prepare(author, tmp_path)
    record, _ = ExecutableValidator(grader).validate_sync()
    assert not record['valid'] and len(client.requests) == 1
    assert 'authored_tests' not in grader.package.grading


def test_final_manifest_write_failure_cannot_produce_valid_evidence(author, tmp_path, monkeypatch):
    grader, client, _ = prepare(author, tmp_path)
    manifest = (grader.root / grader.package.task['grading_ref']['path']).with_name('manifest.r2.json')
    original = Path.open
    def fail_write(path, *args, **kwargs):
        if path == manifest and args and args[0] == 'xb':
            raise OSError('fixture grading write failed')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail_write)
    with pytest.raises(OSError, match='fixture grading'):
        ExecutableValidator(grader).validate_sync()
    assert len(client.requests) == 2
    assert 'authored_tests' not in load_task_package(grader.root, grader.task_path).grading
    assert not (grader.root / 'validation/validation.json').exists()

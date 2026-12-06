"""Whole-suite repair replay with original HTTPGrader and validated client doubles.

No production services, network, Docker, Ray, or model calls. Git and the one
local execution double operate only in pytest's isolated temporary fixtures.
"""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pytest

from test_generation import author, git, make_config
from taskpilot.contracts import load_task_package
from taskpilot.generation import repair_challenges
from taskpilot.generation.bundle import build_bundle, decode_export
from taskpilot.generation.environments import encoded
from round_inputs import fixture_export as collect
from swe_grader.client import ClientError
from swe_grader.protocol import binding, check_request, sha
from swe_grader.resources import ResourceLoader


EXECUTION = dict(timeout_s=10, cpus=1, memory_mb=512)
HIDDEN = 'tests/test_taskpilot_new.py::test_new'
CONTROL = 'tests/test_taskpilot_new.py::test_control'
ORIGINAL = 'tests/test_existing.py::test_existing'


@pytest.fixture
def challenge_bundle(author, tmp_path):
    from taskpilot.generation.config import load_config

    repo, _, params = author
    (repo / 'tests/test_taskpilot_new.py').write_text(
        'def test_new():\n    from lib import value\n    assert value == 2\n'
        '\ndef test_control():\n    assert True\n')
    config, env, inventory, _ = load_config(make_config(tmp_path, params))
    exported = decode_export(dict(patch_export=dict(passed=True, output=json.dumps(collect(params)))))
    root = tmp_path / 'bundle'
    task_path = build_bundle(root, 'repair-task', env, inventory, config,
        dict(prompt_version='fixture', system='system', user='user'), exported, {})
    package = load_task_package(root, task_path)
    grading_path = root / package.task['grading_ref']['path']
    # Fixture setup models the selection already finalized by normal executable
    # validation. Replay itself must not classify or change this manifest.
    grading = dict(package.grading, authored_tests=[HIDDEN, CONTROL],
                   hidden_test_files=['tests/test_taskpilot_new.py'],
                   f2p_tests=[HIDDEN], p2p_tests=[ORIGINAL, CONTROL])
    grading_path.write_bytes(encoded(grading))
    package = load_task_package(root, task_path)
    gold = exported['implementation.patch']
    patches = {
        'wrong-1.patch': gold.replace(b'+value = 2', b'+value = 0'),
        'wrong-2.patch': gold.replace(b'+value = 2', b'+value = 3'),
        'correct-1.patch': gold.replace(b'+value = 2', b'+value = 1 + 1'),
    }
    challenges = [dict(id=name, kind=kind, patch_file=name + '.patch',
        requirement_ids=['C1'], explanation='Observable current requirement', test_ids=[HIDDEN])
        for name, kind in [('wrong-1', 'incorrect'), ('wrong-2', 'incorrect'), ('correct-1', 'correct')]]
    return dict(repo=repo, root=root, task_path=task_path, package=package,
                patches=patches, challenges=challenges)


class ClientDouble:
    """Validate real grader request/resource contracts, replace only execution."""

    def __init__(self, root, behavior=None):
        self.loader = ResourceLoader([root])
        self.calls, self.requests, self.snapshots = [], [], []
        self.behavior = behavior or {}

    def evaluate(self, request):
        check_request(request)
        snapshot = self.loader.load(request)
        self.calls.append(dict(request_id=uuid.uuid4().hex, status=202))
        self.requests.append(deepcopy(request))
        self.snapshots.append(snapshot)
        name = Path(request['patch_ref']['path']).stem
        job_id = 'job-' + uuid.uuid4().hex
        tests = [dict(test_id=t, outcome='fail' if name.startswith('wrong') and t == HIDDEN else 'pass')
                 for t in snapshot.grading['f2p_tests'] + snapshot.grading['p2p_tests']]
        report = dict(schema_version=1, job_id=job_id, binding=binding(request), execution=request['execution'],
            patch_sha256=request['patch_ref']['sha256'], tests=tests, logs=[], error=None,
            outcome='tests_complete', success=all(t['outcome'] == 'pass' for t in tests))
        job = dict(schema_version=1, job_id=job_id, binding=binding(request), state='completed', report=report)
        action = self.behavior.get(name)
        if action:
            action(job, request, snapshot)
        return job


def run_replay(x, *, client=None, challenges=None, files=None, name='replay'):
    client = client if client is not None else ClientDouble(x['root'])
    result = repair_challenges.replay(x['root'], x['task_path'],
        x['challenges'] if challenges is None else challenges,
        x['patches'] if files is None else files, x['root'] / name,
        'http://must-not-be-called.invalid', EXECUTION, client=client)
    return result, client


def all_pass(job, *_):
    for test in job['report']['tests']:
        test['outcome'] = 'pass'
    job['report']['success'] = True


def test_supported_variants_keep_original_task_hidden_gold_and_manifest(challenge_bundle, monkeypatch):
    from taskpilot.adapters.http_grader import HTTPGrader

    x = challenge_bundle
    before = {p.relative_to(x['root']): p.read_bytes() for p in x['root'].rglob('*') if p.is_file()}
    calls = []
    original_execute = HTTPGrader.execute

    def execute(self, *args):
        calls.append((self.task_path, self.package.grading))
        return original_execute(self, *args)

    async def forbidden_grade(*_):
        raise AssertionError('Do not use solver-error-to-zero grading')

    monkeypatch.setattr(HTTPGrader, 'execute', execute)
    monkeypatch.setattr(HTTPGrader, 'grade', forbidden_grade)
    result, client = run_replay(x)
    assert (result['status'], result['decision']) == ('complete', 'supported')
    assert len(calls) == len(client.requests) == 3
    assert all(p == x['task_path'] and g == x['package'].grading for p, g in calls)
    assert all(s.grading == x['package'].grading for s in client.snapshots)
    assert all(s.hidden_patch == client.snapshots[0].hidden_patch for s in client.snapshots)
    for request in client.requests:
        assert request['mode'] == 'patch' and request['execution'] == EXECUTION
        assert request['grading_ref']['path'] == str(x['root'] / x['package'].task['grading_ref']['path'])
        assert request['grading_ref']['sha256'] == result['binding']['grading_sha256']
        patch = Path(request['patch_ref']['path'])
        assert patch.is_relative_to(x['root'] / 'replay/quality-variants')
        assert sha(patch.read_bytes()) == request['patch_ref']['sha256']
    for name, variant in result['variants'].items():
        assert variant['patch_sha256'] == sha(x['patches'][name + '.patch'])
        assert variant['patch_ref']['sha256'] == variant['patch_sha256']
        assert (x['root'] / variant['job_ref']['path']).read_bytes() == encoded(result['jobs'][name])
        assert set(t['test_id'] for t in variant['tests']) == {HIDDEN, ORIGINAL, CONTROL}
    http = list((x['root'] / 'replay/http').glob('*.json'))
    assert len(http) == 3
    assert all(json.loads(path.read_text())['calls'] for path in http)
    assert all((x['root'] / path).read_bytes() == raw for path, raw in before.items())
    assert load_task_package(x['root'], x['task_path']) == x['package']


@pytest.mark.parametrize('count,alternative', [(1, False), (2, False), (1, True), (2, True)])
def test_independently_authorized_optional_variants(challenge_bundle, count, alternative):
    x = challenge_bundle
    selected = x['challenges'][:count] + (x['challenges'][-1:] if alternative else [])
    result, client = run_replay(x, challenges=selected)
    assert result['decision'] == 'supported'
    assert len(client.requests) == count + int(alternative)


def test_attempt_ids_are_distinct_across_variants_and_invocations(challenge_bundle):
    x = challenge_bundle
    first, client = run_replay(x)
    second, _ = run_replay(x, client=client, name='another-replay')
    attempts = [r['attempt_id'] for r in client.requests]
    assert len(attempts) == len(set(attempts)) == 6
    assert {v['attempt_id'] for v in first['variants'].values()}.isdisjoint(
        {v['attempt_id'] for v in second['variants'].values()})
    assert len(list((x['root'] / 'another-replay/http').glob('*.json'))) == 3


def test_disagreement_keeps_wrong_passes_and_correct_failure_counterevidence(challenge_bundle):
    def correct_fail(job, *_):
        job['report']['tests'][1]['outcome'] = 'fail'  # Original P2P, not just declared witness.
        job['report']['success'] = False

    x = challenge_bundle
    client = ClientDouble(x['root'], {'wrong-1': all_pass, 'correct-1': correct_fail})
    result, _ = run_replay(x, client=client)
    assert (result['status'], result['decision']) == ('complete', 'rejected')
    assert result['variants']['wrong-1']['reason'] == 'wrong_patch_passes'
    assert result['variants']['correct-1']['reason'] == 'correct_patch_fails'
    assert result['variants']['correct-1']['failed_test_ids'] == [ORIGINAL]
    assert len(result['jobs']) == len(client.requests) == 3
    assert result['jobs']['wrong-1']['report']['success'] is True
    assert result['jobs']['correct-1']['report']['success'] is False


def test_wrong_variant_must_fail_a_declared_actual_witness(challenge_bundle):
    x = challenge_bundle
    challenges = deepcopy(x['challenges'])
    challenges[0]['test_ids'] = [ORIGINAL]
    result, _ = run_replay(x, challenges=challenges)
    variant = result['variants']['wrong-1']
    assert result['decision'] == 'rejected'
    assert variant['reason'] == 'no_declared_behavioral_failure'
    assert variant['behavioral_failed_test_ids'] == [HIDDEN]
    assert variant['witnessed_failed_test_ids'] == []


@pytest.mark.parametrize('fault', ['missing', 'extra', 'duplicate', 'skip', 'xfail', 'error',
                                  'timeout_outcome', 'failure_type', 'bad_success'])
def test_malformed_inventory_or_nonbehavioral_results_are_incomplete(challenge_bundle, fault):
    def corrupt(job, *_):
        tests = job['report']['tests']
        if fault == 'missing':
            tests.pop()
        elif fault == 'extra':
            tests.append(dict(test_id='tests/test_invented.py::test_one', outcome='fail'))
        elif fault == 'duplicate':
            tests.append(dict(tests[0]))
        elif fault in {'skip', 'xfail', 'error', 'timeout_outcome'}:
            tests[0]['outcome'] = 'timeout' if fault == 'timeout_outcome' else fault
        elif fault == 'failure_type':
            tests[0]['failure_type'] = 'AssertionError'
        else:
            job['report']['success'] = True

    x = challenge_bundle
    result, client = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': corrupt}))
    assert (result['status'], result['decision']) == ('incomplete', 'incomplete')
    assert result['variants']['wrong-1']['decision'] == 'incomplete'
    assert result['variants']['wrong-2']['decision'] == 'supported'
    assert len(client.requests) == 3
    audits = [json.loads(p.read_text()) for p in (x['root'] / 'replay/http').glob('*.json')]
    assert any(a['job']['report']['tests'] != result['jobs']['wrong-2']['report']['tests'] for a in audits)


@pytest.mark.parametrize('fault', ['apply', 'timeout', 'setup', 'collection', 'crash', 'cleanup', 'transport'])
def test_apply_timeout_setup_collection_crash_and_transport_never_kill(challenge_bundle, fault):
    def corrupt(job, *_):
        if fault == 'transport':
            raise ClientError('http_connection', 'offline injected connection failure')
        if fault == 'apply':
            job['report'].update(outcome='patch_rejected', success=False, tests=[])
        else:
            job['state'] = 'error'
            job['report'].update(outcome='execution_error', success=None, tests=[],
                error=dict(code=fault, category='infra_error', message='Injected ' + fault, retryable=False))

    x = challenge_bundle
    result, client = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': corrupt}))
    assert result['decision'] == 'incomplete'
    assert result['variants']['wrong-1']['decision'] == 'incomplete'
    assert result['variants']['correct-1']['decision'] == 'supported'
    assert len(client.requests) == 3  # Exactly once each, never an infra retry.
    assert len(list((x['root'] / 'replay/http').glob('*.json'))) == 3
    if fault != 'transport':
        assert result['jobs']['wrong-1']['report']['tests'] == []


@pytest.mark.parametrize('fault', ['empty', 'whitespace', 'duplicate_patch', 'gold_patch', 'invalid_patch',
                                  'wrong_filename', 'missing_file', 'unsafe_file', 'unknown_witness',
                                  'duplicate_witness', 'empty_witness', 'too_many', 'only_correct'])
def test_invalid_inputs_do_not_submit_or_mutate_authoritative_files(challenge_bundle, fault):
    x = challenge_bundle
    challenges, files = deepcopy(x['challenges']), dict(x['patches'])
    if fault in {'empty', 'whitespace', 'invalid_patch'}:
        files['wrong-1.patch'] = {'empty': b'', 'whitespace': b' \n', 'invalid_patch': b'not a diff'}[fault]
    elif fault == 'duplicate_patch':
        files['wrong-2.patch'] = files['wrong-1.patch']
    elif fault == 'gold_patch':
        files['wrong-1.patch'] = (x['root'] / x['package'].gold['patch']['path']).read_bytes()
    elif fault == 'wrong_filename':
        challenges[0]['patch_file'] = '../wrong-1.patch'
    elif fault == 'missing_file':
        del files['wrong-1.patch']
    elif fault == 'unsafe_file':
        files['../outside.patch'] = b'not used'
    elif fault in {'unknown_witness', 'duplicate_witness', 'empty_witness'}:
        challenges[0]['test_ids'] = {'unknown_witness': ['tests/new.py::test_unknown'],
            'duplicate_witness': [HIDDEN, HIDDEN], 'empty_witness': []}[fault]
    elif fault == 'too_many':
        challenges.append(challenges[0])
    else:
        challenges = challenges[-1:]
    before = {p: p.read_bytes() for p in x['root'].rglob('*') if p.is_file()}
    result, client = run_replay(x, challenges=challenges, files=files)
    assert result['decision'] == 'incomplete'
    assert client.requests == []
    assert all(p.read_bytes() == raw for p, raw in before.items())


def new_file_patch(name):
    return (f'diff --git a/{name} b/{name}\nnew file mode 100644\n'
            f'--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+injected\n').encode()


@pytest.mark.parametrize('filename', ['tests/new.py', 'lib/tests/new.py', 'lib/testing/helper.py',
    'lib/test_extra.py', 'conftest.py', 'lib/conftest.py', 'setup.py', 'setup.cfg', 'tox.ini',
    'pytest.ini', 'pyproject.toml', 'Pipfile.lock', 'poetry.lock', 'requirements.txt',
    'lib/requirements-build.txt', 'lib/environment-test.yaml', 'lib/environment.yml',
    'tests/test_existing.py', 'tests/test_taskpilot_new.py', '.git/config'])
def test_trusted_test_and_config_protection(challenge_bundle, filename):
    x = challenge_bundle
    files = dict(x['patches'], **{'wrong-1.patch': new_file_patch(filename)})
    result, client = run_replay(x, files=files)
    assert result['decision'] == 'incomplete'
    assert not client.requests


@pytest.mark.parametrize('reverse', [False, True])
def test_rename_checks_both_ends_without_regex_diff_parsing(challenge_bundle, reverse):
    x = challenge_bundle
    old, new = ('tests/existing.py', 'lib/renamed.py')
    if reverse:
        old, new = new, old
    patch = (f'diff --git a/{old} b/{new}\nsimilarity index 100%\n'
             f'rename from {old}\nrename to {new}\n').encode()
    files = dict(x['patches'], **{'wrong-1.patch': patch})
    result, client = run_replay(x, files=files)
    assert result['decision'] == 'incomplete' and not client.requests


@pytest.mark.parametrize('destination', ['outside', 'root', 'existing', 'symlink'])
def test_destination_cannot_escape_overwrite_or_follow_symlinks(challenge_bundle, tmp_path, destination):
    x = challenge_bundle
    target = tmp_path / 'outside'
    if destination == 'root':
        target = x['root']
    elif destination == 'existing':
        target = x['root'] / 'already-there'
        target.mkdir()
        (target / 'keep').write_text('preserve')
    elif destination == 'symlink':
        (tmp_path / 'external').mkdir()
        (x['root'] / 'link').symlink_to(tmp_path / 'external', target_is_directory=True)
        target = x['root'] / 'link/replay'
    client = ClientDouble(x['root'])
    result = repair_challenges.replay(x['root'], x['task_path'], x['challenges'], x['patches'],
        target, 'http://unused.invalid', EXECUTION, client=client)
    assert result['decision'] == 'incomplete' and not client.requests
    if destination == 'existing':
        assert (target / 'keep').read_text() == 'preserve'


@pytest.mark.parametrize('resource', ['task', 'gold', 'hidden', 'grading'])
def test_mid_replay_identity_mutation_is_incomplete_not_supported(challenge_bundle, resource):
    x = challenge_bundle
    package = x['package']
    paths = dict(task=x['root'] / x['task_path'], gold=x['root'] / package.gold['patch']['path'],
                 hidden=x['root'] / package.grading['hidden_test_patch']['path'],
                 grading=x['root'] / package.task['grading_ref']['path'])
    original = paths[resource].read_bytes()

    def mutate(*_):
        # Whitespace changes even JSON digests without changing semantic fields.
        paths[resource].write_bytes(original + b'\n')

    result, client = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': mutate}))
    assert result['decision'] == 'incomplete'
    assert len(client.requests) == 1  # No further execution against changed assets.
    assert result['jobs']['wrong-1']['report']['outcome'] == 'tests_complete'
    assert paths[resource].read_bytes() == original + b'\n'  # Do not rewrite evidence.


def test_replay_requires_finalized_whole_hidden_selection(challenge_bundle):
    x = challenge_bundle
    path = x['root'] / x['package'].task['grading_ref']['path']
    grading = deepcopy(x['package'].grading)
    grading.pop('authored_tests')
    grading.update(f2p_tests=[], p2p_tests=[ORIGINAL])
    path.write_bytes(encoded(grading))
    result, client = run_replay(x)
    assert result['decision'] == 'incomplete' and not client.requests
    assert 'classified' in result['error']['message']


def test_legal_alternative_and_wrong_repairs_execute_actual_local_whole_suite(challenge_bundle, tmp_path):
    from swe_grader.parsers import parse_junit

    x = challenge_bundle

    class LocalExecution(ClientDouble):
        def evaluate(self, request):
            job = super().evaluate(request)
            snapshot = self.snapshots[-1]
            run = tmp_path / ('local-' + str(len(self.requests)))
            subprocess.run(['git', 'clone', '-q', '--shared', str(x['repo']), str(run)], check=True, capture_output=True)
            git(run, 'reset', '--hard', snapshot.environment['base_commit'])
            for patch in [snapshot.patch, snapshot.hidden_patch]:
                subprocess.run(['git', 'apply', '--binary', '-'], cwd=run, input=patch, check=True, capture_output=True)
            selected = snapshot.grading['f2p_tests'] + snapshot.grading['p2p_tests']
            xml = tmp_path / ('local-' + str(len(self.requests)) + '.xml')
            process = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                *selected, '--junitxml=' + str(xml)], cwd=run, capture_output=True, timeout=30,
                env=dict(os.environ, PYTHONPATH=str(run), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                         PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0'))
            assert process.returncode in {0, 1}, process.stderr + process.stdout
            results = parse_junit(xml.read_bytes(), selected, strict=True)
            job['report'].update(tests=[dict(test_id=t, outcome=results[t]) for t in selected],
                                 success=all(v == 'pass' for v in results.values()))
            return job

    result, client = run_replay(x, client=LocalExecution(x['root']))
    assert result['decision'] == 'supported'
    assert all(result['variants'][name]['failed_test_ids'] == [HIDDEN] for name in ['wrong-1', 'wrong-2'])
    assert result['variants']['correct-1']['failed_test_ids'] == []
    assert len(client.requests) == 3


def test_counterevidence_survives_another_variants_infrastructure_failure(challenge_bundle):
    def offline(*_):
        raise ClientError('http_connection', 'injected offline')

    x = challenge_bundle
    result, client = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': all_pass, 'wrong-2': offline}))
    assert result['decision'] == 'incomplete'
    assert result['variants']['wrong-1']['reason'] == 'wrong_patch_passes'
    assert result['variants']['wrong-1']['decision'] == 'rejected'
    assert result['jobs']['wrong-1']['report']['success'] is True
    assert result['variants']['correct-1']['decision'] == 'supported'
    assert len(client.requests) == 3


@pytest.mark.parametrize('identity', ['job_binding', 'report_binding', 'patch_digest'])
def test_malformed_job_identity_is_incomplete(challenge_bundle, identity):
    def corrupt(job, *_):
        if identity == 'job_binding':
            job['binding'] = dict(job['binding'], attempt_id='different-attempt')
        elif identity == 'report_binding':
            job['report']['binding'] = dict(job['report']['binding'], attempt_id='different-attempt')
        else:
            job['report']['patch_sha256'] = 'f' * 64

    x = challenge_bundle
    result, _ = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': corrupt}))
    assert result['decision'] == 'incomplete'
    assert result['variants']['wrong-1']['error']['code'] == 'response_identity'
    assert 'wrong-1' in result['jobs']


def test_staged_patch_tampering_keeps_job_but_cannot_be_supported(challenge_bundle):
    def mutate(job, request, snapshot):
        Path(request['patch_ref']['path']).write_bytes(snapshot.patch + b'\n')

    x = challenge_bundle
    result, _ = run_replay(x, client=ClientDouble(x['root'], {'wrong-1': mutate}))
    assert result['decision'] == 'incomplete'
    assert result['variants']['wrong-1']['decision'] == 'incomplete'
    assert result['jobs']['wrong-1']['report']['tests'][0]['outcome'] == 'fail'


def test_binary_patch_and_quoted_space_filename_use_native_git_inventory(challenge_bundle):
    x = challenge_bundle
    (x['repo'] / 'lib/some data.bin').write_bytes(b'\x00\xff\xe9\x00')
    git(x['repo'], 'add', '-N', '--', 'lib/some data.bin')
    patch = git(x['repo'], 'diff', '--binary', '--', 'lib/some data.bin')
    assert b'GIT binary patch' in patch
    result, client = run_replay(x, files=dict(x['patches'], **{'wrong-1.patch': patch}))
    assert result['decision'] == 'supported'
    assert result['variants']['wrong-1']['changed_paths'] == ['lib/some data.bin']
    assert client.snapshots[0].patch == patch
    assert result['variants']['wrong-1']['patch_sha256'] == sha(patch)

"""Exact collection, single-flight admission, and evidence-bound source caches."""
import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from taskpilot.generation.source_check import SourceChecks, SourceCheckFailure, signature
from taskpilot.generation.source_probe import PROGRAM


def inputs():
    env = dict(schema_version=1, environment_id='source-env', revision=1,
        repository='https://github.com/org/repo', base_commit='b' * 40,
        image_ref='registry/image@sha256:' + '1' * 64, cwd='/testbed', initialization=[],
        test_runner=dict(framework='pytest', default_command='python -m pytest', result_parser='pytest-junit-v1'),
        existing_tests=dict(path='inventory.json', sha256='a' * 64),
        provenance=dict(source_dataset='pool', source_instance_id='source-1', preparation_run_id='test'))
    return env, dict(schema_version=1, tests=['tests/test_existing.py::test_existing'])


def passed_response(body):
    tests = body['inventory']['tests']
    return dict(check_version=1, key=body['key'], status='passed', code=None,
        preparation=dict(status='complete', after=dict(head=body['environment']['base_commit'])),
        collect=dict(ids=tests, collection_errors=[], exit_code=0),
        run=dict(collection_errors=[], exit_code=0,
                 reports=[dict(nodeid=t, when='call', outcome='passed', xfail=False) for t in tests]))


def test_concurrent_checks_are_deduplicated_and_persisted(tmp_path):
    env, inv = inputs()
    calls = []
    async def transport(endpoint, body):
        calls.append(body)
        await asyncio.sleep(.02)
        return passed_response(body)
    async def run():
        cache = SourceChecks(tmp_path, 'http://backend', dict(timeout_s=60, cpus=1, memory_mb=512), transport=transport)
        refs = await asyncio.gather(*(cache.ensure(env, inv) for _ in range(8)))
        assert refs == [refs[0]] * 8 and len(calls) == 1
        assert cache.summary()['cache_hits'] == 7
        restored = SourceChecks(tmp_path, 'http://backend', cache.execution, transport=transport)
        assert await restored.ensure(env, inv) == refs[0] and len(calls) == 1
        changed = deepcopy(inv); changed['tests'] = ['tests/test_existing.py::test_other']
        await cache.ensure(env, changed)
        assert len(calls) == 2
    asyncio.run(run())


@pytest.mark.parametrize('status', ['rejected', 'incomplete'])
def test_bad_source_is_cached_without_retry(tmp_path, status):
    env, inv = inputs()
    calls = []
    async def transport(endpoint, body):
        calls.append(body)
        return dict(check_version=1, key=body['key'], status=status, code='source_problem')
    async def run():
        cache = SourceChecks(tmp_path, 'http://backend', dict(timeout_s=60, cpus=1, memory_mb=512), transport=transport)
        for _ in range(3):
            with pytest.raises(SourceCheckFailure) as exc:
                await cache.ensure(env, inv)
            assert exc.value.error['kind'] == ('invalid_task' if status == 'rejected' else 'infra_error')
        assert len(calls) == 1
    asyncio.run(run())


def test_false_pass_and_transport_failure_cannot_admit_source(tmp_path):
    env, inv = inputs()
    async def transport(endpoint, body):
        response = passed_response(body)
        response['collect']['ids'] = []
        return response
    async def run():
        cache = SourceChecks(tmp_path, 'http://backend', dict(timeout_s=60, cpus=1, memory_mb=512), transport=transport)
        with pytest.raises(SourceCheckFailure) as exc:
            await cache.ensure(env, inv)
        assert exc.value.error['kind'] == 'infra_error'
        key = signature(env, inv, cache.execution)
        path = tmp_path/key/'record.json'
        record = json.loads(path.read_text()); record['status'] = 'passed'; path.write_text(json.dumps(record))
        restored = SourceChecks(tmp_path, 'http://backend', cache.execution, transport=transport)
        with pytest.raises(ValueError, match='disagrees'):
            await restored.ensure(env, inv)
    asyncio.run(run())


def test_signature_invalidates_all_execution_inputs_but_not_source_names():
    env, inv = inputs()
    budget = dict(timeout_s=60, cpus=1, memory_mb=512)
    base = signature(env, inv, budget)
    for key, value in [('base_commit', 'c'*40), ('image_ref', 'another-image'), ('cwd', '/repo'),
                       ('initialization', [dict(shell='bash', command='activate')])]:
        other = deepcopy(env); other[key] = value
        assert signature(other, inv, budget) != base
    other = deepcopy(env); other['environment_id'] = 'another-id'
    other['provenance']['source_instance_id'] = 'same-environment-different-source-name'
    assert signature(other, inv, budget) == base
    assert signature(env, inv, dict(budget, timeout_s=61)) != base


@pytest.mark.parametrize('case', ['passed', 'mismatch', 'failed', 'skip', 'xfail', 'import_error'])
def test_real_pytest_probe_checks_exact_ids_and_explicit_pass(tmp_path, case):
    repo = tmp_path/'repo'; (repo/'tests').mkdir(parents=True)
    test = 'def test_existing():\n    assert True\n'
    if case == 'failed': test = test.replace('assert True', 'assert False')
    if case in ('skip', 'xfail'): test = 'import pytest\n@pytest.mark.' + case + '\n' + test
    if case == 'import_error': test = 'import absent_dependency_for_source_fixture\n' + test
    (repo/'tests/test_existing.py').write_text(test)
    subprocess.run(['git','init','-q'],cwd=repo,check=True)
    subprocess.run(['git','add','.'],cwd=repo,check=True)
    subprocess.run(['git','-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','base'],cwd=repo,check=True)
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo).decode().strip()
    journal = tmp_path/'journal.json'
    journal.write_text(json.dumps(dict(status='complete',after=dict(head=head))))
    node = 'tests/test_existing.py::test_existing' if case != 'mismatch' else 'tests/test_existing.py::test_wrong'
    program = PROGRAM.replace('/tmp/taskpilot-environment-preparation.json',str(journal))
    result = subprocess.run([sys.executable,'-c',"import sys;exec(sys.stdin.read())"],cwd=repo,
        input=program+'\nmain('+repr(dict(base_commit=head,tests=[node]))+')\n',text=True,capture_output=True,check=True)
    report = json.loads(result.stdout)
    assert report['status'] == ('passed' if case == 'passed' else 'incomplete' if case == 'import_error' else 'rejected')
    if case == 'mismatch':
        assert report['missing_ids'] == [node] and report['run'] is None


def test_generator_route_uses_auth_and_does_not_invoke_model(monkeypatch):
    from types import SimpleNamespace as NS
    from taskpilot.adapters import source_check_server
    events = []
    class Handler:
        path = '/v1/source-environment-checks'
        def do_POST(self): events.append('model_route')
        def _authorized(self): return True
        def _read_payload(self): return dict(source='check')
        def _send_json(self, status, response): events.append((status,response))
    monkeypatch.setattr(source_check_server,'check',lambda body: dict(status='passed'))
    source_check_server.install(NS(_TrajectoryRequestHandler=Handler))
    h = Handler(); h.do_POST()
    assert events == [(200,dict(status='passed'))]
    events.clear(); h._authorized = lambda: False; h.do_POST()
    assert events[0][0] == 401
    events.clear(); h.path = '/v1/trajectory_rollouts'; h.do_POST()
    assert events == ['model_route']


def test_interrupted_check_does_not_replay_http(tmp_path):
    env, inv = inputs()
    async def transport(*args):
        pytest.fail('Uncertain previous check must not be replayed')
    async def run():
        cache = SourceChecks(tmp_path, 'http://backend', dict(timeout_s=60, cpus=1, memory_mb=512), transport=transport)
        key = signature(env, inv, cache.execution)
        folder = tmp_path/key; folder.mkdir()
        (folder/'request.json').write_text('{}')
        with pytest.raises(SourceCheckFailure) as exc:
            await cache.ensure(env, inv)
        assert exc.value.error['code'] == 'source_check_interrupted'
        assert cache.remote_calls == 0
    asyncio.run(run())


@pytest.mark.parametrize('cleanup_ok', [True, False])
def test_backend_holds_container_until_cleanup_and_transfers_probe_on_stdin(monkeypatch, cleanup_ok):
    from types import SimpleNamespace as NS
    from taskpilot.adapters import source_check_server
    env, inv = inputs()
    execution = dict(timeout_s=60, cpus=2, memory_mb=4096)
    body = dict(check_version=1, key=signature(env, inv, execution), environment=env, inventory=inv, execution=execution)
    events = []
    class Docker:
        _container_id = 'fixture-id'
        _docker_exe = 'fixture-docker'
        def execute(self, command, **kwargs):
            assert len(command) < 200 and inv['tests'][0] in kwargs['stdin_data']
            events.append('probe')
            return dict(returncode=0,output=json.dumps(passed_response(body)))
        def cleanup(self, **kwargs):
            assert kwargs['force_remove']; events.append('cleanup')
        def wait_for_cleanup(self, **kwargs):
            assert kwargs['timeout'] is None
            events.append('wait'); return cleanup_ok
    def create(kind, image, cwd, timeout, **kwargs):
        assert kind == 'docker' and image == env['image_ref']
        config = kwargs['container_config']
        assert config['container_cpu'] == 2 and config['preserve_image_home']
        assert not config['docker_persist_across_processes']
        events.append('create'); return Docker()
    monkeypatch.setitem(sys.modules, 'tools.terminal_tool', NS(
        _create_environment=create, _get_env_config=lambda: dict(env_type='docker')))
    actual_run = subprocess.run
    def run(args, **kwargs):
        if args[0] == 'fixture-docker':
            events.append('verify_removal'); return NS(returncode=0,stdout='')
        return actual_run(args, **kwargs)
    monkeypatch.setattr(source_check_server.subprocess,'run',run)
    report = source_check_server.check(body)
    assert report['status'] == ('passed' if cleanup_ok else 'incomplete')
    assert events[:4] == ['create','probe','cleanup','wait']


# Import the established fixtures; only source admission is replaced here.
from test_generation import author, make_config
from test_refinement import round_setup


def test_generation_rejects_source_before_any_teacher_or_validator_call(author, tmp_path, monkeypatch):
    from taskpilot.generation.pipeline import prepare, run
    _, _, params = author
    config = make_config(tmp_path, params)
    root = tmp_path/'pipeline'
    prepare(config, root)
    stop = asyncio.Event()
    async def rejected(endpoint, body):
        stop.set()
        return dict(check_version=1,key=body['key'],status='rejected',code='source_p2p_inventory_mismatch')
    async def forbidden(*args):
        pytest.fail('Bad source must not reach teacher or task validation')
    monkeypatch.setattr('taskpilot.generation.source_check.check_remote',rejected)
    result = asyncio.run(run(config,root,transport=forbidden,validator=forbidden,stop_event=stop))
    assert result['generation_calls'] == 0 and not result['validated']
    assert result['source_preflight']['remote_calls'] == 1
    assert all(r['error']['code']=='source_p2p_inventory_mismatch' for r in result['results'])


def test_round_source_rejection_uses_no_generation_or_rollout_budget(round_setup, monkeypatch):
    x = round_setup
    async def rejected(endpoint, body):
        return dict(check_version=1,key=body['key'],status='rejected',code='source_p2p_inventory_mismatch')
    monkeypatch.setattr('taskpilot.generation.source_check.check_remote',rejected)
    result = x['execute'](initial=3)
    assert result['initial_tasks'] >= 3 and result['generation_calls'] == result['rollouts_dispatched'] == 0
    assert result['stop_reason'] == 'operator_stopped'
    assert result['rollouts_dispatched'] == 0 and not x['calls'] and not x['validations']
    assert result['source_preflight']['remote_calls'] == 1
    assert all(not r.requests for r in x['runtime_instances'])


@pytest.fixture(autouse=True)
def offline_task_images(monkeypatch):
    from taskpilot.adapters.task_images import ImageTasks
    monkeypatch.setattr(ImageTasks, 'request', lambda *args: {})

"""Offline issue-first acceptance, not precomputed host success receipts.

Only model/terminal, source-check and image/runtime boundaries are injected.
Native Hermes submission, role collectors, quality witness replay and N8
calibration remain real. Local Git is not a claim of Docker read-only mounts.
"""
import asyncio
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
from types import SimpleNamespace
import uuid

import httpx
from openai import OpenAI
import pytest

hermes = pytest.importorskip("trajectory_server")
from taskpilot.adapters.generator_server import install
from taskpilot.adapters.http_grader import HTTPGrader as RealHTTPGrader
from taskpilot.adapters.interfaces import RolloutResult
from taskpilot.generation.environments import encoded
from taskpilot.generation.round import prepare
from taskpilot.contracts import load_task_package
from test_generation import author, git
from test_refinement import round_setup, run_stopped
from test_quality import configure_round
from test_next_v2_config import issue_pipeline
from swe_grader.authored_tests import check_collection, collection_command
from swe_grader.parsers import parse_junit
from swe_grader.protocol import binding, check_job, check_request
from swe_grader.resources import ResourceLoader


HIDDEN = 'tests/test_taskpilot_new.py::test_new'
CONTROL = 'tests/test_taskpilot_new.py::test_control'
ORIGINAL = 'tests/test_existing.py::test_existing'


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('Offline end-to-end test attempted a live connection')
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket.socket, 'connect_ex', forbidden)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path/'hermes-home'))
    monkeypatch.setenv('GIT_CONFIG_GLOBAL', '/dev/null')
    monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
    original = subprocess.Popen
    def local_only(args, *values, **kwargs):
        assert not kwargs.get('shell'), 'No shell/process service boundary in this fixture'
        assert Path(str(args[0])).name in {'git', 'python', 'python3', Path(sys.executable).name}
        return original(args, *values, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', local_only)


class LocalExecution:
    """Client transport double; every test result comes from real Git and pytest."""
    def __init__(self, source, allowed_root, executions, run_id, fault=None):
        self.source, self.root, self.executions = source, allowed_root, executions
        self.fault = fault
        self.calls = []
        # Use the actual production round layout scope. Treating the outer run
        # as a bundle root would resolve bundle-relative inventories incorrectly.
        self.loader = ResourceLoader(scopes=[dict(root=str(allowed_root/'candidates'),
            run_id=run_id, layout='taskpilot_round', max_revisions=2)])

    def evaluate(self, request):
        check_request(request)
        snapshot = self.loader.load(request)
        identity = uuid.uuid4().hex
        directory = self.root/'local-grading'/identity
        directory.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '-q', '--no-local', str(self.source), str(directory)],
                       check=True, capture_output=True)
        git(directory, 'reset', '--hard', snapshot.environment['base_commit'])
        for patch in (snapshot.patch, snapshot.hidden_patch):
            if patch:
                subprocess.run(['git', 'apply', '--binary', '-'], cwd=directory, input=patch,
                               check=True, capture_output=True)
        environment = dict(os.environ, PYTHONPATH=str(directory), PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
            PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0')
        inventory_path = directory/'authored-inventory.json'
        collect = shlex.split(collection_command(snapshot.grading['hidden_test_files'], str(inventory_path)))
        collect[0] = sys.executable
        process = subprocess.run(collect, cwd=directory, env=environment, capture_output=True, timeout=30)
        assert process.returncode == 0, process.stderr + process.stdout
        authored = check_collection(snapshot.grading, json.loads(inventory_path.read_text()))
        fixed = [test for test in snapshot.grading['p2p_tests'] if test not in authored]
        selected = authored + fixed
        junit = directory/'whole-suite.xml'
        process = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
            *snapshot.grading['hidden_test_files'], *fixed, '--junitxml='+str(junit)],
            cwd=directory, env=environment, capture_output=True, timeout=30)
        assert process.returncode in (0, 1), process.stderr + process.stdout
        outcomes = parse_junit(junit.read_bytes(), selected, strict=True)
        tests = [dict(test_id=test, outcome=outcomes[test]) for test in selected]
        job = dict(schema_version=1, job_id='local-'+identity, binding=binding(request),
            state='completed', report=dict(schema_version=1, job_id='local-'+identity,
            binding=binding(request), execution=request['execution'],
            patch_sha256=None if request['patch_ref'] is None else request['patch_ref']['sha256'],
            tests=tests, logs=[], error=None, outcome='tests_complete',
            success=all(row['outcome'] == 'pass' for row in tests)))
        check_job(job, request)
        self.calls.append(dict(request_id=identity, status=202))
        self.executions.append(dict(request=deepcopy(request), job=deepcopy(job),
            pytest_returncode=process.returncode, hidden_inventory=authored, junit=junit))
        if self.fault == 'validation_infra' and snapshot.patch is None:
            # Real baseline tests ran, but their response was lost. This is an
            # infrastructure failure, not a model failure or a scored attempt.
            raise ConnectionError('Injected local baseline response loss')
        return job


def model_reply(name=None, *, content=''):
    calls = [] if name is None else [dict(id=uuid.uuid4().hex, type='function',
        function=dict(name=name, arguments='{"command":"write-artifacts"}' if name == 'terminal' else '{}'))]
    return dict(id='offline', object='chat.completion', created=0, model='offline',
        choices=[dict(index=0, finish_reason='tool_calls' if calls else 'stop',
                      message=dict(role='assistant', content=content, tool_calls=calls))],
        usage=dict(prompt_tokens=10, completion_tokens=4, total_tokens=14))


@pytest.fixture
def scenario(round_setup, monkeypatch, tmp_path):
    x = round_setup
    # round_setup is useful configuration/Git setup, but its fake grader and fake
    # patch/runtime/validation must never participate in this integration test.
    monkeypatch.setattr('taskpilot.adapters.http_grader.HTTPGrader', RealHTTPGrader)
    config = configure_round(x)
    config['data_pipeline'] = issue_pipeline(tmp_path)
    config['generation'].pop('prompts', None)
    generation = json.loads(x['gen_path'].read_bytes())
    generation['generation']['prompt_ref'] = config['data_pipeline']['prompts']['issue']
    x['gen_path'].write_bytes(encoded(generation))
    config['quality']['prompts'].pop('repair', None)
    config['quality'].update(max_repairs=0, post_review_enabled=False, refinement_check_enabled=False)
    config['refinement']['max_revisions'] = 1
    config['admission'].update(target_task_count=1, success_counts=[4])
    config['ramp'] = dict(initial=1, tick_seconds=300, batch=1, batch_seconds=0, step=30, slow_step=10)
    x['run_path'].write_bytes(encoded(config))
    # A second authored test is baseline-P2P and remains in every full-suite
    # validation/calibration execution, alongside the original repository P2P.
    (x['repo']/'tests/test_taskpilot_new.py').write_text(
        'def test_new():\n    from lib import value\n    assert value == 2\n\n'
        'def test_control():\n    from lib import value\n    assert isinstance(value, int)\n')
    gold = git(x['repo'], 'diff', '--binary', x['params']['base_commit'], '--', 'lib/__init__.py')
    patches = dict(gold=gold, wrong1=gold.replace(b'+value = 2', b'+value = 0'))
    state = SimpleNamespace(x=x, config=config, patches=patches, fault=None, requests=[],
        traces=[], captures=[], executions=[], runtime_requests=[], envs={}, clients=[], health_probes=[], snapshots={}, end_reasons={})
    state.rewrites = []
    async def rewrite_transport(settings, body, request_id):
        assert set(body['messages'][1]) == {'role', 'content'}
        assert len(body['messages']) == 2 and 'tools' not in body
        assert 'A private author rationale.' not in json.dumps(body)
        state.rewrites.append(deepcopy(body))
        if state.fault == 'rewrite_truncated':
            response = model_reply(content='Partial output')
            response['choices'][0]['finish_reason'] = 'length'
            return response
        # Controlled text edit; no new requirements or implementation material.
        return model_reply(content='# Public behavior\n\n' + body['messages'][1]['content'])
    monkeypatch.setattr('taskpilot.generation.issue_rewrite.send', rewrite_transport)
    monkeypatch.setattr('swe_grader.client.GraderClient', lambda *args, **kwargs:
        LocalExecution(x['repo'], x['output'], state.executions, config['run_id'], state.fault))

    class Runtime:
        def ensure_ready(self):
            pass
        async def rollout(self, request):
            state.runtime_requests.append(request)
            folder = x['output']/'solver-local'/request.attempt_id
            folder.mkdir(parents=True)
            trace = folder/'trace.json'
            reason = state.end_reasons.get(request.seed, 'final')
            trace.write_bytes(encoded(dict(results=[dict(task_id=request.attempt_id,
                end_reason=reason, metadata=dict(messages=[dict(role='user', content=request.solver_input['prompt']),
                dict(role='assistant', content='Submitted local fixture repair.')]))])))
            patch = folder/'solver.patch'
            patch.write_bytes(patches['gold' if request.seed < 46 else 'wrong1'])
            return RolloutResult(trace, patch, reason, None)
    state.runtime = Runtime()

    def role_files(spec):
        context, role = spec['context'], spec['role']
        if role == 'issue':
            statement = b'  Expose value two.\r\nPreserve the scalar public API.\n'
            if state.fault == 'solution_disclosure':
                statement += b'The root cause is the stale constant in lib/__init__.py; set value to 2.\n'
            return {'problem_statement.md': statement,
                'issue.json': encoded(dict(category='feature_request', rationale='A private author rationale.'))}
        if role == 'tests':
            decision = state.fault if state.fault in {'solution_disclosure', 'underspecified', 'uncertain'} else 'accept'
            value = dict(hidden_test_files=['tests/test_taskpilot_new.py'] if decision == 'accept' else [],
                requirements_coverage=[dict(requirement='Expose value two.', tests=[HIDDEN, CONTROL])] if decision == 'accept' else [],
                issue_assessment=dict(decision=decision, reason='The public contract has been checked.',
                    quotes=['The root cause is the stale constant in lib/__init__.py; set value to 2.']
                    if decision == 'solution_disclosure' else []))
            if 'counterexample_file' in context:
                regression = context['counterexample_file']
                value['hidden_test_files'].append(regression)
                value['requirements_coverage'].append(dict(requirement='Preserve the scalar value two.',
                    tests=[regression + '::test_required_value_regression']))
            return {'tests.json': encoded(value)}
        if role == 'gold':
            return {'gold.json': encoded(dict(implementation_files=['lib/__init__.py'],
                repair_explanation='A private gold explanation.'))}
        assert role == 'quality'
        index = context['statement_index']
        cid = next(p['statement_id'] for s in index['statements'] if s['source'] == 'current' for p in s['paragraphs'])
        review = dict(verdict='clean', requirements=[dict(statement_id=cid, explanation='Explicit module result requirement.')], findings=[])
        result = {}
        if state.fault == 'test_gap_repair' and context['binding']['task_revision'] == 1:
            # A controlled redundant witness of already-required public behavior,
            # not a claim that this fixture establishes a semantic quality gap.
            review.update(verdict='defect', counterexample=True, findings=[dict(kind='test_gap', statement_id=cid,
                explanation='Preserve an independent scalar-value regression.', expected='Integer two.', actual='No independent witness file.')])
            result['counterexample.py'] = (
                b'def test_required_value_regression():\n'
                b'    from lib import value\n'
                b'    assert isinstance(value, int) and value == 2\n')
        elif state.fault == 'true_unfinished':
            # The model declares a witness but fails to produce it; native submit
            # remains recoverably incomplete rather than fabricating acceptance.
            review.update(verdict='defect', counterexample=True, findings=[dict(kind='test_gap', statement_id=cid,
                explanation='Unfinished evidence.', expected='Required behavior.', actual='Not established.')])
        result['review.json'] = encoded(review)
        return result

    class LocalEnvironment:
        def __init__(self, body, episode):
            self.body, self.episode = body, episode
            self.task = body['tasks'][0]
            self.spec = body['artifact_submission']
            role = self.spec['role']
            self.inputs = {}
            if role in {'issue', 'tests', 'gold'}:
                inputs = Path(self.task['docker_volumes'][0].split(':/taskpilot-input:ro')[0])
                captured = {path.name: path.read_bytes() for path in inputs.iterdir()}
                self.inputs = captured
                if role not in state.snapshots:
                    state.snapshots[role] = captured
                expected = {'base.json'} if role == 'issue' else {'base.json', 'problem_statement.md', 'issue.json'}
                if 'previous.patch' in captured:
                    assert role == 'tests'
                    expected |= {'previous.patch', 'previous.json', 'repair-requirements.json',
                                 'counterexample.py', 'counterexample.json'}
                    assert self.task['docker_init_command'].count('git apply') == 1
                    assert 'git apply --binary /taskpilot-input/previous.patch' in self.task['docker_init_command']
                else:
                    assert 'git apply' not in self.task['docker_init_command']
                assert set(captured) == expected | {'input-manifest.json'}
                assert b'A private author rationale.' not in b''.join(captured.values())
                assert b'A private gold explanation.' not in b''.join(captured.values())
                assert not {'implementation.patch', 'hidden-tests.patch', 'candidate.json', 'trace.json'} & set(captured)
                if role != 'issue':
                    binding = self.spec['context']['binding']
                    assert set(binding) == {'task_id', 'revision', 'statement_sha256', 'base_commit'}
                    assert json.loads(captured['issue.json']) == binding
                    assert hashlib.sha256(captured['problem_statement.md']).hexdigest() == binding['statement_sha256']
                    assert self.spec['context']['problem_statement'].encode() == captured['problem_statement.md']
                    assert HIDDEN not in json.dumps(self.spec['context'])
            self.root = tmp_path/'teacher-local'/episode
            self.repo, self.output = self.root/'repo', self.root/'output'
            self.root.mkdir(parents=True)
            self.output.mkdir()
            subprocess.run(['git', 'clone', '-q', '--no-local', str(x['repo']), str(self.repo)], check=True, capture_output=True)
            git(self.repo, 'reset', '--hard', x['params']['base_commit'])
            if 'previous.patch' in self.inputs:
                # Emulate only the explicitly supplied writer-owned bootstrap;
                # never apply a sibling implementation or combined parent bundle.
                subprocess.run(['git', 'apply', '--binary', '-'], cwd=self.repo,
                    input=self.inputs['previous.patch'], check=True, capture_output=True)
                assert (self.repo/'lib/__init__.py').read_bytes() == b'value = 1\n'
            self.files = role_files(self.spec)
            self.calls = 0
        def write_files(self):
            for name, raw in self.files.items():
                (self.output/name).write_bytes(raw)
            if self.spec['role'] == 'gold':
                (self.repo/'lib/__init__.py').write_text('value = 2\n')
            elif self.spec['role'] == 'tests' and state.fault not in {'solution_disclosure', 'underspecified', 'uncertain'}:
                original_hidden = (x['repo']/'tests/test_taskpilot_new.py').read_bytes()
                if 'previous.patch' in self.inputs:
                    assert (self.repo/'tests/test_taskpilot_new.py').read_bytes() == original_hidden
                    path = json.loads(self.inputs['counterexample.json'])['test_file']
                    assert path == self.spec['context']['counterexample_file']
                    assert hashlib.sha256(self.inputs['counterexample.py']).hexdigest() == self.spec['context']['counterexample_sha256']
                    target = self.repo/path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(self.inputs['counterexample.py'])
                else:
                    (self.repo/'tests/test_taskpilot_new.py').write_bytes(original_hidden)
        def execute(self, command, **kwargs):
            assert command == self.task['patch_export']['command']
            assert kwargs['stdin_data'] == self.task['patch_export']['stdin_data']
            assert kwargs['cwd'] == self.task['cwd'] and kwargs['timeout'] == self.body['command_timeout']
            assert kwargs['bounded_capture'] is False and kwargs['require_complete_output'] is True
            request = json.loads(kwargs['stdin_data'])
            parameters = request['parameters']
            parameters.update(cwd=str(self.repo), artifact_directory=str(self.output))
            if parameters.get('input_directory'):
                assert parameters['require_readonly_mount'] is True  # Actual production request must be strict.
                assert self.task['docker_volumes'][0].endswith(':/taskpilot-input:ro')
                parameters['input_directory'] = self.task['docker_volumes'][0].split(':/taskpilot-input:ro')[0]
                parameters['require_readonly_mount'] = False  # Explicit local-only fixture; never fake a mount receipt.
            args = shlex.split(command)
            assert args[1:3] == ['-I', '-c']
            result = subprocess.run([sys.executable, *args[1:]], input=json.dumps(request).encode(),
                cwd=self.repo, capture_output=True, timeout=30,
                env=dict(os.environ, PYTHONPATH='', CUDA_VISIBLE_DEVICES='', RAY_ENABLE_AUTO_CONNECT='0'))
            self.calls += 1
            state.captures.append(dict(episode=self.episode, role=self.spec['role'],
                output=result.stdout, returncode=result.returncode))
            return dict(returncode=result.returncode, output=result.stdout.decode(),
                        error=result.stderr.decode() if result.returncode else '', output_complete=True)

    def fake_client(settings):
        env = state.envs[settings['model']]
        replies = [model_reply('terminal'), model_reply('submit_artifacts')]
        if state.fault == 'missing_submit' and env.spec['role'] == 'issue':
            replies[-1] = model_reply(content='{"status":"ready_for_export"}')
        elif state.fault == 'true_unfinished' and env.spec['role'] == 'quality':
            replies.append(model_reply(content='Unable to finish the artifacts.'))
        def handle(request):
            assert state.health_probes, 'Capability must be checked before the first model RPC'
            assert request.url.path == '/v1/chat/completions'
            state.requests.append(dict(episode=env.episode, role=env.spec['role'], body=json.loads(request.content)))
            return httpx.Response(200, json=replies.pop(0))
        api = OpenAI(base_url='http://offline/v1', api_key='EMPTY', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handle)))
        state.clients.append(api)
        return api

    # The production adapter's real installation registers the stateless
    # validator and active-process wrapper. The facade omits HTTP handlers, so
    # installing it neither starts a service nor creates any image owner/store.
    facade = SimpleNamespace(_build_config=hermes._build_config, _openai_client=fake_client,
        _run_patch_export=hermes._run_patch_export, ARTIFACT_SUBMISSION_PROTOCOLS=hermes.ARTIFACT_SUBMISSION_PROTOCOLS)
    install(facade)
    for name in ('_build_config', '_openai_client', '_run_patch_export', '_artifact_submission_validator'):
        monkeypatch.setattr(hermes, name, getattr(facade, name))
    monkeypatch.setattr(hermes, 'get_tool_definitions', lambda **kwargs: [dict(type='function', function=dict(
        name='terminal', description='Write fixture artifacts', parameters=dict(type='object', properties=dict(command=dict(type='string')))))])
    monkeypatch.setattr(hermes, '_register_task_environment', lambda *args: None)
    monkeypatch.setattr(hermes, '_cleanup_task_environment', lambda *args: None)
    import tools.terminal_tool as terminal
    monkeypatch.setattr(terminal, 'get_active_env', lambda task_id: state.envs[task_id])
    def execute(name, arguments, **kwargs):
        assert name == 'terminal' and arguments == dict(command='write-artifacts')
        state.envs[kwargs['task_id']].write_files()
        return json.dumps(dict(exit_code=0, output='fixture artifacts written'))
    monkeypatch.setattr(hermes, 'handle_function_call', execute)

    async def transport(author_config, body, episode):
        assert body['artifact_submission']['version'] == 2
        env = LocalEnvironment(body, episode)
        body = deepcopy(body)
        body['model'] = episode
        settings = hermes._build_config(body)
        state.envs[episode] = env
        from taskpilot.async_io import run_blocking
        result = await run_blocking(hermes._run_openai_tool_rollout, 0, body['tasks'][0], settings)
        response = dict(results=[result])
        state.traces.append(dict(episode=episode, role=env.spec['role'], response=response))
        return response
    def capabilities(*args):
        value = dict(artifact_submission_protocols=[2], generation_workflows=dict(issue_first=1))
        state.health_probes.append(value)
        return value
    transport.capabilities = capabilities
    state.transport = transport
    def run(fault=None, *, shallow=False):
        state.fault = fault
        if fault == 'test_gap_repair':
            config['quality']['max_repairs'] = 1
            config['refinement']['max_revisions'] = 2
            x['run_path'].write_bytes(encoded(config))
        if shallow:
            # A real local shallow clone owns its objects; no remote/network.
            source = tmp_path/'shallow-source'
            subprocess.run(['git', 'clone', '-q', '--depth=1', 'file://'+str(x['repo']), str(source)],
                           check=True, capture_output=True)
            assert (source/'.git/shallow').is_file()
            x['repo'] = source
            # Author-written files are independent of Git object ownership.
            (source/'tests/test_taskpilot_new.py').write_text(
                'def test_new():\n    from lib import value\n    assert value == 2\n\n'
                'def test_control():\n    from lib import value\n    assert isinstance(value, int)\n')
        prepare(x['gen_path'], x['run_path'], x['output'], selection_seed=17)
        return asyncio.run(asyncio.wait_for(run_stopped(x['gen_path'], x['run_path'], x['output'],
            after=1, runtime=state.runtime, transport=transport), timeout=120))
    state.run = run
    yield state
    for api in state.clients:
        api.close()


@pytest.mark.parametrize('shallow', [False, True])
def test_native_submission_to_real_quality_and_eight_attempt_selection(scenario, shallow):
    state = scenario
    result = state.run(shallow=shallow)
    assert result['target_met'] and len(result['selected']) == 1, json.dumps(result, indent=2)
    assert len(state.runtime_requests) == result['rollouts_dispatched'] == 8
    selected = result['selected'][0]
    folder = Path(selected['bundle_root']).parent
    package = load_task_package(Path(selected['bundle_root']), selected['task_path'])
    assert set(package.grading['authored_tests']) == {HIDDEN, CONTROL}
    assert set(package.grading['p2p_tests']) == {CONTROL, ORIGINAL}
    summary = next(Path(selected['bundle_root']).glob('calibration/*/summary.json'))
    record = json.loads(summary.read_text())
    assert (record['N'], record['valid_attempts'], record['successes'], record['admission']) == (8, 8, 4, 'admitted')
    assert len(record['attempts']) == 8
    assert len(state.executions) == 10  # Real baseline + gold + 8 calibration, no learning variants.
    assert not any('-repair-' in row['request']['attempt_id'] for row in state.executions)
    assert not list(folder.rglob('learning-demand.json'))
    assert all({t['test_id'] for t in row['job']['report']['tests']} == {HIDDEN, CONTROL, ORIGINAL}
               for row in state.executions)
    assert {row['role'] for row in state.traces} == {'issue', 'tests', 'gold', 'quality'}
    assert all(row['response']['results'][0]['metadata']['artifact_submission']['status'] == 'accepted' for row in state.traces)
    assert len(state.captures) == len(state.traces) == 4
    assert (state.x['output']/'selected'/f"{selected['task_id']}.json").is_file()
    composition = json.loads((folder/'data-pipeline/composition.json').read_text())
    assert composition['assessment']['decision'] == 'accept'
    assert set(composition['submissions']) == {'issue', 'tests', 'gold'}
    assert len(state.rewrites) == 1
    assert result['rewrite_calls'] == 1
    assert composition['rewrite']['status'] == 'success'
    assert composition['rewrite']['source_statement_sha256'] != composition['binding']['statement_sha256']
    assert composition['rewrite']['statement_sha256'] == composition['binding']['statement_sha256']
    assert composition['binding']['base_commit'] == state.x['params']['base_commit']
    assert state.snapshots['tests'] == state.snapshots['gold']
    assert (folder/'export/problem_statement.md').read_bytes() == state.snapshots['tests']['problem_statement.md']
    # Every teacher owns a distinct baseline checkout. Issue never edits it;
    # writers cannot see sibling changes even though both execute in one round.
    environments = {env.spec['role']: env for env in state.envs.values()}
    assert len({str(env.repo) for env in environments.values()}) == 4
    assert not git(environments['issue'].repo, 'status', '--porcelain').strip()
    assert (environments['tests'].repo/'lib/__init__.py').read_bytes() == b'value = 1\n'
    assert not (environments['gold'].repo/'tests/test_taskpilot_new.py').exists()
    # The local review collector reports actual fixture mode, not a fake mount.
    for capture in state.captures:
        if capture['role'] == 'quality':
            assert json.loads(capture['output'])['input_access']['readonly_mount'] is False


@pytest.mark.parametrize('final_successes', [1, 2, 4])
def test_mixed_admission_after_native_quality_and_real_grading(scenario, final_successes):
    state = scenario
    state.config['admission'].update(success_counts=[2, 3, 4, 5], min_final_successes=2)
    state.end_reasons = {seed: 'max_turns' for seed in range(42, 46-final_successes)}
    state.x['run_path'].write_bytes(encoded(state.config))
    result = state.run()
    assert bool(result['selected']) == (final_successes >= 2), json.dumps(result, indent=2)
    summary_path = next(state.x['output'].glob('candidates/*/initial/bundle/calibration/*/summary.json'))
    record = json.loads(summary_path.read_bytes())
    assert (record['N'], record['valid_attempts'], record['successes']) == (8, 8, 4)
    assert (record['final_successes'], record['truncated_successes']) == (final_successes, 4-final_successes)
    assert record['admission'] == ('admitted' if final_successes >= 2 else 'refinement_required')
    assert len(state.runtime_requests) == result['rollouts_dispatched'] == 8
    assert len(state.executions) == 10
    assert {row['role'] for row in state.traces} == {'issue', 'tests', 'gold', 'quality'}


@pytest.mark.parametrize('fault', ['missing_submit', 'true_unfinished', 'solution_disclosure', 'underspecified', 'uncertain', 'validation_infra', 'rewrite_truncated'])
def test_unsubmitted_unfinished_or_counterevidence_never_enters_calibration(scenario, fault):
    state = scenario
    result = state.run(fault)
    assert not result['target_met'] and not result['selected']
    assert result['rollouts_dispatched'] == 0 and not state.runtime_requests
    assert not list(state.x['output'].glob('selected/*.json'))
    if fault == 'missing_submit':
        assert not state.executions and not state.captures
        assert state.traces[0]['response']['results'][0]['metadata']['artifact_submission']['status'] == 'not_submitted'
    elif fault == 'rewrite_truncated':
        assert len(state.rewrites) == 1
        assert {row['role'] for row in state.traces} == {'issue'}
        assert not state.executions and result['results'][0]['error']['phase'] == 'rewrite'
        assert not list(state.x['output'].glob('candidates/*/initial/data-pipeline/frozen-issue'))
    elif fault == 'true_unfinished':
        final = state.traces[-1]['response']['results'][0]
        assert not final['completed'] and final['partial']
        attempt = final['metadata']['artifact_submission_attempts'][0]
        assert attempt['patch_export']['passed'] is True and attempt['verdict']['accepted'] is False
        assert attempt['verdict']['recoverable'] is True
    elif fault in {'solution_disclosure', 'underspecified', 'uncertain'}:
        assessment = next(state.x['output'].glob('candidates/*/initial/data-pipeline/tests/export/tests.json'))
        assert json.loads(assessment.read_text())['issue_assessment']['decision'] == fault
        assert not state.executions
        # Rejection still drains the independent gold request and its native submit.
        assert {row['role'] for row in state.traces} == {'issue', 'tests', 'gold'}
    else:
        assert fault == 'validation_infra'
        assert any(row['request']['patch_ref'] is None for row in state.executions)
        assert not any(row['role'] == 'quality' for row in state.traces)
        assert result['results'][0]['error']['kind'] == 'infra_error'


def test_q1_test_gap_repairs_through_real_revision_archive_and_regression(scenario):
    from taskpilot.contracts.bundle import _artifact
    from taskpilot.generation.quality_repair import _hidden

    state = scenario
    result = state.run('test_gap_repair')
    assert len(state.rewrites) == 1  # Repair reuses the already frozen public issue.
    assert result['target_met'] and len(result['selected']) == 1, json.dumps(result, indent=2)
    selected = result['selected'][0]
    folder = Path(selected['bundle_root']).parent
    initial = folder.parent.parent/'initial'
    assert folder.name == 'r2'
    original_path = result['results'][0]['revisions'][0]['task_path']
    original = load_task_package(initial/'bundle', original_path)
    repaired = load_task_package(folder/'bundle', selected['task_path'])
    assert original.task['revision'] == 1 and repaired.task['revision'] == 2
    assert repaired.task['problem_statement'].encode() == original.task['problem_statement'].encode()
    assert (folder/'export/problem_statement.md').read_bytes() == (initial/'export/problem_statement.md').read_bytes()
    assert _artifact(folder/'bundle', repaired.gold['patch']).read_bytes() == _artifact(initial/'bundle', original.gold['patch']).read_bytes()

    writer = next(env for env in state.envs.values()
        if env.spec['role'] == 'tests' and env.spec['context']['binding']['revision'] == 2)
    regression_file = json.loads(writer.inputs['counterexample.json'])['test_file']
    witness = writer.inputs['counterexample.py']
    assert writer.inputs['previous.patch'] == _artifact(initial/'bundle', original.grading['hidden_test_patch']).read_bytes()
    assert (writer.repo/regression_file).read_bytes() == witness
    assert (writer.repo/'lib/__init__.py').read_bytes() == b'value = 1\n'
    assert not any(env.spec['role'] == 'gold' and env.spec['context']['binding']['revision'] == 2
                   for env in state.envs.values())
    old_hidden = _hidden(writer.inputs['previous.patch'], original.grading['hidden_test_files'])
    new_hidden = _hidden(_artifact(folder/'bundle', repaired.grading['hidden_test_patch']).read_bytes(),
                         repaired.grading['hidden_test_files'])
    assert all(new_hidden[name] == raw for name, raw in old_hidden.items())
    assert new_hidden[regression_file] == witness

    # These are real canonical quality replay receipts, not a stubbed repairable gate.
    before = json.loads((initial/'quality/pre_review-replay.json').read_bytes())
    after = json.loads((folder/'quality/repair-regression-replay.json').read_bytes())
    assert before['status'] == after['status'] == 'complete'
    assert before['supported_test_gap'] is True and before['gold_failed'] is False
    assert after['gold_failed'] is False
    assert before['observations']['baseline'] == ['fail'] and before['observations']['gold'] == ['pass']
    assert after['observations']['baseline'] == ['fail'] and after['observations']['gold'] == ['pass']
    prompt = folder/'data-pipeline/tests/prompt.json'
    assert prompt.is_file()
    assert (folder/'bundle/quality-repair/prompt.json').read_bytes() == prompt.read_bytes()
    assert any(ref['path'] == 'quality-repair/prompt.json' for ref in repaired.provenance['records'])
    assert json.loads(prompt.read_bytes())['prompt_version'].startswith('issue-first-tests-')

    summary = json.loads(next((folder/'bundle').glob('calibration/*/summary.json')).read_bytes())
    assert (summary['N'], summary['valid_attempts'], summary['successes'], summary['admission']) == (8, 8, 4, 'admitted')
    assert len(state.runtime_requests) == result['rollouts_dispatched'] == 8
    assert len(state.executions) == 16  # Two validations, witness replay, regression replay, N8.
    assert {row['role'] for row in state.traces} == {'issue', 'tests', 'gold', 'quality'}
    assert len([row for row in state.traces if row['role'] == 'tests']) == 2
    assert len([row for row in state.traces if row['role'] == 'gold']) == 1
    assert not list(folder.rglob('learning-demand.json'))

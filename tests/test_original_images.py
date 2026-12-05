"""TaskPilot uses original repositories without importing RL sandbox code."""
import asyncio
import builtins
from copy import deepcopy
import json
import os
import shlex
import subprocess
from types import SimpleNamespace as NS

import pytest

from test_generation import author, git, make_config
from test_quality_repair import repair
from taskpilot.adapters import teacher_hermes, molt_runtime
from taskpilot.adapters.task_images import ImageTasks, ImageError, install
from taskpilot.contracts import solver_row
from taskpilot.generation import quality_repair
from taskpilot.generation.config import load_config


@pytest.fixture(autouse=True)
def no_rl_sandbox_import(monkeypatch):
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name == 'swe_sandbox' or name.startswith('swe_sandbox.'):
            raise AssertionError('TaskPilot must not import RL sandbox code: ' + name)
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)


@pytest.mark.parametrize('role', ['teacher', 'solver'])
def test_real_initialization_keeps_original_history_and_refs(author, tmp_path, role):
    repo, _, params = author
    config, environment, inventory, prompt = load_config(make_config(tmp_path, params))
    environment['cwd'] = str(repo)
    environment['initialization'] = [dict(command='printf initialized > installed.txt')]
    git(repo, 'add', '.')
    git(repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'future answer')
    future = git(repo, 'rev-parse', 'HEAD').decode().strip()
    git(repo, 'tag', 'answer', future)
    git(repo, 'branch', 'answer-branch', future)
    git(repo, 'remote', 'add', 'fixture', 'https://example.invalid/repository')
    before = deepcopy(environment)
    if role == 'teacher':
        body = teacher_hermes.payload(config, environment, inventory,
                                     dict(system='Create a task', user='Create a task'), 'teacher')
    else:
        task = dict(revision=1, environment_revision=1, docker_image=environment['image_ref'],
                    cwd=str(repo), base_commit=environment['base_commit'], docker_init_command='printf initialized > installed.txt')
        request = NS(attempt_id='solver', solver_input=dict(task=task, prompt='solve'),
                     budget=dict(max_turns=3, max_tokens_per_turn=128, max_context_tokens=1024, max_time_seconds=60),
                     sampling=dict(temperature=1., top_p=1., top_k=0))
        body = molt_runtime.hermes_payload(request, 'http://fixture/v1', 'model', 'EMPTY')
    task = body['tasks'][0]
    assert task['docker_image'] == environment['image_ref']
    assert 'prepared_environment' not in task and 'docker_episode_init_command' not in task
    command = task['docker_init_command'].replace('/taskpilot-output', str(tmp_path/'output'))
    result = subprocess.run(['bash', '-c', command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert git(repo, 'rev-parse', 'HEAD').decode().strip() == params['base_commit']
    assert git(repo, 'rev-parse', 'answer', 'answer-branch').decode().splitlines() == [future, future]
    assert git(repo, 'cat-file', '-t', future).strip() == b'commit'
    assert future in git(repo, 'reflog', '--format=%H').decode()
    assert git(repo, 'remote', 'get-url', 'fixture').strip() == b'https://example.invalid/repository'
    assert (repo/'installed.txt').read_text() == 'initialized'
    assert environment == before


def test_repair_keeps_original_image_and_parent_bootstrap(repair):
    x = repair
    before = deepcopy(x['package'].environment)
    body, _ = quality_repair.payload(x['config'], x['package'], dict(prompt_version='fixture', system='repair',
        user='preserve regressions'), x['inputs'], x['ref'])
    task = body['tasks'][0]
    assert task['docker_image'] == before['image_ref']
    assert task['docker_init_command'].index('git reset --hard') < task['docker_init_command'].index('TASKPILOT_QUALITY_REPAIR')
    assert 'prepared_environment' not in task and 'docker_episode_init_command' not in task
    assert task['docker_volumes'] == [str(x['inputs']) + ':/taskpilot-input:ro']
    assert x['package'].environment == before


def test_task_images_retain_and_release_with_stale_rl_environment(monkeypatch):
    monkeypatch.setenv('SWE_SANDBOX_WORKFLOW', '/old-rl')
    images = ImageTasks(['http://fixture'])
    events = []
    monkeypatch.setattr(images, 'request', lambda endpoint, action, ref, owner: events.append(action))
    async def run():
        async with images.scope('one', 'source'):
            pass
    asyncio.run(run())
    assert events == ['retain', 'release']


def test_dedicated_hermes_clears_rl_settings_and_rejects_prepared_requests(monkeypatch):
    for key in ('SWE_SANDBOX_WORKFLOW', 'SWE_SANDBOX_EVAL_CATALOG', 'SWE_SANDBOX_GIT_POLICY'):
        monkeypatch.setenv(key, 'stale')
    class Handler:
        def do_POST(self):
            pass
    called = []
    server = NS(_TrajectoryRequestHandler=Handler, _run_rollouts=lambda body: called.append(body))
    install(server)
    assert not any(k.startswith('SWE_SANDBOX_') for k in os.environ)
    for field in ('prepared_environment', 'docker_episode_init_command'):
        with pytest.raises(ImageError, match='original images'):
            server._run_rollouts(dict(tasks=[{field: 'not-allowed'}]))
    assert not called


def test_source_cache_ignores_retired_git_rules(tmp_path, monkeypatch):
    from test_source_check import inputs
    from taskpilot.generation.source_check import signature, SourceChecks
    environment, inventory = inputs()
    execution = dict(timeout_s=60, cpus=1, memory_mb=512)
    before = signature(environment, inventory, execution)
    monkeypatch.setenv('SWE_SANDBOX_GIT_RULES', '/missing/old-rules.json')
    assert signature(environment, inventory, execution) == before
    SourceChecks(tmp_path, 'http://fixture', execution)
    assert 'git_policy' not in json.loads((tmp_path/'context.json').read_text())


def test_ray_runtime_drops_rl_settings_without_mutating_input(tmp_path):
    env = dict(env_vars=dict(SWE_SANDBOX_WORKFLOW='/rl', SWE_SANDBOX_EVAL_CATALOG='/catalog', KEEP='yes'))
    before = deepcopy(env)
    runtime = molt_runtime.MoltRuntime('/model', 'http://hermes', tmp_path, runtime_env=env,
        ray_address='fixture', control_node='head', solver_nodes=['solver'])
    assert runtime.runtime_env['env_vars'] == {'KEEP': 'yes'}
    assert env == before

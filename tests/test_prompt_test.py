"""Offline coverage of sampling, actual submission consumers and Docker ownership."""
import argparse
import asyncio
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import threading
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.error

import pytest

from taskpilot.generation import next_protocol
from taskpilot.prompt_test.environments import reuse, select
from taskpilot.prompt_test import runner
from taskpilot.generation import issue_rewrite as rewrite
from taskpilot.prompt_test.resources import DockerResources, save


def ref(path):
    return dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def experiment(tmp_path):
    pool = tmp_path / 'pool'
    save(pool / 'inventory.json', dict(schema_version=1, tests=['tests/test_public.py::test_original']))
    refs = []
    run = tmp_path / 'old-run'
    for i in range(4):
        env = dict(schema_version=1, environment_id=f'env-{i}', revision=1,
            repository=f'https://example.com/repo-{i}', base_commit='a' * 40,
            image_ref=f'fixture/image-{i}@sha256:' + str(i) * 64,
            cwd='/testbed', initialization=[dict(shell='bash', command='true')],
            test_runner=dict(framework='pytest', default_command='python -m pytest', result_parser='pytest-junit-v1'),
            existing_tests=ref(pool / 'inventory.json'))
        save(pool / f'env-{i}.json', env)
        env_ref = dict(environment_id=f'env-{i}', revision=1, **ref(pool / f'env-{i}.json'))
        refs.append(env_ref)
        save(run / f'pipeline/candidates/task-{i}/selection.json', dict(environment_ref=env_ref))
        # Old answers must never reach the new input mount.
        save(run / f'pipeline/candidates/task-{i}/gold.json', dict(secret='OLD GOLD SECRET'))
    save(run / 'pipeline/candidates/duplicate/selection.json', dict(environment_ref=refs[0]))
    save(pool / 'index.json', dict(environments=refs))
    save(run / 'config.json', dict(inputs=dict(environment_index=dict(path=str(pool/'index.json'), **{'sha256': ref(pool/'index.json')['sha256']}))))
    paths = []
    for name in ('baseline', 'variant'):
        p = tmp_path / f'{name}.json'
        save(p, dict(prompt_version=name, system='Inspect BASE; submit an issue.', user_template='{{PIPELINE_CONTEXT_JSON}}'))
        paths.append(str(p))
    svc = tmp_path / 'services.json'
    save(svc, dict(generation=dict(endpoint='http://localhost:9/v1', request_model='fixture',
        hermes_endpoint='http://localhost:9', sampling=dict(temperature=0.7)), max_concurrency=2))
    return argparse.Namespace(source_run=str(run), environment_count=2, sampling_seed=42,
        unique_repositories=False, prompts=paths, config=str(svc), output=str(tmp_path/'output'), author_only=True)


def test_fixed_sampling_deduplicates_and_imports_no_answers(experiment):
    a, manifest = select(experiment.source_run, 3, 42)
    b, _ = select(experiment.source_run, 3, 42)
    assert [r['environment'] for r in a] == [r['environment'] for r in b]
    assert len({r['environment']['environment_id'] for r in a}) == 3
    assert manifest['available_environments'] == 4
    assert 'OLD GOLD SECRET' not in json.dumps(a)
    with pytest.raises(ValueError, match='only 4'):
        select(experiment.source_run, 5, 42)


def test_prepare_is_offline_paired_and_refuses_overwrite(experiment, monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError('Preparation touched Docker/network')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    root, cfg = runner.prepare(experiment)
    runner.verify_prepared(root, cfg)
    assert cfg['cleanup_new_images'] is False
    assert [s['prompt_id'] for s in cfg['samples']] == ['baseline', 'variant'] * 2
    assert len({s['task_id'] for s in cfg['samples']}) == 4
    for s in cfg['samples']:
        p = root / 'samples' / s['sample_id']
        body = json.loads((p/'request.json').read_text())
        assert body['artifact_submission']['role'] == 'issue'
        assert body['tasks'][0]['docker_volumes'][0].endswith(':/taskpilot-input:ro')
        assert 'OLD GOLD SECRET' not in json.dumps(body)
        assert json.loads((p/'input/input-manifest.json').read_text())['files'].keys() == {'base.json'}
        public_base = json.loads((p/'input/base.json').read_text())
        assert 'existing_test_ids' not in public_base
        original = 'tests/test_public.py::test_original'
        assert original not in json.dumps(public_base)
        assert original not in body['system_prompt'] + body['tasks'][0]['prompt']
        assert body['artifact_submission']['context']['existing_test_ids'] == [original]
        private_export = json.loads(body['tasks'][0]['patch_export']['stdin_data'])
        assert private_export['parameters']['existing_test_ids'] == [original]
    with pytest.raises(FileExistsError):
        runner.prepare(experiment)
    sample = cfg['samples'][0]
    (root/'samples'/sample['sample_id']/'request.json').write_text('{}')
    with pytest.raises(ValueError, match='request has changed'):
        runner.verify_prepared(root, cfg)


def response_for(body, tid, *, bad_receipt=False):
    spec = body['artifact_submission']
    files = {'problem_statement.md': b'User sees <script>alert(1)</script> instead of expected output.\n',
             'issue.json': b'{"category":"bug_fix","rationale":"Checked observable behavior."}'}
    inner = next_protocol.normalize_export(dict(export_version=1, status='exported', files=[dict(
        name=n, content_b64=base64.b64encode(v).decode(), sha256=hashlib.sha256(v).hexdigest())
        for n, v in files.items()]), spec)
    output = json.dumps(inner)
    export = dict(passed=True, status='passed', exit_code=0, output=output)
    verdict = next_protocol.validate_export(export, spec)
    assert verdict['accepted']
    receipt = dict(version=2, status='accepted', episode_id='WRONG' if bad_receipt else tid,
        role='issue', input_digest=spec['input_digest'], artifact_digests=verdict['artifact_digests'],
        export_sha256=hashlib.sha256(output.encode()).hexdigest())
    return dict(results=[dict(task_id=tid, success=True, completed=True, partial=False,
        metadata=dict(patch_export=export, artifact_submission=receipt,
            last_model_response=dict(finish_reason='tool_calls', tool_calls=[dict(name='submit_artifacts', arguments={})])))])


class Resources:
    def register(self, ids):
        self.ids = list(ids)
    def begin_prepare(self, images):
        self.images = images
    def prepare_image(self, ref, *, should_stop):
        return dict(ref=ref, status='not_prepared' if should_stop() else 'ready')
    def cleanup(self, **kwargs):
        self.cleanup_args = kwargs
        return dict(complete=not kwargs['uncertain_tasks'])


def with_rewriters(experiment, count=2):
    experiment.author_only = False
    experiment.rewrite_prompts = []
    for i in range(count):
        path = Path(experiment.config).parent / f'editor-{i}.json'
        save(path, dict(prompt_version=f'editor-{i}', system=f'Editor {i}: report observed behavior.',
            user_template='{{PROBLEM_STATEMENT}}'))
        experiment.rewrite_prompts.append(str(path))
    return experiment


def rewritten(text='# Observable problem\n\nInput produces an unexpected result.'):
    return dict(choices=[dict(finish_reason='stop', message=dict(role='assistant', content=text))],
                usage=dict(prompt_tokens=50, completion_tokens=20))


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_rewrite_prepare_freezes_two_axes_without_network(experiment, monkeypatch):
    with_rewriters(experiment)
    def forbidden(*a, **kw):
        raise AssertionError('Preparation touched network or Docker')
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr(urllib.request.OpenerDirector, 'open', forbidden)
    root, cfg = runner.prepare(experiment)
    runner.verify_prepared(root, cfg)
    assert len(cfg['samples']) == 4
    assert len(cfg['rewrite_samples']) == 8
    assert len({s['task_id'] for s in cfg['samples'] + cfg['rewrite_samples']}) == 12
    assert {s['author_sample_id'] for s in cfg['rewrite_samples']} == {s['sample_id'] for s in cfg['samples']}
    assert not list(root.glob('samples/**/rewrites/*/request.json'))
    frozen = root / 'rewrite-prompts/editor-0.json'
    frozen.write_text('{}')
    with pytest.raises(ValueError, match='rewrite prompt has changed'):
        runner.verify_prepared(root, cfg)


def test_default_rewriter_and_explicit_author_only(experiment):
    experiment.author_only = False
    root, cfg = runner.prepare(experiment)
    assert [p['id'] for p in cfg['rewrite_prompts']] == ['issue-rewrite']
    assert len(cfg['rewrite_samples']) == len(cfg['samples'])
    prompt = json.loads((root/'rewrite-prompts/issue-rewrite.json').read_text())
    assert prompt['user_template'] == '{{PROBLEM_STATEMENT}}'
    default = Path(__file__).resolve().parents[1] / 'prompts/issue-rewrite.json'
    assert prompt == json.loads(default.read_text())


def test_author_rewrite_fanout_is_paired_isolated_concurrent_and_reported(experiment):
    root, cfg = runner.prepare(with_rewriters(experiment))
    cfg['rewrite_concurrency'] = 2
    authors, edits = [], []
    active, peak = 0, 0
    async def author(config, body, tid):
        authors.append(tid)
        await asyncio.sleep(.005)
        return response_for(body, tid)
    async def editor(settings, body, tid):
        nonlocal active, peak
        edits.append((body, tid))
        assert set(body) >= {'model', 'messages', 'max_tokens'}
        assert 'tools' not in body and 'tasks' not in body
        assert [m['role'] for m in body['messages']] == ['system', 'user']
        assert body['messages'][1]['content'] == 'User sees <script>alert(1)</script> instead of expected output.\n'
        assert 'Checked observable behavior.' not in json.dumps(body)
        assert 'base_commit' not in json.dumps(body)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(.01)
        active -= 1
        return rewritten()
    resources = Resources()
    assert asyncio.run(runner.run(root, cfg, transport=author, rewrite_transport=editor,
        resources=resources, stop_event=asyncio.Event())) == 0
    assert len(authors) == 4 and len(edits) == 8 and peak == 2
    assert resources.ids == [s['task_id'] for s in cfg['samples']]
    rows = read_rows(root/'rewrite-results.jsonl')
    assert len(rows) == 8 and all(r['status'] == 'success' for r in rows)
    for row in rows:
        original = (root/'samples'/row['author_sample_id']/'problem_statement.md').read_bytes()
        assert row['source_statement_sha256'] == hashlib.sha256(original).hexdigest()
        folder = root/'samples'/row['sample_id']
        assert json.loads((folder/'input.json').read_text()) == {'problem_statement': original.decode()}
        assert (folder/'problem_statement.md').read_text().startswith('# Observable')
        assert 'rationale' not in (folder/'request.json').read_text()
    summary = json.loads((root/'summary.json').read_text())
    assert summary['finished'] == 4 and summary['rewrites']['finished'] == 8
    assert len(summary['rewrites']['combinations']) == 4
    html = (root/'report.html').read_text()
    assert 'baseline × editor-0' in html and 'variant × editor-1' in html
    assert '原始题面' in html and '改写后' in html
    assert '<script>alert(1)</script>' not in html


def test_author_failure_blocks_children_and_invalid_rewrite_has_no_fallback(experiment):
    root, cfg = runner.prepare(with_rewriters(experiment))
    async def author(config, body, tid):
        return response_for(body, tid, bad_receipt=tid == cfg['samples'][0]['task_id'])
    async def editor(settings, body, tid):
        response = rewritten()
        if body['messages'][0]['content'].startswith('Editor 0'):
            response['choices'][0]['finish_reason'] = 'length'
        return response
    assert asyncio.run(runner.run(root, cfg, transport=author, rewrite_transport=editor,
        resources=Resources(), stop_event=asyncio.Event())) == 1
    rows = read_rows(root/'rewrite-results.jsonl')
    assert len([r for r in rows if r['status'] == 'author_failed']) == 2
    assert len([r for r in rows if r['status'] == 'failed']) == 3
    assert len([r for r in rows if r['status'] == 'success']) == 3
    for row in rows:
        folder = root/'samples'/row['sample_id']
        if row['status'] != 'success':
            assert not (folder/'problem_statement.md').exists()
        if row['status'] == 'failed':
            assert (folder/'response.json').exists()


def test_stop_after_author_does_not_start_rewrites(experiment):
    root, cfg = runner.prepare(with_rewriters(experiment))
    cfg['max_concurrency'] = 1
    stop = asyncio.Event()
    async def author(config, body, tid):
        stop.set()
        return response_for(body, tid)
    async def forbidden(*args):
        raise AssertionError('Rewrite started after stop')
    assert asyncio.run(runner.run(root, cfg, transport=author, rewrite_transport=forbidden,
        resources=Resources(), stop_event=stop)) == 130
    assert all(r['status'] == 'not_dispatched' for r in read_rows(root/'rewrite-results.jsonl'))


def test_rewrite_disconnect_is_not_a_docker_uncertain_task(experiment):
    root, cfg = runner.prepare(with_rewriters(experiment))
    cfg['rewrite_concurrency'] = 1
    calls = []
    async def author(config, body, tid):
        return response_for(body, tid)
    async def disconnected(settings, body, tid):
        calls.append(tid)
        raise TimeoutError('Text request timed out')
    resources = Resources()
    assert asyncio.run(runner.run(root, cfg, transport=author, rewrite_transport=disconnected,
        resources=resources, stop_event=asyncio.Event())) == 1
    assert len(calls) == 1
    state = json.loads((root/'lifecycle.json').read_text())
    assert state['uncertain_rewrite_requests'] == calls
    assert resources.cleanup_args['uncertain_tasks'] == []
    assert all(r['status'] in {'remote_state_unknown', 'not_dispatched'}
        for r in read_rows(root/'rewrite-results.jsonl'))


@pytest.mark.parametrize('kind', ['empty', 'truncated', 'tool', 'refusal', 'reasoning_only'])
def test_rewrite_rejects_nonfinal_or_nonpublic_outputs(kind):
    response = rewritten()
    message = response['choices'][0]['message']
    if kind == 'empty':
        message['content'] = '  '
    elif kind == 'truncated':
        response['choices'][0]['finish_reason'] = 'length'
    elif kind == 'tool':
        message['tool_calls'] = [{'name': 'terminal'}]
    elif kind == 'refusal':
        message['refusal'] = 'Cannot comply'
    else:
        message['content'] = None
        message['reasoning_content'] = 'private thoughts'
    with pytest.raises(ValueError):
        rewrite.statement_from(response, 'chat_completions')


@pytest.mark.parametrize('mode', ['chat_completions', 'responses'])
def test_rewrite_http_transport_and_output_parsing(mode, monkeypatch):
    received = []
    monkeypatch.setenv('REWRITE_TEST_TOKEN', 'fixture-key')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            received.append((self.path, self.headers['Authorization'],
                json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            payload = rewritten() if mode == 'chat_completions' else dict(status='completed', output=[
                dict(type='reasoning', summary=[]), dict(type='message', content=[dict(type='output_text', text='# Rewritten')])])
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        settings = rewrite.settings(dict(endpoint=f'http://127.0.0.1:{server.server_port}/v1',
            request_model='fixture', api_mode=mode, timeout_seconds=10), dict(credential_env='REWRITE_TEST_TOKEN'))
        body = rewrite.request(settings, dict(system='Rewrite only.', user_template='{{PROBLEM_STATEMENT}}'), 'Raw draft')
        assert 'fixture-key' not in json.dumps(body)
        response = asyncio.run(rewrite.send(settings, body, 'fixture-rewrite'))
        assert rewrite.statement_from(response, mode).startswith('# ')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(received) == 1
    path, token, payload = received[0]
    assert path == ('/v1/chat/completions' if mode == 'chat_completions' else '/v1/responses')
    assert token == 'Bearer fixture-key'
    assert 'tools' not in payload


def test_rewrite_responses_incomplete_and_unexpected_tool_rejected():
    with pytest.raises(ValueError, match='did not complete'):
        rewrite.statement_from(dict(status='incomplete', output=[]), 'responses')
    with pytest.raises(ValueError, match='tool call'):
        rewrite.statement_from(dict(status='completed', output=[dict(type='function_call')]), 'responses')


@pytest.mark.parametrize('field,value', [('rewrite_concurrency', 0), ('rewrite_concurrency', True),
    ('rewrite', {'max_tokens': 0}), ('rewrite', {'timeout_seconds': -1}), ('rewrite', {'api_key': 'not-allowed'})])
def test_rewrite_invalid_configuration(experiment, field, value):
    data = json.loads(Path(experiment.config).read_text())
    data[field] = value
    save(experiment.config, data)
    with pytest.raises(ValueError):
        runner.prepare(experiment)


def test_matrix_executes_concurrently_and_retains_invalid_results(experiment):
    root, cfg = runner.prepare(experiment)
    resources = Resources()
    active, peak = 0, 0
    async def transport(config, body, tid):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(.01)
        active -= 1
        return response_for(body, tid, bad_receipt=body['system_prompt'].startswith('Bad'))
    # Make one backend receipt invalid without changing prompt evaluation code.
    calls = 0
    async def mixed(config, body, tid):
        nonlocal calls
        calls += 1
        if calls == 1:
            body['system_prompt'] = 'Bad'
        return await transport(config, body, tid)
    code = asyncio.run(runner.run(root, cfg, transport=mixed, resources=resources, stop_event=asyncio.Event()))
    assert code == 1 and peak == 2
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert len(rows) == 4
    assert sorted(r['status'] for r in rows) == ['failed', 'success', 'success', 'success']
    assert resources.cleanup_args == dict(cleanup_images=False, uncertain_tasks=[])
    html = (root/'report.html').read_text()
    assert '<script>alert(1)</script>' not in html
    assert '&lt;script&gt;alert(1)&lt;/script&gt;' in html
    assert json.loads((root/'summary.json').read_text())['finished'] == 4


def test_interrupt_drains_inflight_and_never_dispatches_rest(experiment):
    root, cfg = runner.prepare(experiment)
    cfg['max_concurrency'] = 1
    stop = asyncio.Event()
    resources = Resources()
    async def transport(config, body, tid):
        stop.set()
        await asyncio.sleep(.01)
        return response_for(body, tid)
    code = asyncio.run(runner.run(root, cfg, transport=transport, resources=resources, stop_event=stop))
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert code == 130
    assert [r['status'] for r in rows] == ['success'] + ['not_dispatched'] * 3
    assert resources.cleanup_args['uncertain_tasks'] == []


def test_unknown_remote_state_defers_cleanup(experiment):
    root, cfg = runner.prepare(experiment)
    resources = Resources()
    async def transport(*args):
        raise TimeoutError('backend response missing')
    code = asyncio.run(runner.run(root, cfg, transport=transport, resources=resources, stop_event=asyncio.Event()))
    assert code == 1
    assert set(resources.cleanup_args['uncertain_tasks']) <= set(resources.ids)
    assert resources.cleanup_args['uncertain_tasks']
    assert json.loads((root/'lifecycle.json').read_text())['cleanup_complete'] is False
    assert json.loads((root/'lifecycle.json').read_text())['status'] == 'failed'
    assert (root/'backend-unavailable.json').exists()


def test_backend_disconnect_closes_admission_and_drains_other_inflight_request(experiment):
    from http.client import RemoteDisconnected
    root, cfg = runner.prepare(experiment)
    resources = Resources()
    both_started = asyncio.Event()
    dispatched = []
    async def transport(config, body, tid):
        dispatched.append(tid)
        if len(dispatched) == 1:
            await both_started.wait()
            raise RemoteDisconnected('backend stopped')
        both_started.set()
        await asyncio.sleep(.02)
        return response_for(body, tid)
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=resources,
        stop_event=asyncio.Event())) == 1
    rows = [json.loads(line) for line in (root/'results.jsonl').read_text().splitlines()]
    assert len(dispatched) == 2
    assert sorted(r['status'] for r in rows) == ['not_dispatched', 'not_dispatched', 'remote_state_unknown', 'success']
    assert resources.cleanup_args['uncertain_tasks'] == [dispatched[0]]
    assert all(not (root/'samples'/r['sample_id']/'dispatched.json').exists()
        for r in rows if r['status'] == 'not_dispatched')


class DockerFixture:
    def __init__(self, *, mismatch=False, used=False):
        self.commands = []
        self.mismatch, self.used = mismatch, used
        self.images = {'old@sha256:1': 'sha256:old'}
    def __call__(self, args, **kwargs):
        self.commands.append(args)
        a = args[1:]
        out, err, rc = '', '', 0
        if a[:2] == ['image', 'ls']:
            out = 'sha256:old\n'
        elif a[:2] == ['image', 'inspect']:
            if a[2] in self.images:
                out = json.dumps([dict(Id=self.images[a[2]])])
            else:
                rc, err = 1, 'Error: No such image'
        elif a[0] == 'pull':
            self.images[a[1]] = 'sha256:new'
        elif a[0] == 'ps':
            if a[-1] == 'label=hermes-task-id=owned':
                out = 'container1\n'
            elif a[-1].startswith('ancestor=') and self.used:
                out = 'OTHER_CONTAINER\n'
        elif a[0] == 'inspect':
            out = json.dumps([dict(Config=dict(Labels={'hermes-agent':'1', 'hermes-task-id':'other' if self.mismatch else 'owned'}), State=dict(Running=True))])
        return subprocess.CompletedProcess(args, rc, out, err)


def test_default_cleanup_preserves_all_images_and_only_removes_owned_containers(tmp_path):
    docker = DockerFixture()
    manager = DockerResources(tmp_path, execute=docker)
    manager.register(['owned'])
    manager.begin_prepare(['old@sha256:1', 'new@sha256:2'])
    for ref in ['old@sha256:1', 'new@sha256:2']:
        assert manager.prepare_image(ref)['status'] == 'ready'
    result = manager.cleanup()
    assert result['complete']
    assert ['docker', 'stop', '--time', '10', 'container1'] in docker.commands
    assert ['docker', 'rm', 'container1'] in docker.commands
    assert not any(c[1:3] == ['image', 'rm'] for c in docker.commands)
    assert not any('--force' in c or 'prune' in c for c in docker.commands)


@pytest.mark.parametrize('mismatch,used', [(True, False), (False, True)])
def test_cleanup_never_deletes_foreign_container_or_used_image(tmp_path, mismatch, used):
    docker = DockerFixture(mismatch=mismatch, used=used)
    manager = DockerResources(tmp_path, execute=docker)
    manager.register(['owned'])
    manager.begin_prepare(['old@sha256:1', 'new@sha256:2'])
    for ref in ['old@sha256:1', 'new@sha256:2']:
        assert manager.prepare_image(ref)['status'] == 'ready'
    manager.cleanup(cleanup_images=True)
    if mismatch:
        assert not any(c[1] in {'stop', 'rm'} for c in docker.commands)
    assert not any(c[1:3] == ['image', 'rm'] for c in docker.commands)


def test_same_filename_aliases_txt_and_explicit_prepared_launch_guard(experiment, tmp_path):
    first = Path(experiment.prompts[0])
    second = tmp_path / 'another' / first.name
    save(second, json.loads(first.read_text()))
    experiment.prompts = ['old=' + str(first), 'new=' + str(second)]
    root, cfg = runner.prepare(experiment)
    assert [p['id'] for p in cfg['prompts']] == ['old', 'new']
    runner.verify_prepared(root, cfg)
    save(root / 'lifecycle.json', dict(status='complete'))
    with pytest.raises(ValueError, match='never-launched'):
        runner.verify_prepared(root, cfg)
    txt = tmp_path / 'issue.txt'
    txt.write_text('PROMPT VERSION\nv1\n\nSYSTEM PROMPT\n\nInspect the BASE.\n\nUSER TEMPLATE\n\n{{PIPELINE_CONTEXT_JSON}}\n')
    assert runner.prompt_file(txt)[2]['system'] == 'Inspect the BASE.'


def test_image_preparation_failure_dispatches_nothing_and_still_cleans(experiment):
    root, cfg = runner.prepare(experiment)
    class FailedResources(Resources):
        def begin_prepare(self, images):
            raise RuntimeError('Registry unavailable')
    resources = FailedResources()
    async def forbidden(*args):
        raise AssertionError('Must not dispatch after pull failure')
    code = asyncio.run(runner.run(root, cfg, transport=forbidden, resources=resources, stop_event=asyncio.Event()))
    assert code == 1
    assert resources.cleanup_args['cleanup_images'] is False
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert {r['status'] for r in rows} == {'not_dispatched'}
    assert json.loads((root/'lifecycle.json').read_text())['errors'] == ['Registry unavailable']


def test_reuse_fixed_suite_without_source_run_and_with_new_task_ids(experiment):
    first, old = runner.prepare(experiment)
    manifest = json.loads((first/'environments/manifest.json').read_text())
    # Reuse must work even if the live source run and its shared pool disappear.
    shutil.rmtree(experiment.source_run)
    shutil.rmtree(first.parent/'pool')
    experiment.environments_from = str(first)
    experiment.source_run = None
    experiment.environment_count = None
    experiment.sampling_seed = None
    experiment.unique_repositories = False
    experiment.output = str(first.parent/'second')
    second, new = runner.prepare(experiment)
    runner.verify_prepared(second, new)
    new_manifest = json.loads((second/'environments/manifest.json').read_text())
    assert manifest['environments'] == new_manifest['environments']
    assert new_manifest['reused_from']['experiment'] == str(first)
    for env in manifest['environments']:
        for file in ['environment.json', 'existing-tests.json']:
            assert (first/'environments'/env['id']/file).read_bytes() == (second/'environments'/env['id']/file).read_bytes()
    assert not {s['task_id'] for s in old['samples']} & {s['task_id'] for s in new['samples']}
    assert not list((second/'samples').glob('**/trace.json'))


@pytest.mark.parametrize('file', ['environments/manifest.json', 'environments/env-001/environment.json',
                                  'environments/env-001/existing-tests.json'])
def test_reuse_rejects_changed_frozen_suite(experiment, file):
    root, _ = runner.prepare(experiment)
    (root/file).write_text('{}')
    with pytest.raises(ValueError, match='SHA mismatch'):
        reuse(root)


def test_reuse_rejects_sampling_options(experiment):
    root, _ = runner.prepare(experiment)
    experiment.environments_from = str(root)
    experiment.output = str(root.parent/'second')
    with pytest.raises(ValueError, match='cannot be combined'):
        runner.prepare(experiment)


def test_image_preparation_overlaps_authoring_and_respects_limit(experiment):
    experiment.environment_count = 4
    root, cfg = runner.prepare(experiment)
    cfg['image_prepare_concurrency'] = 2
    class ConcurrentResources(Resources):
        def __init__(self):
            self.started = threading.Barrier(2)
            self.author_started = threading.Event()
            self.lock = threading.Lock()
            self.active = self.peak = 0
            self.prepared = []
        def prepare_image(self, ref, *, should_stop):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            try:
                if ref in self.images[:2]:
                    self.started.wait(timeout=5)
                if ref == self.images[0]:
                    # The fast second image must start authoring before this pull finishes.
                    assert self.author_started.wait(5), 'Authoring waited for all images'
                self.prepared.append(ref)
                return dict(status='ready')
            finally:
                with self.lock:
                    self.active -= 1
    resources = ConcurrentResources()
    async def transport(config, body, tid):
        resources.author_started.set()
        await asyncio.sleep(.01)
        return response_for(body, tid)
    code = asyncio.run(runner.run(root, cfg, transport=transport, resources=resources, stop_event=asyncio.Event()))
    assert code == 0 and resources.peak == 2
    assert sorted(resources.prepared) == sorted(resources.images)
    assert len(resources.prepared) == 4


def test_failed_image_isolates_every_variant_and_repeat(experiment):
    service = json.loads(Path(experiment.config).read_text())
    service['repeats'] = 2
    save(experiment.config, service)
    root, cfg = runner.prepare(experiment)
    class PartialResources(Resources):
        def prepare_image(self, ref, *, should_stop):
            return dict(status='failed', error='Registry unavailable') if ref == self.images[0] else dict(status='ready')
    resources = PartialResources()
    dispatched = []
    async def transport(config, body, tid):
        dispatched.append(tid)
        return response_for(body, tid)
    code = asyncio.run(runner.run(root, cfg, transport=transport, resources=resources, stop_event=asyncio.Event()))
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert code == 1
    assert len(dispatched) == 4
    failed = [r for r in rows if r['status'] == 'environment_failed']
    assert len(failed) == 4 and {r['environment_id'] for r in failed} == {'env-001'}
    assert {(r['prompt_id'], r['repeat']) for r in failed} == {('baseline', 1), ('baseline', 2), ('variant', 1), ('variant', 2)}
    assert all(not (root/'samples'/r['sample_id']/'dispatched.json').exists() for r in failed)
    assert sum(r['status'] == 'success' for r in rows) == 4


def test_shared_image_is_prepared_once_for_multiple_environments(experiment):
    pool = Path(experiment.source_run).parent/'pool'
    for path in pool.glob('env-*.json'):
        env = json.loads(path.read_text())
        env['image_ref'] = 'shared/image@sha256:' + 'a' * 64
        save(path, env)
    for path in Path(experiment.source_run).glob('pipeline/candidates/*/selection.json'):
        selection = json.loads(path.read_text())
        selection['environment_ref']['sha256'] = ref(pool/selection['environment_ref']['path'])['sha256']
        save(path, selection)
    root, cfg = runner.prepare(experiment)
    class SharedResources(Resources):
        def __init__(self):
            self.calls = []
        def prepare_image(self, ref, *, should_stop):
            self.calls.append(ref)
            return dict(status='ready')
    resources = SharedResources()
    async def transport(config, body, tid):
        return response_for(body, tid)
    assert asyncio.run(runner.run(root, cfg, transport=transport, resources=resources, stop_event=asyncio.Event())) == 0
    assert resources.calls == resources.images and len(resources.calls) == 1
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and {r['status'] for r in rows} == {'success'}


def test_stop_during_preparation_drains_active_and_does_not_prepare_rest(experiment):
    experiment.environment_count = 4
    root, cfg = runner.prepare(experiment)
    cfg['image_prepare_concurrency'] = 2
    stop = asyncio.Event()
    class StoppedResources(Resources):
        def __init__(self):
            self.active_ready = threading.Barrier(2)
            self.started, self.finished = [], []
        def prepare_image(self, ref, *, should_stop):
            self.started.append(ref)
            self.active_ready.wait(timeout=5)
            loop.call_soon_threadsafe(stop.set)
            assert stopped.wait(5)
            self.finished.append(ref)
            return dict(status='ready')
        def cleanup(self, **kwargs):
            assert sorted(self.finished) == sorted(self.started)
            return super().cleanup(**kwargs)
    resources = StoppedResources()
    stopped = threading.Event()
    async def forbidden(*args):
        raise AssertionError('Dispatched after stop')
    async def exercise():
        nonlocal loop
        loop = asyncio.get_running_loop()
        async def acknowledge():
            await stop.wait()
            stopped.set()
        waiter = asyncio.create_task(acknowledge())
        result = await runner.run(root, cfg, transport=forbidden, resources=resources, stop_event=stop)
        await waiter
        return result
    loop = None
    assert asyncio.run(exercise()) == 130
    assert len(resources.started) == 2
    rows = [json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert len(rows) == 8 and {r['status'] for r in rows} == {'not_dispatched'}


def test_docker_missing_image_does_not_start_pull_after_stop(tmp_path):
    stop = threading.Event()
    docker = DockerFixture()
    def execute(args, **kwargs):
        result = docker(args, **kwargs)
        if args[1:3] == ['image', 'inspect']:
            stop.set()
        return result
    manager = DockerResources(tmp_path, execute=execute)
    manager.begin_prepare(['new@sha256:2'])
    assert manager.prepare_image('new@sha256:2', should_stop=stop.is_set)['status'] == 'not_prepared'
    assert not any(c[1] == 'pull' for c in docker.commands)


def test_docker_parallel_preparation_persists_and_isolates_failure(tmp_path):
    images = ['good-a', 'good-b', 'bad', 'good-c']
    first_inspects = set()
    available = {}
    barrier = threading.Barrier(len(images))
    def execute(args, **kwargs):
        command = args[1:]
        out, err, rc = '', '', 0
        if command[:2] == ['image', 'inspect']:
            ref = command[2]
            if ref not in first_inspects:
                first_inspects.add(ref)
                barrier.wait(timeout=5)
            if ref in available:
                out = json.dumps([dict(Id=available[ref])])
            else:
                rc, err = 1, 'No such image'
        elif command[0] == 'pull':
            if command[1] == 'bad':
                rc, err = 1, 'Registry unavailable'
            else:
                available[command[1]] = 'sha256:' + command[1]
        return subprocess.CompletedProcess(args, rc, out, err)
    manager = DockerResources(tmp_path, execute=execute)
    manager.begin_prepare(images)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(manager.prepare_image, images))
    assert [o['status'] for o in outcomes] == ['ready', 'ready', 'failed', 'ready']
    owned = json.loads((tmp_path/'owned.json').read_text())
    assert len(owned['images']) == 4
    assert {row['ref']: row['pull_status'] for row in owned['images']} == {
        'good-a': 'pulled', 'good-b': 'pulled', 'bad': 'failed', 'good-c': 'pulled'}


@pytest.mark.parametrize('concurrency', [0, -1, True, 1.5])
def test_invalid_image_prepare_concurrency(experiment, concurrency):
    service = json.loads(Path(experiment.config).read_text())
    service['image_prepare_concurrency'] = concurrency
    save(experiment.config, service)
    with pytest.raises(ValueError, match='image_prepare_concurrency'):
        runner.prepare(experiment)


@contextmanager
def image_backend(store=None, *, status=200):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.path == '/v1/task-images'
            result = {}
            if status == 200:
                result = store.status() if body['action'] == 'status' else store.retain(
                    body['image_ref'], body['task_id'])
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_taskpilot_backend_registered_before_authoring_and_cache_survives_production_release(experiment):
    from taskpilot.adapters.task_images import TaskImages, ImageError
    root, cfg = runner.prepare(experiment)
    docker = DockerFixture()
    refs = [e['image_ref'] for e in json.loads((root/'environments/manifest.json').read_text())['environments']]
    docker.images.update({ref: 'sha256:' + str(i) for i, ref in enumerate(refs)})
    class BackendDocker:
        def inspect(self, ref):
            return docker.images[ref]
        def remove(self, *args):
            raise AssertionError('A production release must not delete our cached image')
    backend = TaskImages(docker=BackendDocker(), prefix='fixture/')
    with pytest.raises(ImageError, match='Prepare task images'):
        with backend.using(refs):
            pass
    backend.retain(refs[0], 'production')
    backend.entries[refs[0]].owned = True
    with image_backend(backend) as endpoint:
        manager = DockerResources(root/'resources', execute=docker, backend_endpoint=endpoint)
        async def transport(config, body, tid):
            ref = body['tasks'][0]['docker_image']
            backend.release(refs[0], 'production')
            with backend.using([ref]):
                assert any(owner.startswith('prompt-test-cache-') for owner in backend.status()[ref]['owners'])
                return response_for(body, tid)
        assert asyncio.run(runner.run(root, cfg, transport=transport, resources=manager,
            stop_event=asyncio.Event())) == 0
        owners = {ref: backend.status()[ref]['owners'] for ref in refs}
        # Future iterations reuse the same owner; no unbounded owner growth.
        again = DockerResources(root/'next-resources', execute=docker, backend_endpoint=endpoint)
        again.begin_prepare(refs)
        for ref in refs:
            assert again.prepare_image(ref)['status'] == 'ready'
        assert {ref: backend.status()[ref]['owners'] for ref in refs} == owners
    state = json.loads((root/'resources/owned.json').read_text())
    assert all(row['backend_retain_status'] == 'retained' for row in state['images'])
    cleanup = json.loads((root/'resources/cleanup.json').read_text())
    assert {row['status'] for row in cleanup['images']} == {'backend_cache_pin'}


def test_plain_hermes_missing_registry_is_supported(tmp_path):
    with image_backend(status=404) as endpoint:
        manager = DockerResources(tmp_path, execute=DockerFixture(), backend_endpoint=endpoint)
        manager.begin_prepare(['old@sha256:1'])
        assert manager.prepare_image('old@sha256:1')['status'] == 'ready'
        assert manager.state['backend']['task_images'] is False


def test_backend_registry_error_does_not_silently_borrow_production_owner(tmp_path):
    docker = DockerFixture()
    with image_backend(status=503) as endpoint:
        manager = DockerResources(tmp_path, execute=docker, backend_endpoint=endpoint)
        with pytest.raises(urllib.error.HTTPError):
            manager.begin_prepare(['old@sha256:1'])
    assert docker.commands == []

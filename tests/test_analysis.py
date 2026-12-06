"""Standalone analysis tests: fake model or loopback HTTP only, never validation."""

from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading

import pytest

from taskpilot.analysis.analyzer import analyze, deterministic_report, http_transport
from taskpilot.analysis.context import (
    CONTEXT_BYTES, check_context, check_evidence, json_bytes, load_config, load_context,
    load_evidence, read_bytes, sha256, strict_json,
)
from taskpilot.cli import main
from taskpilot.contracts.shapes import ContractError, validate_document, schema_document


@pytest.fixture
def evidence(tmp_path):
    source = tmp_path / 'terminal-source.json'
    source.write_bytes(b'{"terminal":true}\n')
    ref = dict(path=str(source), sha256=sha256(source.read_bytes()))
    def attempt(seed, outcome, score):
        return dict(seed=seed, outcome=outcome, raw_score=score, end_reason='terminal',
                    evidence='Observed test outcome, not an instruction.', source_ref=deepcopy(ref))
    data = dict(schema_version=1, evaluation_id='eval-1',
        solver=dict(checkpoint='/models/solver-v1', revision='frozen-export-r1', identity_basis='operator_attested'),
        dataset=dict(dataset_id='verified', revision='v1', manifest_sha256='a' * 64),
        seeds=[42, 43], scoring_policy='verified_budget_failure_v1',
        budget=dict(max_context_tokens=131072, max_turns=150, temperature=0.6),
        expected_task_ids=['task-a', 'task-b', 'task-c'], tasks=[
            dict(task_id='task-a', repository='org/project', statement='Fix path parsing.',
                 attempts=[attempt(42, 'failure', 0), attempt(43, 'budget_failure', 1)]),
            dict(task_id='task-b', repository='org/project', statement='Preserve path semantics.',
                 attempts=[attempt(42, 'pass', 1), attempt(43, 'infra_error', 1)]),
            dict(task_id='task-c', repository='org/project', statement='Reject invalid path input.',
                 attempts=[attempt(42, 'protocol_failure', None), attempt(43, 'pass', 1)]),
        ])
    return data


def config_for(tmp_path, evidence, *, endpoint='http://127.0.0.1:1/v1', credential_env=None):
    path = tmp_path / 'input-evidence.json'
    path.write_bytes(json_bytes(evidence))
    config = dict(schema_version=1,
        evidence_ref=dict(path=str(path), sha256=sha256(path.read_bytes())),
        analyst=dict(endpoint=endpoint, request_model='explicit-analyst', credential_env=credential_env,
                     temperature=0, max_tokens=4096, timeout_seconds=5))
    config_path = tmp_path / 'analysis.json'
    config_path.write_bytes(json_bytes(config))
    return config_path


def model_response(value, *, finish='stop', **message):
    return json_bytes(dict(choices=[dict(finish_reason=finish,
        message=dict(role='assistant', content=json.dumps(value), **message))]))


class FakeModel:
    def __init__(self, synthesis=None):
        self.calls = []
        self.synthesis = synthesis or dict(objectives=[dict(type_id='path-handling',
            goal='Generate tasks requiring robust path normalization.',
            failure_hypothesis='Boundary cases may be under-tested.', evidence_task_ids=['task-a'],
            example='Require handling a relative path containing an empty segment.')],
            limitations=['Validation outcomes do not establish a causal mechanism.'])

    def __call__(self, payload, analyst, credential):
        self.calls.append(payload)
        data = json.loads(payload['messages'][1]['content'])
        if 'task' in data:
            return model_response(dict(task_id=data['task']['task_id'], type_id='path-handling',
                type_description='Path parsing and normalization', analysis='UNPROVEN: boundary handling hypothesis.'))
        return model_response(self.synthesis)


def context_for(evidence):
    binding = {key: deepcopy(evidence[key]) for key in
               ('evaluation_id', 'solver', 'dataset', 'seeds', 'scoring_policy', 'budget')}
    binding['evidence_sha256'] = 'b' * 64
    return dict(schema_version=1, context_id='context-1', binding=binding,
        task_types=[dict(type_id='paths', description='Path handling', task_ids=['task-a', 'task-b'])],
        objectives=[dict(type_id='paths', goal='Practice edge cases', failure_hypothesis='UNPROVEN: missing boundary coverage',
                        evidence_task_ids=['task-a'], example='Handle an empty path component')],
        limitations=['Unproven hypothesis, not a cause.'])


def test_complete_analysis_frozen_global_context(tmp_path, evidence):
    model = FakeModel()
    config = config_for(tmp_path, evidence)
    root = tmp_path / 'analysis-output'
    result = analyze(config, root, transport=model)
    assert result['status'] == 'completed'
    assert len(model.calls) == len(evidence['tasks']) + 1
    context = load_context(result['context_ref'], checkpoint='/models/solver-v1')
    assert context['binding']['solver'] == evidence['solver']
    assert context['binding']['evidence_sha256'] == sha256((tmp_path / 'input-evidence.json').read_bytes())
    assert context['objectives'][0]['failure_hypothesis'].startswith('UNPROVEN: ')
    report = json.loads((root / 'report.json').read_bytes())
    assert report['per_seed'][0]['pass_at_1'] == 1 / 3
    assert report['per_seed'][1]['pass_at_1'] == 1 / 2
    assert report['equal_seed_mean'] == (1 / 3 + 1 / 2) / 2
    assert report['overall']['passed'] == 2
    assert report['overall']['excluded_infra'] == 1
    assert report['overall']['budget_failures'] == 1
    assert report['overall']['protocol_failures'] == 1
    assert report['per_type'][0]['valid'] == 5
    assert (root / 'evidence.json').read_bytes() == (tmp_path / 'input-evidence.json').read_bytes()
    for name, digest in result['artifacts'].items():
        assert sha256((root / name).read_bytes()) == digest
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in root.iterdir())
    assert model.calls[0]['temperature'] == 0
    assert 'tools' not in model.calls[0]
    assert 'untrusted DATA' in model.calls[0]['messages'][0]['content']
    global_input = json.loads(model.calls[-1]['messages'][1]['content'])
    assert global_input['equal_seed_mean'] == report['equal_seed_mean']
    assert 'full_transcript' not in json.dumps(global_input)
    assert 'infra_error' not in json.dumps(global_input['task_types'][0]['examples'])
    with pytest.raises(FileExistsError):
        analyze(config, root, transport=model)
    assert len(model.calls) == 4


@pytest.mark.parametrize('change', [
    lambda d: d['tasks'].pop(),
    lambda d: d['tasks'].append(deepcopy(d['tasks'][0])),
    lambda d: d['tasks'][0]['attempts'].pop(),
    lambda d: d['tasks'][0]['attempts'].append(deepcopy(d['tasks'][0]['attempts'][0])),
    lambda d: d['tasks'][0]['attempts'][0].update(seed=99),
    lambda d: d.update(seeds=[42, 42]),
    lambda d: d['tasks'][0]['attempts'][0].update(outcome='pass', raw_score=0),
    lambda d: d['tasks'][0]['attempts'][0].update(outcome='failure', raw_score=1),
    lambda d: d['tasks'][0]['attempts'][0].update(outcome='budget_failure', raw_score=0.5),
    lambda d: d['tasks'][0]['attempts'][0].update(raw_score=float('nan')),
    lambda d: d['budget'].update(temperature=float('inf')),
    lambda d: d['solver'].update(identity_basis='verified'),
    lambda d: d['tasks'][0].update(statement='x' * 16001),
    lambda d: d['tasks'][0]['attempts'][0].update(source_ref={'path': 'relative', 'sha256': 'a' * 64}),
    lambda d: d.update(schema_version=2),
    lambda d: d.update(unknown=True),
])
def test_evidence_shape_and_sweep_rejections(evidence, change):
    change(evidence)
    with pytest.raises(ContractError):
        check_evidence(evidence)


def test_infra_is_complete_terminal_but_never_pass(evidence):
    for task in evidence['tasks']:
        task['attempts'][1].update(outcome='infra_error', raw_score=1)
    check_evidence(evidence)
    report = deterministic_report(evidence, [dict(task_id=t['task_id'], type_id='paths') for t in evidence['tasks']])
    assert report['per_seed'][1]['valid'] == 0
    assert report['per_seed'][1]['pass_at_1'] is None
    assert report['equal_seed_mean'] is None
    assert report['overall']['excluded_infra'] == 3


@pytest.mark.parametrize('raw', [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}', b'```json\n{}\n```', b'[]' * 100])
def test_strict_json_rejects_bad_input(raw):
    with pytest.raises(ContractError):
        strict_json(raw, 1000)


def test_bounded_reader_and_nesting(tmp_path):
    path = tmp_path / 'large'
    path.write_bytes(b'x' * 10)
    with pytest.raises(ContractError):
        read_bytes(path, 9)
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    with pytest.raises(ContractError):
        read_bytes(fifo, 10)
    with pytest.raises(ContractError):
        strict_json(b'[' * 40 + b'0' + b']' * 40, 1000)


def test_evidence_source_and_document_sha_required(tmp_path, evidence):
    config_path = config_for(tmp_path, evidence)
    config, _ = load_config(config_path)
    load_evidence(config['evidence_ref'])
    bad = deepcopy(config['evidence_ref'])
    bad['sha256'] = '0' * 64
    with pytest.raises(ContractError, match='SHA256'):
        load_evidence(bad)
    Path(evidence['tasks'][0]['attempts'][0]['source_ref']['path']).write_text('changed')
    with pytest.raises(ContractError, match='SHA256'):
        load_evidence(config['evidence_ref'])


@pytest.mark.parametrize('change', [
    lambda d: d['task_types'].append(deepcopy(d['task_types'][0])),
    lambda d: d['task_types'].append(dict(type_id='other', description='Other', task_ids=['task-a'])),
    lambda d: d['objectives'][0].update(type_id='unknown'),
    lambda d: d['objectives'][0].update(evidence_task_ids=['invented']),
    lambda d: d['objectives'][0].update(failure_hypothesis='Proven cause'),
    lambda d: d['objectives'][0].update(example='x' * 2001),
    lambda d: d.update(objectives=[]),
])
def test_context_semantics(evidence, change):
    context = context_for(evidence)
    change(context)
    with pytest.raises(ContractError):
        check_context(context)


def test_context_ref_checkpoint_sha_and_size(tmp_path, evidence):
    context = context_for(evidence)
    path = tmp_path / 'context.json'
    path.write_bytes(json_bytes(context))
    ref = dict(path=str(path), sha256=sha256(path.read_bytes()))
    alias = tmp_path / 'solver-link'
    alias.symlink_to('/models/solver-v1')
    assert load_context(ref, checkpoint=str(alias)) == context
    with pytest.raises(ContractError, match='does not match'):
        load_context(ref, checkpoint='/models/solver-v2')
    with pytest.raises(ContractError, match='absolute'):
        load_context(ref, checkpoint='models/solver-v1')
    path.write_bytes(b' ' * (CONTEXT_BYTES + 1))
    with pytest.raises(ContractError):
        load_context(ref)


@pytest.mark.parametrize('endpoint', ['https://user:secret@example.com/v1', 'https://example.com/?token=abc',
    'https://example.com/#fragment', 'file:///tmp/model', 'http://example.com:invalid',
    'https://example.com/\nheader', 'https://@example.com/v1', 'https://example.com/v1?', 'https://example.com/v1#'])
def test_config_endpoint_checks_offline(tmp_path, evidence, endpoint, monkeypatch):
    monkeypatch.setattr('urllib.request.OpenerDirector.open', lambda *a, **kw: pytest.fail('network forbidden'))
    config = config_for(tmp_path, evidence, endpoint=endpoint)
    with pytest.raises(ContractError):
        load_config(config)


def test_check_commands_and_help_do_not_read_credentials_or_call_model(tmp_path, evidence, monkeypatch, capsys):
    monkeypatch.setattr('urllib.request.OpenerDirector.open', lambda *a, **kw: pytest.fail('network forbidden'))
    config = config_for(tmp_path, evidence, credential_env='MISSING_ANALYSIS_KEY')
    assert load_config(config)[0]['analyst']['credential_env'] == 'MISSING_ANALYSIS_KEY'
    assert main(['check-validation-evidence', str(tmp_path / 'input-evidence.json')]) == 0
    path = tmp_path / 'context.json'
    path.write_bytes(json_bytes(context_for(evidence)))
    assert main(['check-proposer-context', str(path)]) == 0
    assert main(['check-contract', 'analysis-config', str(config)]) == 0
    with pytest.raises(SystemExit) as exc:
        main(['--help'])
    assert exc.value.code == 0
    assert 'analyze-validation' in capsys.readouterr().out
    with pytest.raises(ContractError, match='credential'):
        analyze(config, tmp_path / 'out', transport=FakeModel())
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('kind', ['validation-evidence', 'proposer-context', 'analysis-config'])
def test_exported_schema_matches_python_checks(kind, tmp_path, evidence):
    import jsonschema
    if kind == 'validation-evidence':
        data = evidence
    elif kind == 'proposer-context':
        data = context_for(evidence)
    else:
        data = load_config(config_for(tmp_path, evidence))[0]
    jsonschema.Draft202012Validator(schema_document(kind)).validate(data)
    validate_document(kind, data)


@pytest.mark.parametrize('bad_response', [
    model_response({}, finish='length'),
    model_response({}, tool_calls=[{'function': {'name': 'execute'}}]),
    model_response({}, function_call={'name': 'execute'}),
    b'not JSON',
    b'{"choices":[],"choices":[]}',
    json_bytes({'choices': [{'finish_reason': 'stop', 'message': {'content': '```json\n{}\n```'}}]}),
])
def test_bad_response_records_failure_no_retry(tmp_path, evidence, bad_response):
    config = config_for(tmp_path, evidence)
    calls = []
    def transport(*args):
        assert (tmp_path / 'out' / 'started.json').is_file()
        calls.append(args)
        return bad_response
    with pytest.raises(ContractError, match='no retry or resume'):
        analyze(config, tmp_path / 'out', transport=transport)
    assert len(calls) == 1
    assert (tmp_path / 'out' / 'failure.json').is_file()
    assert (tmp_path / 'out' / 'call-0001-response.raw').is_file()
    assert not (tmp_path / 'out' / 'context.json').exists()
    assert not (tmp_path / 'out' / 'completed.json').exists()


@pytest.mark.parametrize('task_id', ['invented-task', 'task-b'])
def test_global_synthesis_rejects_invented_or_pass_infra_citations(tmp_path, evidence, task_id):
    model = FakeModel()
    model.synthesis['objectives'][0]['evidence_task_ids'] = [task_id]
    with pytest.raises(ContractError):
        analyze(config_for(tmp_path, evidence), tmp_path / 'out', transport=model)
    assert len(model.calls) == 4
    assert not (tmp_path / 'out' / 'context.json').exists()


def test_no_scored_failure_refuses_fabrication(tmp_path, evidence):
    for task in evidence['tasks']:
        for attempt in task['attempts']:
            attempt.update(outcome='pass', raw_score=1)
    model = FakeModel()
    with pytest.raises(ContractError, match='No scored failures'):
        analyze(config_for(tmp_path, evidence), tmp_path / 'out', transport=model)
    assert not model.calls
    assert not (tmp_path / 'out').exists()


def test_private_artifacts_never_include_credential_and_http_error_redacted(tmp_path, evidence, monkeypatch):
    secret = 'private-key-do-not-store-123'
    monkeypatch.setenv('ANALYSIS_TEST_KEY', secret)
    model = FakeModel()
    def transport(payload, analyst, credential):
        assert credential == secret
        response = json.loads(model(payload, analyst, credential))
        response['provider_diagnostic'] = secret
        return json_bytes(response)
    analyze(config_for(tmp_path, evidence, credential_env='ANALYSIS_TEST_KEY'), tmp_path / 'out', transport=transport)
    assert all(secret.encode() not in path.read_bytes() for path in (tmp_path / 'out').iterdir())
    failing = tmp_path / 'failing'
    failing.mkdir()
    def broken(*args):
        raise RuntimeError('https://private.endpoint/' + secret)
    with pytest.raises(ContractError) as exc:
        analyze(config_for(failing, evidence, credential_env='ANALYSIS_TEST_KEY'), failing / 'out', transport=broken)
    assert secret not in str(exc.value)
    assert b'private.endpoint' not in (failing / 'out' / 'failure.json').read_bytes()


def test_unicode_escaped_credentials_are_not_frozen_or_persisted(tmp_path, evidence, monkeypatch):
    secret = 'private-key-sensitive'
    monkeypatch.setenv('ANALYSIS_ESCAPED_KEY', secret)
    model = FakeModel()
    def transport(payload, analyst, credential):
        response = json.loads(model(payload, analyst, credential))
        response['diagnostic'] = secret
        raw = json_bytes(response)
        escaped = ''.join('\\u%04x' % ord(c) for c in secret).encode()
        return raw.replace(secret.encode(), escaped)
    config = config_for(tmp_path, evidence, credential_env='ANALYSIS_ESCAPED_KEY')
    analyze(config, tmp_path / 'out', transport=transport)
    for path in (tmp_path / 'out').iterdir():
        assert secret not in path.read_text()
        if path.suffix in {'.json', '.raw'}:
            assert secret not in json.dumps(json.loads(path.read_bytes()))
    other = tmp_path / 'with-secret'
    other.mkdir()
    evidence['tasks'][0]['statement'] = secret
    config = config_for(other, evidence, credential_env='ANALYSIS_ESCAPED_KEY')
    source_path = other / 'input-evidence.json'
    escaped = ''.join('\\u%04x' % ord(c) for c in secret).encode()
    source_path.write_bytes(source_path.read_bytes().replace(secret.encode(), escaped))
    config_data = json.loads(config.read_bytes())
    config_data['evidence_ref']['sha256'] = sha256(source_path.read_bytes())
    config.write_bytes(json_bytes(config_data))
    with pytest.raises(ContractError, match='Credential found'):
        analyze(config, other / 'out', transport=model)
    assert not (other / 'out').exists()


def test_complete_cli_boundary_via_loopback_http(tmp_path, evidence, monkeypatch):
    model = FakeModel()
    seen_headers = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen_headers.append(self.headers.get('Authorization'))
            raw = model(payload, {}, None)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(raw)
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:1')
        monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
        monkeypatch.setenv('ALL_PROXY', 'http://127.0.0.1:1')
        monkeypatch.setenv('ANALYSIS_LOOPBACK_KEY', 'loopback-private-key')
        config = config_for(tmp_path, evidence,
            endpoint=f'http://127.0.0.1:{server.server_port}/v1', credential_env='ANALYSIS_LOOPBACK_KEY')
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get('PYTHONPATH', '')])
        result = subprocess.run([sys.executable, '-m', 'taskpilot', 'analyze-validation', str(config), str(tmp_path / 'out')],
            env=env, cwd=str(Path(__file__).resolve().parents[1]), capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout)
        assert receipt['request_count'] == 4
        assert seen_headers == ['Bearer loopback-private-key'] * 4
        assert main(['check-proposer-context', str(tmp_path / 'out' / 'context.json')]) == 0
        assert all(b'loopback-private-key' not in path.read_bytes() for path in (tmp_path / 'out').iterdir())
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_http_errors_redacted_and_redirect_not_followed(tmp_path, evidence):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            self.send_response(302 if self.path == '/redirect/chat/completions' else 500)
            self.send_header('Location', '/do-not-follow')
            self.end_headers()
            self.wfile.write(b'provider error body private-secret')
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for suffix in ('redirect', 'failure'):
            analyst = dict(endpoint=f'http://127.0.0.1:{server.server_port}/{suffix}', timeout_seconds=3)
            with pytest.raises(ContractError) as exc:
                http_transport({}, analyst, 'private-secret')
            assert 'private-secret' not in str(exc.value)
            assert '127.0.0.1' not in str(exc.value)
        assert calls == ['/redirect/chat/completions', '/failure/chat/completions']
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

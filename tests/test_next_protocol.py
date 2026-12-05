"""Host-selected protocol 2 roles and receipt integrity; no external services."""

import base64
from copy import deepcopy
import hashlib
import json
import os
import shlex
import socket
import subprocess

import pytest

from taskpilot.adapters.teacher_hermes import export_request
from taskpilot.contracts import validate_document
from taskpilot.generation import next_protocol as wire, quality_exporter
from test_quality_exporter import review


CID = 'C' + 'a' * 12 + '-001'
CONTEXT = dict(binding=dict(task_id='one', revision=1, input_manifest_sha256='a' * 64),
               current_statement_ids=[CID], problem_statement='Return one, preserving Unicode é.\r\n')


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')
    def denied(*args, **kwargs):
        pytest.fail('Offline protocol test attempted network access')
    monkeypatch.setattr(socket, 'create_connection', denied)
    monkeypatch.setattr(socket.socket, 'connect', denied)


def issue_files():
    return {'issue.json': wire.encoded(dict(category='bug_fix', rationale='Observable mismatch.')),
            'problem_statement.md': CONTEXT['problem_statement'].encode()}


def writer_test_files(decision='accept'):
    accepted = decision == 'accept'
    value = dict(hidden_test_files=['tests/test_taskpilot_new.py'] if accepted else [],
        requirements_coverage=[dict(requirement='Return one.', tests=['tests/test_taskpilot_new.py::test_new'])] if accepted else [],
        issue_assessment=dict(decision=decision, reason='The public behavior is sufficient.',
                              quotes=['Return one'] if decision == 'solution_disclosure' else []))
    result = {'tests.json': wire.encoded(value)}
    if accepted:
        result['hidden-tests.patch'] = b'actual Git hidden patch'
    return result


def gold_files():
    return {'gold.json': wire.encoded(dict(implementation_files=['src/code.py'])),
            'implementation.patch': b'actual Git implementation patch'}


def model_review(kind='quality-review'):
    value = dict(verdict='clean', requirements=[dict(statement_id=CID, explanation='The current requirement.')], findings=[])
    if kind == 'quality-review-planned':
        value['task_type_id'] = 'type-one'
    if kind == 'quality-review-planned-v4':
        value.update(assigned_type_fit='match', type_fit_reason='The actual behavior covers the assigned direction.',
                     type_fit_statement_ids=[CID])
    return value


def quality_files():
    return {'review.json': wire.encoded(model_review())}


def spec(role, context=None, digest='a' * 64):
    return dict(version=2, role=role, input_digest=digest, context=deepcopy(CONTEXT if context is None else context))


def exported(files):
    return dict(export_version=1, status='exported', files=[dict(name=name,
        content_b64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in files.items()])


def unpack(result):
    return {row['name']: base64.b64decode(row['content_b64'], validate=True) for row in result['files']}


def invoke(request, cwd):
    process = subprocess.run(shlex.split(request['command']), input=request['stdin_data'].encode(),
        cwd=cwd, env={**os.environ, 'PYTHONPATH': '', 'CUDA_VISIBLE_DEVICES': '', 'RAY_ENABLE_AUTO_CONNECT': '0'},
        capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    return json.loads(process.stdout)


@pytest.mark.parametrize('role,file,expected', [
    ('issue', 'issue.json', 1), ('tests', 'tests.json', 1), ('gold', 'gold.json', 1),
    ('quality', 'review.json', 2), ('post_review', 'review.json', 2),
    ('refinement_check', 'review.json', 2),
])
def test_versions_missing_minted_matching_verified_conflicts_rejected(role, file, expected):
    options = dict(issue=issue_files(), tests=writer_test_files(), gold=gold_files(),
                   quality=quality_files(), post_review=quality_files(), refinement_check=quality_files())
    for version in (None, expected, 99, True, str(expected)):
        files = deepcopy(options[role])
        value = json.loads(files[file])
        if version is not None:
            value['schema_version'] = version
        files[file] = wire.encoded(value)
        if version is None or type(version) is int and version == expected:
            result, _ = wire.canonicalize_files(role, files, CONTEXT)
            assert json.loads(result[file])['schema_version'] == expected
        else:
            with pytest.raises(wire.ProtocolError, match='Conflicting'):
                wire.canonicalize_files(role, files, CONTEXT)


@pytest.mark.parametrize('role', ['author', 'reporter', 'blind_contract', 'public_contract', 'evidence_review'])
def test_retired_roles_are_not_executable(role):
    with pytest.raises(wire.ProtocolError) as caught:
        wire._spec(spec(role))
    assert caught.value.code == 'invalid_context' and not caught.value.recoverable


def test_issue_preserves_raw_statement_bytes_and_checks_metadata_and_utf8():
    files = issue_files()
    canonical, _ = wire.canonicalize_files('issue', files, CONTEXT)
    assert canonical['problem_statement.md'] == files['problem_statement.md']
    assert json.loads(canonical['issue.json'])['binding'] == CONTEXT['binding']
    for raw in (b' ', b'bad\x00statement', b'\xff'):
        with pytest.raises(wire.ProtocolError):
            wire.canonicalize_files('issue', dict(files, **{'problem_statement.md': raw}), CONTEXT)
    with pytest.raises(wire.ProtocolError, match='SHA'):
        wire.canonicalize_files('issue', files, dict(CONTEXT, statement_sha256='b' * 64))


@pytest.mark.parametrize('role', ['issue', 'tests', 'gold'])
def test_model_cannot_select_role_or_binding(role):
    files = {'issue': issue_files, 'tests': writer_test_files, 'gold': gold_files}[role]()
    value = json.loads(files[role + '.json'])
    value['binding'] = dict(CONTEXT['binding'], task_id='a-different-task')
    files[role + '.json'] = wire.encoded(value)
    with pytest.raises(wire.ProtocolError, match='Conflicting binding'):
        wire.canonicalize_files(role, files, CONTEXT)
    del value['binding']
    value['role'] = 'gold' if role != 'gold' else 'tests'
    files[role + '.json'] = wire.encoded(value)
    with pytest.raises(wire.ProtocolError, match='unknown fields'):
        wire.canonicalize_files(role, files, CONTEXT)


def test_assessment_quotes_are_literal_not_unicode_normalized():
    files = writer_test_files('solution_disclosure')
    value = json.loads(files['tests.json'])
    value['issue_assessment']['quotes'] = ['é']
    files['tests.json'] = wire.encoded(value)
    wire.canonicalize_files('tests', files, CONTEXT)
    value['issue_assessment']['quotes'] = ['é']
    files['tests.json'] = wire.encoded(value)
    with pytest.raises(wire.ProtocolError, match='frozen statement'):
        wire.canonicalize_files('tests', files, CONTEXT)


@pytest.mark.parametrize('decision', ['accept', 'solution_disclosure', 'underspecified', 'uncertain'])
def test_tests_assessment_accepts_rejection_without_patch_or_declared_changes(decision):
    canonical, _ = wire.canonicalize_files('tests', writer_test_files(decision), CONTEXT)
    assert ('hidden-tests.patch' in canonical) == (decision == 'accept')


@pytest.mark.parametrize('fault', ['quote', 'missing_quote', 'files', 'coverage', 'patch', 'coverage_path'])
def test_tests_assessment_is_fail_closed(fault):
    files = writer_test_files('solution_disclosure' if fault in {'quote', 'missing_quote'} else 'accept')
    value = json.loads(files['tests.json'])
    if fault == 'quote': value['issue_assessment']['quotes'] = ['not in the actual issue']
    elif fault == 'missing_quote': value['issue_assessment']['quotes'] = []
    elif fault == 'files': value['hidden_test_files'] = []
    elif fault == 'coverage': value['requirements_coverage'] = []
    elif fault == 'patch': files.pop('hidden-tests.patch')
    elif fault == 'coverage_path': value['requirements_coverage'][0]['tests'] = ['']
    files['tests.json'] = wire.encoded(value)
    with pytest.raises(wire.ProtocolError):
        wire.canonicalize_files('tests', files, CONTEXT)


@pytest.mark.parametrize('kind,version', [('quality-review', 2), ('quality-review-planned', 3),
                                        ('quality-review-planned-v4', 4)])
def test_quality_model_version_is_not_wire_version_and_canonical_v1_is_unchanged(kind, version):
    context = dict(CONTEXT, quality_review_kind=kind, task_type_ids=['type-one'])
    canonical, _ = wire.canonicalize_files('quality', {'review.json': wire.encoded(model_review(kind))}, context)
    report = json.loads(canonical['review.json'])
    assert report['schema_version'] == version
    validate_document(kind, report)
    if version == 3:
        missing = dict(report)
        missing.pop('task_type_id')
        with pytest.raises(wire.ProtocolError):
            wire.canonicalize_files('quality', {'review.json': wire.encoded(missing)}, context)


@pytest.mark.parametrize('role', ['quality', 'post_review', 'refinement_check'])
@pytest.mark.parametrize('extra', ['learning-demand.json', 'wrong-1.patch', 'wrong-2.patch', 'correct-1.patch'])
def test_quality_rejects_retired_learning_and_variant_artifacts(role, extra):
    with pytest.raises(wire.ProtocolError) as caught:
        wire.canonicalize_files(role, {**quality_files(), extra: b'not a quality artifact'}, CONTEXT)
    assert caught.value.code == 'unexpected_artifacts'


@pytest.mark.parametrize('fault', ['sha', 'canonical', 'raw', 'audit', 'binding', 'role', 'outer', 'outer_status', 'bad_json', 'envelope_row'])
def test_export_callback_checks_both_envelopes_and_integrity(fault):
    request = spec('quality')
    result = wire.normalize_export(exported({'review.json': wire.encoded(model_review())}), request)
    outer = dict(passed=True, exit_code=0, status='passed', output=json.dumps(result))
    assert wire.validate_export(outer, request)['accepted'] is True
    if fault == 'sha': result['files'][0]['sha256'] = 'b' * 64
    elif fault == 'envelope_row': result['files'][0].pop('sha256')
    elif fault == 'canonical':
        result['files'] = exported({'review.json': wire.encoded(dict(model_review(), schema_version=99))})['files']
    elif fault == 'raw': result['raw_files'][0]['content_b64'] = 'broken'
    elif fault == 'audit': result['normalization_audit']['minted_metadata'] = []
    elif fault == 'binding': result['artifact_submission']['input_digest'] = 'b' * 64
    elif fault == 'role': result['artifact_submission']['role'] = 'gold'
    elif fault == 'outer': outer['passed'] = False
    elif fault == 'outer_status': outer['status'] = 'completed'
    elif fault == 'bad_json': outer['output'] = '{unfinished'
    if fault not in {'outer', 'outer_status', 'bad_json'}:
        outer['output'] = json.dumps(result)
    response = wire.validate_export(outer, request)
    assert response['accepted'] is False and response['recoverable'] is False


def test_genuinely_unfinished_quality_review_is_recoverable():
    request = spec('quality')
    result = dict(export_version=1, status='invalid_candidate', error='missing_required_artifacts',
                  error_code='missing_required_artifacts', recoverable=True)
    response = wire.validate_export(dict(passed=True, exit_code=0, status='passed', output=json.dumps(result)), request)
    assert response == dict(accepted=False, recoverable=True, error='missing_required_artifacts', error_code='missing_required_artifacts')


def test_embedded_review_collector_matches_host_and_keeps_readonly_git_checks(review):
    x = review
    files = quality_files()
    for name, raw in files.items():
        (x['output']/name).write_bytes(raw)
    request_spec = spec('quality', CONTEXT, x['parameters']['input_manifest_sha256'])
    parameters = dict(x['parameters'], artifact_submission=request_spec)
    request = export_request(parameters, source_path=quality_exporter.__file__)
    result = invoke(request, x['repo'])
    assert result['status'] == 'exported', result
    assert wire.validate_export(result, request_spec)['accepted'] is True
    assert unpack(result) == wire.canonicalize_files('quality', files, CONTEXT)[0]
    (x['repo']/'source.py').write_text('tampered = True\n')
    failure = invoke(request, x['repo'])
    assert failure['status'] == 'invalid_candidate' and 'modified repository' in failure['error']


@pytest.mark.parametrize('fault', ['missing', 'unexpected'])
def test_collector_missing_and_unexpected_keep_safe_semantic_diagnostics(review, fault):
    x = review
    request_spec = spec('quality', CONTEXT, x['parameters']['input_manifest_sha256'])
    if fault == 'missing':
        (x['output']/'review.json').unlink()
    else:
        for name, raw in quality_files().items(): (x['output']/name).write_bytes(raw)
        (x['output']/'extra.json').write_text('{}')
    request = export_request(dict(x['parameters'], artifact_submission=request_spec), source_path=quality_exporter.__file__)
    result = invoke(request, x['repo'])
    assert result['error_code'] == ('missing_required_artifacts' if fault == 'missing' else 'unexpected_artifacts')
    assert ('review.json' in {row['name'] for row in result['diagnostic_files']}) == (fault == 'unexpected')
    assert 'files' not in result

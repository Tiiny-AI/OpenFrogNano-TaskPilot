"""Host-selected protocol 2 roles and receipt integrity; no external services."""

import base64
from copy import deepcopy
import hashlib
import json

import pytest

from taskpilot.adapters.teacher_hermes import export_request
from taskpilot.contracts import ContractError, validate_document
from taskpilot.generation import data_pipeline as dp
from taskpilot.generation.final import exported_result
from round_inputs import submitted
from submission_fixtures import CID, CONTEXT, invoke, spec, unpack
from taskpilot.generation import next_protocol as wire, quality_exporter
from test_quality_exporter import review


pytestmark = pytest.mark.usefixtures('offline_only')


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


def model_review():
    value = dict(verdict='clean', requirements=[dict(statement_id=CID, explanation='The current requirement.')], findings=[])
    return value


def quality_files():
    return {'review.json': wire.encoded(model_review())}


def exported(files):
    return dict(export_version=1, status='exported', files=[dict(name=name,
        content_b64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in files.items()])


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


def test_quality_model_version_is_not_wire_version_and_canonical_v1_is_unchanged():
    context = CONTEXT
    canonical, _ = wire.canonicalize_files('quality', {'review.json': wire.encoded(model_review())}, context)
    report = json.loads(canonical['review.json'])
    assert report['schema_version'] == 2
    validate_document('quality-review', report)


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

def accepted():
    statement = b'Exact key 00100010.\r\n'
    request = dp.submission_spec('issue', dict(allowed_categories=['bug_fix'],
        statement_sha256=hashlib.sha256(statement).hexdigest(), binding={'task_id': 'fixture', 'revision': 1}),
        input_manifest_sha256='a' * 64)
    files = {'issue.json': wire.encoded(dict(category='bug_fix', rationale='Observable formatting failure.')),
             'problem_statement.md': statement}
    return submitted('episode', request, files), request


def test_exact_accepted_capture_and_wire_are_archived_separately(tmp_path):
    response, spec = accepted()
    assert spec['input_digest'] == 'a' * 64
    result = exported_result(response, 'episode', submission=spec)
    dp.archive_submission(tmp_path, result['metadata'], spec)
    raw = json.loads((tmp_path/'submission/raw/issue.json').read_text())
    canonical = json.loads((tmp_path/'submission/canonical/issue.json').read_text())
    assert 'schema_version' not in raw and 'binding' not in raw
    assert canonical['schema_version'] == 1 and canonical['binding'] == spec['context']['binding']
    assert (tmp_path/'submission/canonical/problem_statement.md').read_bytes() == b'Exact key 00100010.\r\n'
    assert (tmp_path/'submission/normalization_audit.json').is_file()


@pytest.mark.parametrize('fault', ['no_receipt', 'wrong_episode',
    'wrong_role', 'wrong_input', 'wrong_version', 'changed_digest', 'changed_bytes',
    'mixed_tools', 'nonempty_arguments', 'length', 'refusal', 'partial', 'not_completed',
    'budget_end', 'malformed_receipt', 'malformed_metadata', 'outer_status', 'outer_exit'])
def test_invalid_or_unfinished_handoff_never_becomes_completed(fault):
    response, spec = accepted()
    result = response['results'][0]
    meta = result['metadata']
    receipt = meta['artifact_submission']
    last = meta['last_model_response']
    if fault == 'no_receipt':
        meta.pop('artifact_submission')
    elif fault == 'wrong_episode': receipt['episode_id'] = 'earlier'
    elif fault == 'wrong_role': receipt['role'] = 'gold'
    elif fault == 'wrong_input': receipt['input_digest'] = 'b' * 64
    elif fault == 'wrong_version': receipt['version'] = True
    elif fault == 'changed_digest': receipt['artifact_digests']['issue.json'] = 'c' * 64
    elif fault == 'changed_bytes': meta['patch_export']['output'] += ' '
    elif fault == 'mixed_tools': last['tool_calls'].append(dict(name='terminal', arguments={}))
    elif fault == 'nonempty_arguments': last['tool_calls'][0]['arguments'] = dict(status='accepted')
    elif fault == 'length': last['finish_reason'] = 'length'
    elif fault == 'refusal': last['refusal'] = 'Cannot submit.'
    elif fault == 'partial': result['partial'] = True
    elif fault == 'not_completed': result['completed'] = False
    elif fault == 'budget_end': meta['end_reason'] = 'max_total_tokens'
    elif fault == 'malformed_receipt': meta['artifact_submission'] = ['accepted']
    elif fault == 'malformed_metadata': result['metadata'] = ['accepted']
    elif fault == 'outer_status': meta['patch_export']['status'] = 'completed'
    elif fault == 'outer_exit': meta['patch_export']['exit_code'] = True
    with pytest.raises(ContractError):
        exported_result(response, 'episode', submission=spec)


@pytest.mark.parametrize('status,error', [('incomplete', 'artifact_submission: capture_failed'),
    ('incomplete', 'API timeout'), ('not_submitted', 'max_time_exhausted')])
def test_genuine_capture_or_provider_failure_stays_infrastructure(status, error):
    response, spec = accepted()
    result = response['results'][0]
    result.update(success=False, completed=False, partial=True, error=error)
    result['metadata']['artifact_submission'] = dict(version=2, status=status)
    if status == 'not_submitted':
        result['metadata']['end_reason'] = 'max_time'
    with pytest.raises(RuntimeError, match=error):
        exported_result(response, 'episode', submission=spec)


def test_no_receipt_with_actual_export_is_not_rescued():
    response, spec = accepted()
    response['results'][0].update(success=False, completed=False, partial=True,
        error='artifact_submission_not_submitted')
    response['results'][0]['metadata']['artifact_submission'] = dict(version=2, status='not_submitted')
    with pytest.raises(ContractError, match='receipt'):
        exported_result(response, 'episode', submission=spec)


def test_statement_bytes_changed_after_receipt_cannot_be_rescued_by_metadata():
    response, spec = accepted()
    spec['context']['statement_sha256'] = hashlib.sha256(b'Exact key 00100010.\n').hexdigest()
    with pytest.raises(ContractError):
        exported_result(response, 'episode', submission=spec)

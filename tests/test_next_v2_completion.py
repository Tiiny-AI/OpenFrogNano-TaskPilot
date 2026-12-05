"""Consumer completion checks do not infer handoff from prose or existing files."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from taskpilot.contracts import ContractError
from taskpilot.generation import data_pipeline as dp, next_protocol
from taskpilot.generation.environments import encoded
from taskpilot.generation.final import exported_result


def accepted():
    statement = b'Exact key 00100010.\r\n'
    spec = dp.submission_spec('issue', dict(allowed_categories=['bug_fix'],
        statement_sha256=hashlib.sha256(statement).hexdigest(), binding=dict(task_id='fixture', revision=1)),
        input_manifest_sha256='a' * 64)
    files = {'issue.json': encoded(dict(category='bug_fix', rationale='Observable key formatting failure.')),
             'problem_statement.md': statement}
    import base64
    inner = next_protocol.normalize_export(dict(export_version=1, status='exported', files=[dict(
        name=name, content_b64=base64.b64encode(raw).decode(), sha256=hashlib.sha256(raw).hexdigest())
        for name, raw in files.items()]), spec)
    output = json.dumps(inner)
    export = dict(passed=True, status='passed', exit_code=0, output=output)
    verdict = next_protocol.validate_export(export, spec)
    assert verdict['accepted']
    receipt = dict(version=2, status='accepted', episode_id='episode', role=spec['role'],
        input_digest=spec['input_digest'], artifact_digests=verdict['artifact_digests'],
        export_sha256=hashlib.sha256(output.encode()).hexdigest())
    response = dict(results=[dict(task_id='episode', success=True, completed=True, partial=False,
        metadata=dict(patch_export=export, artifact_submission=receipt,
            last_model_response=dict(finish_reason='tool_calls', refusal=None,
                tool_calls=[dict(name='submit_artifacts', arguments={})])))])
    return response, spec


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


@pytest.mark.parametrize('fault', ['no_receipt', 'tool_stdout', 'old_ready', 'wrong_episode',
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
    elif fault == 'tool_stdout':
        meta.pop('artifact_submission')
        result['conversations'] = [dict(**{'from': 'tool'}, value=json.dumps(receipt))]
    elif fault == 'old_ready':
        meta.pop('artifact_submission')
        last['content'] = '{"status":"ready_for_export"}'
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


@pytest.mark.parametrize('role', ['reporter', 'blind_contract', 'public_contract'])
def test_retired_roles_cannot_mint_new_submission_receipts(role):
    response, spec = accepted()
    spec['role'] = role
    with pytest.raises(ContractError):
        exported_result(response, 'episode', submission=spec)


def test_statement_bytes_changed_after_receipt_cannot_be_rescued_by_metadata():
    response, spec = accepted()
    spec['context']['statement_sha256'] = hashlib.sha256(b'Exact key 00100010.\n').hexdigest()
    with pytest.raises(ContractError):
        exported_result(response, 'episode', submission=spec)


def test_legacy_completion_unchanged_and_cannot_select_v2_by_model_claim():
    response = dict(results=[dict(task_id='legacy', success=True, completed=True, partial=False,
        metadata=dict(last_model_response=dict(content='Done. {"status":"ready_for_export"}')))])
    assert exported_result(response, 'legacy')['completed']
    bad = deepcopy(response)
    bad['results'][0]['metadata']['last_model_response']['content'] = 'Only earlier tools were ready.'
    with pytest.raises(ContractError):
        exported_result(bad, 'legacy')

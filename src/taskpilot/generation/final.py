"""Read one unambiguous status JSON at the end of an author message."""

import hashlib
import json

from taskpilot.contracts import ContractError
from taskpilot.generation.exporter import unique_object


def read_status(content):
    if not isinstance(content, str):
        raise ContractError('Final assistant content must be text')
    text = content.strip()
    decoder = json.JSONDecoder(object_pairs_hook=unique_object,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    candidates = []
    for start, character in enumerate(text):
        if character != '{':
            continue
        try:
            value, end = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict) and 'status' in value:
            candidates.append((value, end))
    if len(candidates) != 1 or candidates[0][1] != len(text):
        raise ContractError('Final message must end with one unambiguous status JSON')
    status = candidates[0][0]
    if status == {'status': 'ready_for_export'}:
        return status
    if (set(status) == {'status', 'reason'} and status['status'] == 'unable_to_complete'
            and isinstance(status['reason'], str) and status['reason'].strip()):
        return status
    raise ContractError('Unknown or malformed final status JSON')


def exported_result(response, identity, *, submission=None):
    """One completion boundary; v2 trusts server execution, never chat prose."""
    results = response.get('results', [])
    if len(results) != 1 or results[0].get('task_id') != identity:
        raise ContractError('Hermes response task identity mismatch')
    result = results[0]
    if submission is None:
        if not result.get('success'):
            raise RuntimeError(result.get('error', 'Generator infrastructure error'))
        if not result.get('completed') or result.get('partial'):
            raise ContractError('Incomplete generator episode')
        last = result.get('metadata', {}).get('last_model_response')
        content = last['content'] if isinstance(last, dict) and isinstance(last.get('content'), str) else next(
            (m['value'] for m in reversed(result.get('conversations', [])) if m['from'] in {'gpt', 'assistant'}), '')
        if read_status(content)['status'] != 'ready_for_export':
            raise ContractError('Generator unable to complete')
        return result
    from taskpilot.generation.next_protocol import validate_export
    metadata = result.get('metadata') or {}
    if not isinstance(metadata, dict):
        raise ContractError('Invalid artifact submission metadata')
    receipt = metadata.get('artifact_submission') or {}
    if not isinstance(receipt, dict):
        raise ContractError('Invalid artifact submission receipt')
    if not result.get('success') and result.get('error') != 'artifact_submission_not_submitted':
        raise RuntimeError(result.get('error') or 'Artifact submission infrastructure failed')
    required = {'version', 'status', 'episode_id', 'role', 'input_digest', 'artifact_digests', 'export_sha256'}
    if not isinstance(receipt, dict) or set(receipt) != required:
        raise ContractError('No trusted artifact submission receipt')
    if (type(receipt['version']) is not int or receipt['version'] != 2 or receipt['status'] != 'accepted'
            or receipt['episode_id'] != identity or receipt['role'] != submission['role']
            or receipt['input_digest'] != submission['input_digest']):
        raise ContractError('Artifact submission identity mismatch')
    if not result.get('success') or not result.get('completed') or result.get('partial'):
        raise ContractError('Incomplete artifact submission episode')
    last = metadata.get('last_model_response') or {}
    if last.get('refusal') or last.get('finish_reason') not in {'stop', 'tool_calls'}:
        raise ContractError('Nonterminal, filtered or refused artifact submission')
    calls = last.get('tool_calls') or []
    if (len(calls) != 1 or calls[0].get('name') != 'submit_artifacts'
            or calls[0].get('arguments') != {}):
        raise ContractError('Submission was not an isolated terminal tool call')
    for reason in (metadata.get('end_reason'), result.get('end_reason')):
        if reason not in (None, 'final', 'artifact_submitted', 'submitted'):
            raise ContractError('Budget/error exit cannot be accepted as submitted')
    export = metadata.get('patch_export') or {}
    output = export.get('output')
    if not isinstance(output, str) or hashlib.sha256(output.encode('utf-8')).hexdigest() != receipt['export_sha256']:
        raise ContractError('Submitted export bytes changed')
    verdict = validate_export(export, submission)
    if not verdict.get('accepted') or verdict.get('artifact_digests') != receipt['artifact_digests']:
        raise ContractError('Submitted artifacts differ from trusted normalization')
    return result

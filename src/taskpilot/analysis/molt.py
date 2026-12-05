"""Offline JSON-only Verified archive projection; no Molt imports or pickle loads."""

import json
from pathlib import Path

from taskpilot.analysis.context import (EVIDENCE_BYTES, SOURCE_BYTES, SOURCE_TOTAL_BYTES,
    artifact_bytes, check_evidence, json_bytes, read_bytes, read_document, sha256, strict_json)
from taskpilot.contracts import ContractError, validate_document


BUDGET_REASONS = {'turn_limit', 'turn_length_truncation', 'generation_budget',
    'context_limit', 'time_limit', 'max_context_length', 'max_time', 'wait_timeout'}


def _excerpt(text, limit):
    if not isinstance(text, str):
        raise ContractError('Native evidence text must be a string')
    if len(text) <= limit:
        return text
    return text[:limit // 2] + '\n[EXCERPT: middle omitted]\n' + text[-max(0, limit // 2 - 32):]


def _under(root, name):
    if not isinstance(name, str):
        raise ContractError('Missing native artifact reference')
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ContractError('Native artifact reference must be run-relative')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ContractError('Native artifact reference escapes run root')
    return path


def _binary(value):
    return type(value) in (int, float) and value in (0, 1)


def _attempt(root, ref, archive, row, policy, reads):
    task_id, seed = archive.get('logical_task_id'), archive.get('eval_seed')
    outcome = archive.get('outcome')
    if archive.get('schema_version') != 1 or not isinstance(outcome, dict) or not isinstance(archive.get('artifacts'), dict):
        raise ContractError('Unsupported native archive')
    if Path(ref['path']).parent.name != archive.get('rollout_id'):
        raise ContractError('Native archive rollout ID does not match its directory')
    session_id = archive.get('session_id')
    if not isinstance(session_id, str) or not session_id:
        raise ContractError('Missing native session ID')
    hermes_id = task_id + '--' + session_id
    if archive.get('hermes_task_id') != hermes_id:
        raise ContractError('Native Hermes session identity mismatch')
    score, reason = outcome.get('score'), outcome.get('end_reason')
    if reason is not None and not isinstance(reason, str):
        raise ContractError('Invalid native end reason')
    infra = score is None and archive.get('error') is not None
    if (not infra and outcome.get('status') != 'returned') or (not infra and not _binary(score)):
        raise ContractError('Native archive is not a terminal scored attempt or explicit infra error')
    if infra and outcome.get('status') not in {'error', 'failed', 'cancelled'}:
        raise ContractError('Unrecognized native infrastructure terminal status')
    capture = archive.get('archive')
    if not isinstance(capture, dict) or type(capture.get('capture_complete')) is not bool:
        raise ContractError('Native attempt has invalid capture metadata')
    # Token/trace capture is independent of terminal score coverage (notably
    # typed wait timeouts). Preserve this diagnostic, never require pickle files.
    artifacts = archive.get('artifacts', {})
    proof, patch, grade, reward = {}, '', None, None

    def linked(key, *, document=True):
        path = _under(root, artifacts[key])
        raw = reads(path)
        proof[key] = dict(path=str(path), sha256=sha256(raw))
        if not document:
            return raw
        data = strict_json(raw, SOURCE_BYTES)
        if not isinstance(data, dict):
            raise ContractError('Native linked document must be an object')
        return data

    task = None
    if artifacts.get('adapter_dir'):
        task_path = _under(root, artifacts['adapter_dir'] + '/task.json')
        raw = reads(task_path)
        task = strict_json(raw, SOURCE_BYTES)
        proof['task'] = dict(path=str(task_path), sha256=sha256(raw))
        if not isinstance(task, dict) or task.get('task_id') != hermes_id or task.get('base_commit') != row['official']['base_commit']:
            raise ContractError('Native task/dataset base commit identity mismatch')
    if not infra and task is None:
        raise ContractError('Scored native attempt requires task.json')
    if artifacts.get('patch'):
        patch_raw = linked('patch', document=False)
        try:
            patch = _excerpt(patch_raw.decode('utf-8'), 1200)
        except UnicodeError:
            if not infra:
                raise ContractError('Scored native patch must be UTF-8') from None
            patch = '[Non-UTF8 patch omitted; infrastructure attempt excluded]'
    if artifacts.get('grading'):
        grade = linked('grading')
        if (grade.get('instance_id') != task_id or grade.get('rollout_id') != hermes_id
                or 'patch' not in proof or grade.get('patch_sha256') != proof['patch']['sha256']):
            raise ContractError('Native grading identity or patch SHA mismatch')
    if artifacts.get('reward'):
        reward = linked('reward')
        if reward.get('score_policy') != policy or reward.get('score') != score:
            raise ContractError('Native reward policy/final score mismatch')
        if reward.get('end_reason') != reason or reward.get('truncated') != outcome.get('truncated'):
            raise ContractError('Native reward termination mismatch')
    if not infra and reward is None:
        raise ContractError('Scored native attempt requires explicit scoring policy evidence')
    raw_score = reward.get('raw_score') if reward else None
    if raw_score is not None and not _binary(raw_score):
        raise ContractError('Native raw score must be binary or null')
    if infra:
        category = 'infra_error'
    elif reason == 'protocol_failure':
        if score != 0:
            raise ContractError('Native protocol failure cannot pass')
        category = 'protocol_failure'
    elif outcome.get('truncated') is True:
        if score != 0 or reason not in BUDGET_REASONS:
            raise ContractError('Budget failure must be zero under Verified policy')
        category = 'budget_failure'
    elif reason == 'natural_finish' and _binary(raw_score) and grade and grade.get('status') == 'ok':
        if score != raw_score or grade.get('reward') != raw_score:
            raise ContractError('Native natural outcome disagrees with raw grading')
        category = 'pass' if score == 1 else 'failure'
    else:
        raise ContractError('Native termination has no supported outcome mapping')
    result = None
    response = archive.get('hermes_response')
    if response is not None and not isinstance(response, dict):
        raise ContractError('Native Hermes response must be an object')
    results = (response or {}).get('results', [])
    if not isinstance(results, list):
        raise ContractError('Native Hermes results must be a list')
    if results:
        if len(results) != 1 or not isinstance(results[0], dict) or results[0].get('task_id') != hermes_id:
            raise ContractError('Native conversation task identity mismatch')
        result = results[0]
    transcript = []
    if result:
        conversation = result.get('conversations', [])
        if not isinstance(conversation, list) or any(not isinstance(m, dict) for m in conversation):
            raise ContractError('Invalid native conversation')
        for message in conversation:
            if message.get('from') in {'gpt', 'assistant', 'tool'} and isinstance(message.get('value'), str):
                transcript.append(message['from'] + ': ' + _excerpt(message['value'], 600))
    report = (grade or {}).get('report') or {}
    if not isinstance(report, dict):
        raise ContractError('Invalid native grading report')
    feedback = {key: report[key] for key in ('resolved', 'patch_successfully_applied',
        'f2p_failure', 'p2p_failure') if key in report}
    # Only bounded excerpts and evidence hashes cross the adapter. Never copy
    # environment/runtime, initialization commands or the full harness report.
    # Put behavioral evidence before long provenance paths: downstream bounded
    # excerpts must retain the failure feedback, not just a list of filenames.
    evidence = json.dumps(dict(test_feedback_excerpt=_excerpt(json_bytes(feedback).decode(), 1200),
        transcript_excerpt=_excerpt('\n'.join(transcript), 2400), patch_excerpt=patch,
        capture_complete=capture['capture_complete'], source_artifacts=proof),
        ensure_ascii=False, indent=2, allow_nan=False)
    return dict(seed=seed, outcome=category, raw_score=raw_score,
        end_reason=reason or 'infra_error', evidence=_excerpt(evidence, 8000), source_ref=ref)


def export_molt(selection_path, output_file):
    """Export exactly one explicitly selected completed sweep, never discover stages.

    Native archives do not prove checkpoint/stage membership. The selection is
    an operator attestation, even after all cross-file consistency checks pass.
    """
    selection, _ = read_document(selection_path, 8 * 1024 * 1024)
    validate_document('molt-validation-selection', selection)
    if len(selection['archive_refs']) > 32000:
        raise ContractError('Native selection exceeds archive count limit')
    root = Path(selection['run_root']).resolve(strict=True)
    manifest_raw = artifact_bytes(selection['dataset']['manifest_ref'], SOURCE_BYTES)
    manifest = strict_json(manifest_raw, SOURCE_BYTES)
    if type(manifest) is not dict or type(manifest.get('tasks')) is not list or not manifest['tasks']:
        raise ContractError('Expected a frozen SWE validation manifest with tasks')
    rows = {}
    for row in manifest['tasks']:
        if not isinstance(row, dict) or not isinstance(row.get('official'), dict):
            raise ContractError('Invalid validation manifest task')
        task_id = row.get('instance_id')
        if not isinstance(task_id, str) or task_id in rows:
            raise ContractError('Duplicate or missing validation manifest task ID')
        official = row['official']
        if any(not isinstance(official.get(key), str) or not official[key].strip()
               for key in ('problem_statement', 'repo', 'base_commit')):
            raise ContractError('Validation task lacks statement/repository/base commit')
        rows[task_id] = row
    if len(selection['archive_refs']) != len(rows) * len(selection['seeds']):
        raise ContractError('Incomplete validation sweep membership')
    total = 0

    def reads(path):
        nonlocal total
        raw = read_bytes(path, SOURCE_BYTES)
        total += len(raw)
        if total > SOURCE_TOTAL_BYTES:
            raise ContractError('Native selection exceeds total input byte limit')
        return raw

    attempts = {task_id: {} for task_id in rows}
    paths = set()
    for ref in selection['archive_refs']:
        path = Path(ref['path']).resolve(strict=True)
        if not path.is_relative_to(root) or path in paths:
            raise ContractError('Duplicate native archive or archive outside run root')
        paths.add(path)
        raw = reads(path)
        if sha256(raw) != ref['sha256']:
            raise ContractError('Native archive SHA mismatch')
        archive = strict_json(raw, SOURCE_BYTES)
        if not isinstance(archive, dict):
            raise ContractError('Native archive must be an object')
        task_id, seed = archive.get('logical_task_id'), archive.get('eval_seed')
        if not isinstance(task_id, str) or task_id not in rows or type(seed) is not int or seed not in selection['seeds']:
            raise ContractError('Native task/seed outside the selected evaluation')
        sampling = archive.get('sampling')
        if not isinstance(sampling, dict) or sampling.get('temperature') != selection['budget']['temperature']:
            raise ContractError('Native sampling temperature differs from selected budget')
        if seed in attempts[task_id]:
            raise ContractError('Duplicate native task/seed attempt')
        attempts[task_id][seed] = _attempt(root, ref, archive, rows[task_id], selection['scoring_policy'], reads)
    tasks = []
    for task_id, row in sorted(rows.items()):
        if set(attempts[task_id]) != set(selection['seeds']):
            raise ContractError('Incomplete validation task/seed coverage')
        tasks.append(dict(task_id=task_id, statement=_excerpt(row['official']['problem_statement'], 16000),
            repository=row['official']['repo'], attempts=[attempts[task_id][seed] for seed in selection['seeds']]))
    evidence = dict(schema_version=1, evaluation_id=selection['evaluation_id'], solver=selection['solver'],
        dataset=dict(dataset_id=selection['dataset']['dataset_id'], revision=selection['dataset']['revision'],
            manifest_sha256=sha256(manifest_raw)), seeds=selection['seeds'], budget=selection['budget'],
        scoring_policy=selection['scoring_policy'], expected_task_ids=sorted(rows), tasks=tasks)
    check_evidence(evidence)
    raw = json_bytes(evidence)
    if len(raw) > EVIDENCE_BYTES:
        raise ContractError('Normalized evidence exceeds size limit')
    output_file = Path(output_file).absolute()
    with output_file.open('xb') as stream:
        import os
        os.fchmod(stream.fileno(), 0o600)
        stream.write(raw)
    return dict(path=str(output_file), sha256=sha256(raw))

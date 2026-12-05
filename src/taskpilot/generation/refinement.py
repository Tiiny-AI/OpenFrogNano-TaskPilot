"""Teacher-only feedback snapshots, native Hermes mounts and immutable revisions."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
from taskpilot.generation.environments import encoded, write
from taskpilot.lifecycle import attempt_counts, calibration_metric, required_final_successes
from taskpilot.adapters.interfaces import solver_failure_artifact_keys


def feedback_counts(bundle, summary, target):
    """Describe both admission axes using the checked summary's frozen policy."""
    from taskpilot.lifecycle import admission_success_counts
    accepted = admission_success_counts(summary['N'], target)
    policy = load_calibration_context(bundle, summary['context_ref']).config['admission']
    counts = {key: summary[key] for key in ('N', 'valid_attempts', 'successes')}
    goal = dict(rule=target if isinstance(target, str) else 'success_counts', accepted_success_counts=accepted,
        direction='below_target' if summary['successes'] < min(accepted) else 'above_target')
    require_final_majority = policy.get('require_final_majority', False)
    minimum = required_final_successes(summary['successes'], policy.get('min_final_successes'), require_final_majority)
    if minimum is not None:
        goal['min_final_successes'] = minimum
        counts.update({key: summary[key] for key in ('final_successes', 'truncated_successes')})
        if summary['successes'] in accepted and summary['final_successes'] < minimum:
            goal['direction'] = 'insufficient_final_successes'
    if require_final_majority:
        goal['require_final_majority'] = True
    if 'success_metric' in policy or require_final_majority:
        goal['success_metric'] = calibration_metric(policy)
        counts.update({key: summary[key] for key in
                       ('success_metric', 'graded_successes', 'final_successes', 'truncated_successes')})
    return goal, counts


def public_feedback(bundle, task_path, target):
    """Outcome-only feedback for the issue author, without answer artifacts."""
    bundle = Path(bundle)
    package = load_task_package(bundle, task_path)
    summary = check_calibration_summary(bundle, f"calibration/{package.task['task_id']}/summary.json")
    if summary['admission'] != 'refinement_required':
        raise ContractError('Refine requires complete, off-target calibration')
    goal, counts = feedback_counts(bundle, summary, target)
    metric = calibration_metric(load_calibration_context(bundle, summary['context_ref']).config['admission'])
    attempts = []
    for ref in summary['attempts']:
        attempt = read_json_file(_artifact(bundle, ref))[0]
        grade = read_json_file(_artifact(bundle, attempt['grade_ref']))[0] if attempt['grade_ref'] else None
        valid, success, _, _ = attempt_counts(attempt, grade, metric=metric)
        if not valid:
            raise ContractError('Infrastructure errors cannot become refinement feedback')
        attempts.append({key: attempt[key] for key in ('attempt_id', 'seed', 'end_reason')})
        attempts[-1].update(valid=valid, success=success)
    return dict(feedback_version=1, parent_identity=dict(task_id=package.task['task_id'],
        revision=package.task['revision'], task_sha256=summary['task_sha256']),
        target=goal, calibration=counts,
        attempts=sorted(attempts, key=lambda row: row['seed']))


def snapshot(bundle, task_path, destination, target):
    bundle, destination = Path(bundle).resolve(), Path(destination).resolve()
    package = load_task_package(bundle, task_path)
    task = package.task
    summary_path = f"calibration/{task['task_id']}/summary.json"
    summary = check_calibration_summary(bundle, summary_path)
    metric = calibration_metric(load_calibration_context(bundle, summary['context_ref']).config['admission'])
    if summary['admission'] != 'refinement_required':
        raise ContractError('Refine requires complete, off-target calibration')
    destination.mkdir(parents=True, exist_ok=False)

    def copy(source, relative):
        source = Path(source)
        if source.is_symlink() or not source.is_file():
            raise ContractError('Snapshot requires regular source files')
        return write(destination, relative, source.read_bytes())

    copy(bundle / task_path, 'parent/task.json')
    write(destination, 'parent/problem_statement.md', task['problem_statement'].encode())
    paths = [task['environment_ref']['path'], package.environment['existing_tests']['path'],
             task['gold_patch_ref']['path'], package.gold['patch']['path'],
             task['grading_ref']['path'], package.grading['hidden_test_patch']['path'],
             'generation/candidate.json', task['provenance_ref']['path']]
    paths.extend(ref['path'] for ref in package.provenance['records'])
    for path in sorted(set(paths)):
        copy(bundle / path, 'parent/' + path)
    rows, by_seed, index = [], {}, []
    for ref in summary['attempts']:
        attempt = read_json_file(_artifact(bundle, ref))[0]
        trace_ref = attempt['trace_ref']
        if trace_ref is None:
            raise ContractError('Calibration attempt lacks full trace')
        original_trace = _artifact(Path(trace_ref['path']).parent, dict(trace_ref, path=Path(trace_ref['path']).name))
        trace = read_json_file(original_trace)[0]
        results = trace.get('results', [])
        if len(results) != 1 or results[0].get('task_id') != attempt['attempt_id']:
            raise ContractError('Trajectory identity mismatch')
        result = results[0]
        messages = result.get('metadata', {}).get('messages')
        if not isinstance(messages, list) or not messages:
            raise ContractError('Trajectory lacks complete recorded messages')
        grade = read_json_file(_artifact(bundle, attempt['grade_ref']))[0] if attempt['grade_ref'] else None
        valid, success, _, _ = attempt_counts(attempt, grade, metric=metric)
        if not valid:
            raise ContractError('Infrastructure errors cannot become refinement feedback')
        prefix = 'trajectories/seed-' + str(attempt['seed'])
        copy(original_trace, prefix + '/trace.json')
        write(destination, prefix + '/messages.jsonl', ''.join(json.dumps(dict(message_index=i, message=m),
              ensure_ascii=False) + '\n' for i, m in enumerate(messages)).encode())
        if attempt['patch_ref']:
            copy(_artifact(bundle, attempt['patch_ref']), prefix + '/solver.patch')
        logs = []
        failure = None
        if attempt.get('grading_failure_ref'):
            failure = read_json_file(_artifact(bundle, attempt['grading_failure_ref']))[0]
            failure = deepcopy(failure)
            keys = solver_failure_artifact_keys(failure)
            for key in keys:
                ref = failure['attribution'][key]
                p = Path(ref['path'])
                rel = prefix + '/logs/' + key + ('.json' if key in {'validation_ref', 'report_ref'} else '.log')
                copy(_artifact(p.parent, dict(ref, path=p.name)), rel)
                ref['path'] = '/taskpilot-input/' + rel
                logs.append(ref['path'])
            failure['logs'] = [failure['attribution'][key] for key in keys]
            write(destination, prefix + '/grading-failure.json', encoded(failure))
        if grade:
            for i, ref in enumerate(grade['logs']):
                p = Path(ref['path'])
                if 'test.log' not in p.name and p.suffix != '.xml':
                    continue
                source = _artifact(p.parent, dict(ref, path=p.name))
                rel = prefix + '/logs/' + str(i).zfill(3) + '-' + p.name
                copy(source, rel)
                logs.append('/taskpilot-input/' + rel)
        score = dict(success=success, error=attempt['error'], tests=grade['tests'] if grade else [], logs=logs)
        if failure:
            score['grading_failure_path'] = '/taskpilot-input/' + prefix + '/grading-failure.json'
        write(destination, prefix + '/score.json', encoded(score))
        row = dict(attempt_id=attempt['attempt_id'], seed=attempt['seed'], valid=valid, success=success,
            end_reason=attempt['end_reason'], runner_end_reason=result.get('end_reason'),
            failed_tests=[t['test_id'] for t in score['tests'] if t['outcome'] != 'pass'],
            message_count=len(messages), trace_path='/taskpilot-input/' + prefix + '/trace.json',
            messages_path='/taskpilot-input/' + prefix + '/messages.jsonl',
            patch_path='/taskpilot-input/' + prefix + '/solver.patch' if attempt['patch_ref'] else None,
            score_path='/taskpilot-input/' + prefix + '/score.json', test_logs=logs)
        rows.append(row)
        by_seed[attempt['seed']] = messages
        index.append(dict(row, original_trace_sha256=trace_ref['sha256']))
    rows.sort(key=lambda row: row['seed'])
    representatives = []
    for success in (True, False):
        matching = [row for row in rows if row['success'] == success]
        if not matching:
            continue
        row = matching[0]
        messages = by_seed[row['seed']]
        chosen = {next((i for i in reversed(range(len(messages))) if messages[i].get('role') == role), None)
                  for role in ('assistant', 'tool')}
        excerpts = []
        for i in sorted(chosen - {None}):
            raw = json.dumps(messages[i], ensure_ascii=False)
            excerpts.append(dict(message_index=i, excerpt=raw[:1200], character_start=0,
                character_end=min(1200, len(raw)), total_characters=len(raw), truncated=len(raw) > 1200))
        representatives.append(dict(attempt_id=row['attempt_id'], seed=row['seed'], success=success,
            messages_path=row['messages_path'], selection='lowest seed in outcome class', excerpts=excerpts))
    goal, counts = feedback_counts(bundle, summary, target)
    feedback = dict(feedback_version=1, parent_identity=dict(task_id=task['task_id'], revision=task['revision'],
        task_sha256=summary['task_sha256']), target=goal, calibration=counts, attempts=rows,
        representatives=representatives, trajectory_index_path='/taskpilot-input/trajectories/index.json')
    feedback['calibration']['resolve_rate'] = summary['successes'] / summary['N']
    write(destination, 'feedback.json', encoded(feedback))
    write(destination, 'trajectories/index.json', encoded(dict(index_version=1, attempts=index)))
    manifest = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in destination.rglob('*') if p.is_file()}
    manifest_ref = write(destination, 'input-manifest.json', encoded(dict(snapshot_version=1, files=manifest)))
    return feedback, manifest_ref


def render(prompt, package, feedback, author, *, assignment=None):
    task = package.task
    prompt_feedback = {key: value for key, value in feedback.items() if key != 'representatives'}
    context = dict(task_id=task['task_id'], parent_revision=task['revision'],
        authoring={key: author[key] for key in ('allowed_implementation_roots',
                    'allowed_new_hidden_test_pattern', 'allowed_categories')},
        candidate_path='/taskpilot-input/parent/generation/candidate.json',
        problem_statement_path='/taskpilot-input/parent/problem_statement.md',
        gold_patch_path='/taskpilot-input/parent/' + package.gold['patch']['path'],
        hidden_test_patch_path='/taskpilot-input/parent/' + package.grading['hidden_test_patch']['path'],
        grading_manifest_path='/taskpilot-input/parent/' + task['grading_ref']['path'])
    values = dict(ENVIRONMENT_JSON=json.dumps(package.environment, ensure_ascii=False, indent=2),
        PARENT_CONTEXT_JSON=json.dumps(context, ensure_ascii=False, indent=2),
        PARENT_PROBLEM_STATEMENT=task['problem_statement'], CALIBRATION_FEEDBACK_JSON=json.dumps(prompt_feedback, ensure_ascii=False, indent=2))
    if set(re.findall(r'{{([A-Z_]+)}}', prompt['user_template'])) != set(values):
        raise ContractError('Unsupported refinement prompt placeholders')
    user = prompt['user_template']
    for key, value in values.items():
        user = user.replace('{{' + key + '}}', value)
    system = prompt['system']
    if assignment is not None:
        from taskpilot.planning_runtime import AUTHOR_SYSTEM
        system += AUTHOR_SYSTEM
        user += '\n\nAUTHOR_ASSIGNMENT_JSON\n' + json.dumps(assignment, ensure_ascii=False, indent=2)
    return dict(prompt_version=prompt['prompt_version'], system=system, user=user)


def payload(config, package, rendered, inputs, manifest_ref, *, artifact_submission=None):
    from taskpilot.generation.quality_repair import payload as author_payload
    kwargs = {'artifact_submission': artifact_submission} if artifact_submission is not None else {}
    return author_payload(config, package, rendered, inputs, manifest_ref, operation='refinement', **kwargs)


def decode(metadata, limits=None):
    from taskpilot.generation.bundle import decode_export
    return decode_export(metadata, limits)


def build_revision(parent_root, parent_path, destination, files, records, generator, run_id):
    from taskpilot.generation.quality_repair import _hidden
    from taskpilot.generation.task_revision import build_revision as build_complete_revision
    from taskpilot.generation import exporter
    parent_root = Path(parent_root)
    parent = load_task_package(parent_root, parent_path)
    candidate = exporter.decode(files['candidate.json'])
    previous = exporter.decode((parent_root/'generation/candidate.json').read_bytes())
    old = _hidden(_artifact(parent_root, parent.grading['hidden_test_patch']).read_bytes(), previous['hidden_test_files'])
    new = _hidden(files['hidden-tests.patch'], candidate['hidden_test_files'])
    changes = dict(change_version=1, rationale=candidate['rationale'],
        parent_revision=parent.task['revision'],
        statement_changed=files['problem_statement.md'] != parent.task['problem_statement'].encode(),
        gold_changed=hashlib.sha256(files['implementation.patch']).hexdigest() != parent.gold['patch']['sha256'],
        tests=[dict(path=name, change='added' if name not in old else 'removed' if name not in new else
                    'modified' if old[name] != new[name] else 'retained',
                    before_sha256=hashlib.sha256(old[name]).hexdigest() if name in old else None,
                    after_sha256=hashlib.sha256(new[name]).hexdigest() if name in new else None)
               for name in sorted(set(old) | set(new))])
    records = dict(records, **{
        'changes.json': encoded(changes),
        'parent-candidate.json': encoded(previous),
        'parent-gold.patch': _artifact(parent_root, parent.gold['patch']).read_bytes(),
        'parent-hidden-tests.patch': _artifact(parent_root, parent.grading['hidden_test_patch']).read_bytes()})
    return build_complete_revision(parent_root, parent_path, destination, files, records, generator, run_id,
                                   kind_prefix='refinement')

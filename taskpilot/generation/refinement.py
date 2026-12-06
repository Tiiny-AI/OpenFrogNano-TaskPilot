"""Public difficulty feedback and complete issue-first revisions."""

import hashlib
from pathlib import Path

from taskpilot.contracts import ContractError, load_task_package
from taskpilot.contracts.bundle import _artifact, read_json_file
from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
from taskpilot.generation.environments import encoded, write
from taskpilot.lifecycle import attempt_counts, calibration_metric, required_final_successes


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

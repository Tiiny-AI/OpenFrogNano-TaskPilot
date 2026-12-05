"""Synthesis calibration: a validated patch is a solve even at a budget end."""
import asyncio
import json

import pytest

from taskpilot.adapters.molt_runtime import normalized_end_reason
from taskpilot.calibration import save
from taskpilot.contracts.dataset import check_calibration_summary
from taskpilot.contracts.shapes import ContractError
from taskpilot.generation import quality
from taskpilot.generation.environments import encoded
from taskpilot.lifecycle import attempt_outcome
from test_calibration import case, Solver, Grader, run
from test_generation import author
from test_molt_runtime import episode
from test_refinement import round_setup


BUDGET_ENDS = ['max_context', 'max_tokens', 'max_turns', 'max_time']


@pytest.mark.parametrize('reason', BUDGET_ENDS)
@pytest.mark.parametrize('passed', [False, True])
def test_budget_end_success_is_decided_by_the_patch(reason, passed):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=None)
    grade = dict(success=passed)
    assert attempt_outcome(attempt, grade) == (True, passed)
    assert grade['success'] is passed
    assert attempt['end_reason'] == reason and attempt['error'] is None


@pytest.mark.parametrize('reason', ['final', *BUDGET_ENDS])
@pytest.mark.parametrize('passed', [False, True])
def test_success_requires_a_passing_patch_without_an_error(reason, passed):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=None)
    assert attempt_outcome(attempt, dict(success=passed)) == (True, passed)
    attempt['patch_ref'] = None
    assert attempt_outcome(attempt, dict(success=passed)) == (True, False)


@pytest.mark.parametrize('reason', ['final', *BUDGET_ENDS])
@pytest.mark.parametrize('error,expected', [
    ('infra_error', (False, False)),
    ('protocol_failure', (True, False)),
    ('task_failure', (True, False)),
])
def test_existing_error_precedence_is_preserved(reason, error, expected):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=dict(kind=error))
    assert attempt_outcome(attempt, dict(success=True)) == expected


@pytest.mark.parametrize('raw,expected', [
    ('natural_finish', 'final'),
    ('turn_length_truncation', 'max_tokens'),
    ('turn_limit', 'max_turns'),
    ('time_limit', 'max_time'),
    ('generation_budget', 'max_tokens'),
])
def test_hermes_reason_aliases_are_normalized_before_calibration(episode, raw, expected):
    runtime, request, result = episode
    result['end_reason'] = raw
    outcome = asyncio.run(runtime.rollout(request))
    assert outcome.end_reason == expected
    assert outcome.patch_path.read_bytes() == b'implementation patch\n'
    archived = json.loads(outcome.trace_path.read_text())['results'][0]
    assert archived['end_reason'] == raw
    attempt = dict(end_reason=outcome.end_reason, patch_ref={'path': 'solver.patch'}, error=None)
    assert attempt_outcome(attempt, dict(success=True)) == (True, True)


def test_length_alias_still_distinguishes_remaining_context_from_per_turn_limit():
    wire = [dict(prompt_tokens=900, sampling=dict(max_tokens=124))]
    assert normalized_end_reason('turn_length_truncation', 1, wire, dict(max_context_tokens=1024)) == 'max_context'
    assert normalized_end_reason('unrecognized', 0, [], dict(max_context_tokens=1024)) == 'unrecognized'


@pytest.mark.parametrize('reason', BUDGET_ENDS)
def test_full_calibration_counts_a_budget_ended_passing_patch_as_success(case, reason):
    root, config = case
    solver, grader = Solver(root, end_reason=reason), Grader()
    summary = run(root, config, solver, grader)
    assert (summary['N'], summary['valid_attempts'], summary['successes'], summary['admission']) == (
        2, 2, 1, 'admitted')
    assert len(solver.calls) == len(grader.calls) == 2
    attempt = json.loads(next(root.glob('calibration/task-001/*s101/attempt.json')).read_text())
    raw_grade = json.loads((root/attempt['grade_ref']['path']).read_text())
    assert raw_grade['success'] is True and all(t['outcome'] == 'pass' for t in raw_grade['tests'])
    assert attempt['end_reason'] == reason and attempt['error'] is None
    assert attempt['patch_ref'] and attempt['trace_ref']
    assert quality.first_success(root, 'tasks/task-001/r1.json', [101, 102])['attempt']['seed'] == 101
    path = 'calibration/task-001/summary.json'
    assert check_calibration_summary(root, path) == summary
    # A stale strict count cannot silently pass the updated publication check.
    save(root/path, dict(summary, successes=0, admission='admitted'))
    with pytest.raises(ContractError, match='校准汇总计数'):
        check_calibration_summary(root, path)


def test_budget_ended_passing_patches_count_toward_admission(round_setup):
    from test_quality import configure_round, execute_round, review_transport
    x = round_setup
    config = configure_round(x)
    config['admission']['success_counts'] = [3, 4]
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 4}
    x['controls']['end_reasons'] = {(1, 42): 'max_context', (1, 43): 'max_turns'}
    transport, _ = review_transport(x)
    result = execute_round(x, transport)
    assert result['target_met'] and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8
    selected = result['selected'][0]
    assert selected['revision'] == 1
    initial = x['output']/'candidates'/selected['task_id']/'initial/bundle'
    summary = check_calibration_summary(initial, f"calibration/{selected['task_id']}/summary.json")
    assert (summary['valid_attempts'], summary['successes'], summary['admission']) == (8, 4, 'admitted')
    first = quality.first_success(initial, f"tasks/{selected['task_id']}/r1.json", list(range(42, 50)))
    assert first['attempt']['seed'] == 42 and first['attempt']['end_reason'] == 'max_context'


def test_budget_ended_wrong_patches_remain_failures_and_reach_refinement_feedback(round_setup):
    from test_quality import configure_round, execute_round, review_transport
    x = round_setup
    config = configure_round(x)
    config['admission']['success_counts'] = [3, 4]
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 0, 2: 4}
    x['controls']['end_reasons'] = {(1, 42): 'max_context', (1, 43): 'max_turns'}
    transport, seen = review_transport(x)
    result = execute_round(x, transport)
    assert result['target_met'] and result['refinement_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    selected = result['selected'][0]
    assert selected['revision'] == 2
    initial = x['output']/'candidates'/selected['task_id']/'initial/bundle'
    summary = check_calibration_summary(initial, f"calibration/{selected['task_id']}/summary.json")
    assert (summary['valid_attempts'], summary['successes'], summary['admission']) == (8, 0, 'refinement_required')
    assert quality.first_success(initial, f"tasks/{selected['task_id']}/r1.json", list(range(42, 50))) is None
    inputs = x['output']/'candidates'/selected['task_id']/'refinement/from-r1/input'
    feedback = json.loads((inputs/'feedback.json').read_text())
    assert feedback['calibration']['successes'] == 0 and feedback['calibration']['resolve_rate'] == 0.0
    for seed, reason in [(42, 'max_context'), (43, 'max_turns')]:
        row = next(a for a in feedback['attempts'] if a['seed'] == seed)
        score = json.loads((inputs/row['score_path'].removeprefix('/taskpilot-input/')).read_text())
        assert row['valid'] and not row['success'] and row['end_reason'] == reason
        assert row['failed_tests']
        assert score['success'] is False
    post_reviews = [identity for stage, identity, _ in seen if stage == 'post_review']
    assert len(post_reviews) == 1 and post_reviews[0]['task_revision'] == 2

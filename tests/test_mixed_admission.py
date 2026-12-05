"""Mixed total/final-success admission, using only offline backend fixtures."""
from copy import deepcopy
import json

from jsonschema import Draft202012Validator
import pytest

from taskpilot import lifecycle, runner
from taskpilot.config import validate_run_semantics
from taskpilot.contracts import ContractError, schema_document, solver_row, validate_document
from taskpilot.contracts.bundle import load_task_package
from taskpilot.contracts.dataset import check_calibration_summary, check_dataset
from taskpilot.generation import quality, refinement
from taskpilot.generation.environments import encoded
from taskpilot.generation.solver_feedback import difficulty_band
from test_generation import author, offline_task_images
from test_refinement import round_setup
from test_runner import cli_args
from test_runtime_protocols import RECORDS, builder, example, read, reseal


BUDGET_ENDS = ('max_context', 'max_tokens', 'max_turns', 'max_time')
TARGET = lifecycle.admission_target(1, [2, 3, 4, 5])


@pytest.mark.parametrize('total,final', [(total, final) for total in range(9)
                                        for final in range(total + 1)])
def test_n8_total_final_matrix_requires_both_independent_conditions(total, final):
    expected = 'admitted' if 2 <= total <= 5 and final >= 2 else 'refinement_required'
    assert lifecycle.admission_decision(8, 8, total, TARGET,
        final_successes=final, min_final_successes=2) == expected


def test_n8_strict_majority_requires_a_complete_calibration_and_rejects_ties():
    for valid in range(9):
        for total in range(valid + 1):
            for final in range(total + 1):
                expected = 'admitted' if 2 <= total <= 5 and 2*final > total else 'refinement_required'
                assert lifecycle.admission_decision(
                    8, valid, total, TARGET, final_successes=final, require_final_majority=True,
                ) == ('incomplete' if valid < 8 else expected), (valid, total, final)


@pytest.mark.parametrize('valid,total,final', [(valid, total, final)
    for valid in range(8) for total in range(valid + 1) for final in range(total + 1)])
def test_partial_valid_denominator_never_admits_even_when_both_floors_pass(valid, total, final):
    assert lifecycle.admission_decision(8, valid, total, TARGET,
        final_successes=final, min_final_successes=2) == 'incomplete'


@pytest.mark.parametrize('reason', ('final', *BUDGET_ENDS))
@pytest.mark.parametrize('passed', [False, True])
@pytest.mark.parametrize('has_patch', [False, True])
def test_attempt_counts_separate_final_from_all_four_budget_successes(reason, passed, has_patch):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'} if has_patch else None, error=None)
    grade = dict(success=passed)
    before = deepcopy((attempt, grade))
    success = passed and has_patch
    assert lifecycle.attempt_counts(attempt, grade) == (
        True, success, success and reason == 'final', success and reason in BUDGET_ENDS)
    assert lifecycle.attempt_outcome(attempt, grade) == (True, success)
    assert (attempt, grade) == before


@pytest.mark.parametrize('reason', ('final', *BUDGET_ENDS))
@pytest.mark.parametrize('error,valid', [('infra_error', False), ('protocol_failure', True), ('task_failure', True)])
def test_passing_grade_cannot_override_existing_attempt_error_precedence(reason, error, valid):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=dict(kind=error))
    assert lifecycle.attempt_counts(attempt, dict(success=True)) == (valid, False, False, False)


@pytest.mark.parametrize('reason,valid', [('infra_error', False), ('protocol_failure', True)])
def test_attempt_end_reason_error_precedence_without_error_object(reason, valid):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=None)
    assert lifecycle.attempt_counts(attempt, dict(success=True)) == (valid, False, False, False)


@pytest.mark.parametrize('reason', ('final', *BUDGET_ENDS))
def test_ungraded_patch_is_not_a_success_in_either_count(reason):
    attempt = dict(end_reason=reason, patch_ref={'path': 'solver.patch'}, error=None)
    assert lifecycle.attempt_counts(attempt, None) == (True, False, False, False)


def test_attempt_counts_delegates_legacy_outcome_instead_of_reimplementing_it(monkeypatch):
    calls = []
    attempt, grade = dict(end_reason='final'), dict(success=True)
    def outcome(actual_attempt, actual_grade):
        calls.append((actual_attempt, actual_grade))
        return True, False
    monkeypatch.setattr(lifecycle, 'attempt_outcome', outcome)
    assert lifecycle.attempt_counts(attempt, grade) == (True, False, False, False)
    assert calls == [(attempt, grade)]


@pytest.mark.parametrize('minimum', [-1, 9, True, False, 2.0, '2'])
def test_final_floor_is_an_exact_nonnegative_integer_bounded_by_n(minimum):
    with pytest.raises(ContractError):
        lifecycle.admission_decision(8, 8, 4, TARGET,
            final_successes=4, min_final_successes=minimum)


@pytest.mark.parametrize('final', [-1, 5, True, False, 2.0, '2'])
def test_final_count_is_exact_and_cannot_exceed_total(final):
    with pytest.raises(ContractError):
        lifecycle.admission_decision(8, 8, 4, TARGET,
            final_successes=final, min_final_successes=2)


@pytest.mark.parametrize('valid', [0, 7, 8])
def test_configured_policy_requires_final_count_even_when_calibration_is_incomplete(valid):
    with pytest.raises(ContractError):
        lifecycle.admission_decision(8, valid, min(valid, 4), TARGET, min_final_successes=2)


@pytest.mark.parametrize('target', [lifecycle.admission_target(1, [2, 3]),
                                    lifecycle.admission_target(1), lifecycle.admission_target(5)])
def test_floor_must_be_feasible_for_some_accepted_total(target):
    with pytest.raises(ContractError):
        lifecycle.admission_decision(8, 8, 5, target,
            final_successes=5, min_final_successes=5)


def test_final_floor_can_equal_n_when_total_policy_allows_all_n():
    target = lifecycle.admission_target(1, [8])
    assert lifecycle.admission_decision(8, 8, 8, target,
        final_successes=8, min_final_successes=8) == 'admitted'
    assert lifecycle.admission_decision(8, 8, 8, target,
        final_successes=7, min_final_successes=8) == 'refinement_required'


def test_final_floor_does_not_remove_lower_total_counts_from_the_frozen_policy():
    # One accepted total may be infeasible, provided another can meet the floor.
    target = lifecycle.admission_target(1, [1, 4])
    assert lifecycle.admission_decision(8, 8, 1, target,
        final_successes=1, min_final_successes=2) == 'refinement_required'
    assert lifecycle.admission_decision(8, 8, 4, target,
        final_successes=2, min_final_successes=2) == 'admitted'


@pytest.mark.parametrize('total', range(9))
def test_omission_keeps_legacy_decisions_and_zero_floor_accepts_budget_only(total):
    expected = 'admitted' if total in (2, 3, 4, 5) else 'refinement_required'
    assert lifecycle.admission_decision(8, 8, total, TARGET) == expected
    assert lifecycle.admission_decision(8, 8, total, TARGET,
        final_successes=0, min_final_successes=0) == expected


@pytest.mark.parametrize('minimum', [0, 2])
def test_cli_omits_default_none_but_freezes_explicit_floor(example, tmp_path, minimum):
    args = cli_args(example, tmp_path/'unused') + ['--admission.success_counts', '2', '3', '4', '5']
    parsed = runner.parser().parse_args(args)
    assert vars(parsed)['admission.min_final_successes'] is None
    root, legacy = runner.build_config(parsed)
    assert 'min_final_successes' not in legacy['admission']
    mixed = runner.build_config(runner.parser().parse_args(args + ['--admission.min_final_successes', str(minimum)]))[1]
    assert mixed['admission'] == dict(legacy['admission'], min_final_successes=minimum)
    assert mixed['admission']['success_counts'] == [2, 3, 4, 5]
    assert not root.exists()


@pytest.mark.parametrize('value', ['null', 'true', '2.0', '-1', '9', '6'])
def test_cli_rejects_invalid_or_infeasible_floor_without_creating_run(example, tmp_path, value):
    root = tmp_path/'invalid-run'
    args = cli_args(example, root) + ['--admission.success_counts', '2', '3', '4', '5',
                                    '--admission.min_final_successes', value]
    with pytest.raises((SystemExit, ContractError, ValueError)):
        runner.build_config(runner.parser().parse_args(args))
    assert not root.exists()


@pytest.mark.parametrize('value', [None, True, False, -1, '2', 2.5])
def test_host_and_exported_schema_reject_null_bool_or_noninteger_floor(example, tmp_path, value):
    config = runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path/'unused')))[1]
    config['admission']['min_final_successes'] = value
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert list(Draft202012Validator(schema_document('run-config')).iter_errors(config))


@pytest.mark.parametrize('minimum,counts', [(9, [2, 3, 4, 5]), (6, [2, 3, 4, 5]), (5, [2, 3])])
def test_run_semantics_reject_bounded_or_target_infeasible_floor(example, tmp_path, minimum, counts):
    config = runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path/'unused')))[1]
    config['admission'].update(success_counts=counts, min_final_successes=minimum)
    with pytest.raises(ContractError):
        validate_run_semantics(config)


@pytest.mark.parametrize('minimum', [0, 2, 5])
def test_host_and_json_schemas_accept_omitted_or_feasible_floor(example, tmp_path, minimum):
    config = runner.build_config(runner.parser().parse_args(cli_args(example, tmp_path/'unused')))[1]
    config['admission']['success_counts'] = [2, 3, 4, 5]
    for admission in (dict(config['admission']), dict(config['admission'], min_final_successes=minimum)):
        config['admission'] = admission
        validate_document('run-config', config)
        validate_run_semantics(config)
        Draft202012Validator(schema_document('run-config')).validate(config)


def mixed_round(x, *, totals, ends=None, minimum=2):
    config = read(x['run_path'])
    config['admission'].update(success_counts=[2, 3, 4, 5], min_final_successes=minimum)
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = totals
    x['controls']['end_reasons'] = ends or {}
    return x['execute']()


def initial_summary(x, result):
    task_id = result['results'][0]['task_id']
    bundle = x['output']/'candidates'/task_id/'initial/bundle'
    path = f'calibration/{task_id}/summary.json'
    return bundle, path, check_calibration_summary(bundle, path)


@pytest.mark.parametrize('total,final,admitted', [(4, 2, False), (5, 2, False), (5, 3, True), (8, 5, False)])
def test_strict_majority_round_and_readback_with_refine_disabled(round_setup, total, final, admitted):
    x = round_setup
    config = read(x['run_path'])
    config['admission'].update(
        success_metric='graded_patch', success_counts=[2, 3, 4, 5], require_final_majority=True)
    config['refinement'].update(enabled=False)
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: total}
    x['controls']['end_reasons'] = {(1, 42+i): BUDGET_ENDS[i % 4] for i in range(total-final)}
    result = x['execute']()
    assert result['target_met'] is admitted and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8 and len(result['selected']) == int(admitted)
    bundle, path, summary = initial_summary(x, result)
    assert (summary['success_metric'], summary['successes'], summary['graded_successes'],
            summary['final_successes'], summary['truncated_successes']) == (
                'graded_patch', total, total, final, total-final)
    assert summary['admission'] == ('admitted' if admitted else 'refinement_required')
    assert difficulty_band(summary, config) == ('target' if admitted else 'too_easy' if total > 5 else None)
    summary['admission'] = 'refinement_required' if admitted else 'admitted'
    (bundle/path).write_bytes(encoded(summary))
    with pytest.raises(ContractError, match='校准录取决定'):
        check_calibration_summary(bundle, path)


@pytest.mark.parametrize('total,truncated', [(2, 0), (3, 1), (4, 2), (5, 3)])
def test_actual_controller_and_summary_readback_preserve_total_with_final_floor(round_setup, total, truncated):
    x = round_setup
    ends = {(1, 42+i): BUDGET_ENDS[i % 4] for i in range(truncated)}
    result = mixed_round(x, totals={1: total}, ends=ends)
    assert result['target_met'] and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8
    bundle, path, summary = initial_summary(x, result)
    assert (summary['N'], summary['valid_attempts'], summary['successes'],
            summary['final_successes'], summary['truncated_successes'], summary['admission']) == (
                8, 8, total, total-truncated, truncated, 'admitted')
    assert read(bundle/path) == summary
    # Patch selection still uses the first independently passing patch, not final-only.
    if truncated:
        selected = quality.first_success(bundle, f"tasks/{summary['task_id']}/r1.json", list(range(42, 50)))
        assert selected['attempt']['seed'] == 42
        assert selected['attempt']['end_reason'] == BUDGET_ENDS[0]


@pytest.mark.parametrize('total,final,direction', [(4, 0, 'insufficient_final_successes'),
    (4, 1, 'insufficient_final_successes'), (1, 1, 'below_target'), (6, 1, 'above_target')])
def test_feedback_public_and_snapshot_explain_both_counts_without_new_answer_leakage(round_setup, tmp_path, total, final, direction):
    x = round_setup
    ends = {(1, 42+i): BUDGET_ENDS[i % 4] for i in range(total-final)}
    result = mixed_round(x, totals={1: total, 2: 3}, ends=ends)
    assert result['target_met'] and result['refinement_calls'] == 1
    assert result['rollouts_dispatched'] == 16
    bundle, _, summary = initial_summary(x, result)
    assert summary['successes'] == total and summary['final_successes'] == final
    assert summary['truncated_successes'] == total-final
    task_path = f"tasks/{summary['task_id']}/r1.json"
    package = load_task_package(bundle, task_path)
    before = solver_row(package)
    public = refinement.public_feedback(bundle, task_path, TARGET)
    private, _ = refinement.snapshot(bundle, task_path, tmp_path/'private-feedback', TARGET)
    target = dict(rule='success_counts', accepted_success_counts=[2, 3, 4, 5],
                  min_final_successes=2, direction=direction)
    for feedback in (public, private):
        assert feedback['target'] == target
        assert feedback['calibration']['successes'] == total
        assert feedback['calibration']['final_successes'] == final
        assert feedback['calibration']['truncated_successes'] == total-final
    assert private['calibration']['resolve_rate'] == total/8
    # The public issue-author branch remains outcome-only, even with the new policy.
    assert set(public) == {'feedback_version', 'parent_identity', 'target', 'calibration', 'attempts'}
    for row in public['attempts']:
        assert set(row) <= {'attempt_id', 'seed', 'end_reason', 'valid', 'success',
                           'final_success', 'truncated_success'}
    serialized = json.dumps(public)
    assert all(secret not in serialized for secret in ('patch_ref', 'grade_ref', 'trace_path',
        'failed_tests', 'gold_patch', 'hidden_test', 'score_path', 'messages_path', 'fake patch', 'full evidence'))
    assert solver_row(load_task_package(bundle, task_path)) == before


@pytest.mark.parametrize('mutation', ['missing_final', 'missing_truncated', 'wrong_final',
    'wrong_truncated', 'bool_final', 'negative_truncated'])
def test_new_summary_counts_are_mandatory_and_independently_recounted(round_setup, mutation):
    x = round_setup
    result = mixed_round(x, totals={1: 4}, ends={(1, 42): 'max_time', (1, 43): 'max_context'})
    bundle, path, summary = initial_summary(x, result)
    if mutation.startswith('missing_'):
        del summary['final_successes' if mutation.endswith('final') else 'truncated_successes']
    elif mutation == 'wrong_final': summary['final_successes'] = 3
    elif mutation == 'wrong_truncated': summary['truncated_successes'] = 1
    elif mutation == 'bool_final': summary['final_successes'] = True
    else: summary['truncated_successes'] = -1
    (bundle/path).write_bytes(encoded(summary))
    with pytest.raises(ContractError):
        check_calibration_summary(bundle, path)


def test_legacy_controller_summary_and_feedback_shape_remain_unchanged(round_setup, tmp_path):
    x = round_setup
    x['controls']['successes'] = {1: 3, 2: 4}
    result = x['execute']()
    bundle, path, summary = initial_summary(x, result)
    assert 'final_successes' not in summary and 'truncated_successes' not in summary
    assert check_calibration_summary(bundle, path) == summary
    task_path = f"tasks/{summary['task_id']}/r1.json"
    for feedback in (refinement.public_feedback(bundle, task_path, lifecycle.admission_target(1)),
                     refinement.snapshot(bundle, task_path, tmp_path/'old-feedback', lifecycle.admission_target(1))[0]):
        assert set(feedback['target']) == {'rule', 'accepted_success_counts', 'direction'}
        assert 'final_successes' not in feedback['calibration']
        assert 'truncated_successes' not in feedback['calibration']


def seal_dataset(root):
    reseal(root)
    manifest = read(root/'manifest.json')
    manifest['calibration_context_ref']['sha256'] = builder.artifact(root/'calibration/context.json')['sha256']
    builder.write(root/'manifest.json', manifest)


def test_actual_dataset_recounts_final_successes_after_resealing_all_hashes(example):
    root = example/'dataset'
    config_path = root/'calibration/effective-config.json'
    config = read(config_path)
    config['admission'].update(success_counts=[1], min_final_successes=1)
    builder.write(config_path, config)
    config_sha = builder.artifact(config_path)['sha256']
    for path in (root/RECORDS).glob('attempt-*.json'):
        attempt = read(path)
        attempt['run_config_sha256'] = config_sha
        builder.write(path, attempt)
    summary_path = root/RECORDS/'summary.json'
    summary = read(summary_path)
    summary.update(final_successes=1, truncated_successes=0)
    builder.write(summary_path, summary)
    seal_dataset(root)
    assert check_dataset(root).summaries[0]['final_successes'] == 1
    passing = next(path for path in (root/RECORDS).glob('attempt-*.json')
                   if read(path)['end_reason'] == 'final')
    attempt = read(passing)
    attempt['end_reason'] = 'max_time'
    builder.write(passing, attempt)
    seal_dataset(root)
    # With every hash repaired, rejection must come from independent recounting.
    with pytest.raises(ContractError, match='校准|success'):
        check_dataset(root)
    # Even truthful new counts cannot publish a forged admitted decision.
    summary = read(summary_path)
    summary.update(final_successes=0, truncated_successes=1)
    builder.write(summary_path, summary)
    seal_dataset(root)
    with pytest.raises(ContractError, match='校准|录取'):
        check_dataset(root)

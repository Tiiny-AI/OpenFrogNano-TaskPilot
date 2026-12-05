"""Non-truncated calibration scoring through the offline native round and readback."""
from copy import deepcopy
import hashlib
import json

import pytest

from taskpilot import lifecycle, runner
from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
from taskpilot.generation import quality, refinement
from taskpilot.generation.environments import encoded
from taskpilot.generation.solver_feedback import FeedbackPool, difficulty_band, profile
from test_generation import author, offline_task_images
from test_mixed_admission import BUDGET_ENDS, TARGET, initial_summary, mixed_round
from test_refinement import round_setup
from test_runner import cli_args
from test_runtime_protocols import example


@pytest.mark.parametrize('end', ['final', *BUDGET_ENDS])
@pytest.mark.parametrize('passed', [False, True])
def test_budget_passes_score_zero_and_keep_raw_grading_evidence(end, passed):
    attempt = dict(end_reason=end, patch_ref={'path': 'patch'}, error=None)
    grade = dict(success=passed)
    before = deepcopy((attempt, grade))
    assert lifecycle.attempt_counts(attempt, grade, metric='non_truncated') == (
        True, passed and end == 'final', passed and end == 'final', passed and end != 'final')
    assert lifecycle.attempt_outcome(attempt, grade) == (True, passed)
    assert (attempt, grade) == before


@pytest.mark.parametrize('kind,valid', [('infra_error', False), ('task_failure', True), ('protocol_failure', True)])
def test_failure_precedence_is_preserved_with_rl_scoring(kind, valid):
    attempt = dict(end_reason='final', patch_ref={'path': 'patch'}, error={'kind': kind})
    assert lifecycle.attempt_counts(attempt, {'success': True}, metric='non_truncated') == (valid, False, False, False)


def test_new_n8_cli_freezes_strict_majority_and_explicit_legacy_is_available(example, tmp_path):
    args = cli_args(example, tmp_path/'new')
    new = runner.build_config(runner.parser().parse_args(args))[1]
    assert new['admission']['success_metric'] == 'graded_patch'
    assert new['admission']['success_counts'] == [2, 3, 4, 5]
    assert new['admission']['require_final_majority'] is True
    assert new['refinement']['enabled'] is False
    custom = runner.build_config(runner.parser().parse_args(args+['--admission.success_counts', '3', '4']))[1]
    assert custom['admission']['success_counts'] == [3, 4]
    old = runner.build_config(runner.parser().parse_args(args+['--admission.success_metric', 'graded_patch']))[1]
    assert old['admission']['success_metric'] == 'graded_patch'
    assert 'success_counts' not in old['admission']
    assert 'require_final_majority' not in old['admission']
    normal_only = runner.build_config(runner.parser().parse_args(
        args+['--admission.success_metric', 'non_truncated']))[1]
    assert normal_only['admission']['success_metric'] == 'non_truncated'
    assert normal_only['admission']['success_counts'] == [2, 3, 4, 5]
    assert 'require_final_majority' not in normal_only['admission']
    assert lifecycle.calibration_metric({'iteration': 1}) == 'graded_patch'
    assert not (tmp_path/'new').exists()


def test_cli_rejects_strict_majority_on_normal_only_metric(example, tmp_path):
    args = cli_args(example, tmp_path/'new') + [
        '--admission.success_metric', 'non_truncated', '--admission.require_final_majority',
    ]
    with pytest.raises(ContractError, match='require_final_majority'):
        runner.build_config(runner.parser().parse_args(args))


@pytest.mark.parametrize('raw,final', [(8, 2), (8, 3), (8, 4), (8, 5), (6, 2), (5, 1), (8, 0), (6, 6)])
def test_native_round_admission_uses_normal_passes_and_not_raw_total(round_setup, raw, final):
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    config['admission']['success_metric'] = 'non_truncated'
    x['run_path'].write_bytes(encoded(config))
    ends = {(1, 42+i): BUDGET_ENDS[i % 4] for i in range(raw-final)}
    result = mixed_round(x, totals={1: raw, 2: 4}, ends=ends)
    bundle, path, summary = initial_summary(x, result)
    assert result['target_met']
    assert (summary['success_metric'], summary['successes'], summary['graded_successes'],
            summary['final_successes'], summary['truncated_successes']) == (
        'non_truncated', final, raw, final, raw-final)
    assert summary['admission'] == ('admitted' if 2 <= final <= 5 else 'refinement_required')
    assert result['refinement_calls'] == (0 if 2 <= final <= 5 else 1)
    assert check_calibration_summary(bundle, path) == summary
    band = difficulty_band(summary, config | {'admission': config['admission'] | {'success_counts': [2, 3, 4, 5]}})
    assert band == ('too_hard' if final < 2 else 'too_easy' if final > 5 else 'target')
    task_path = f"tasks/{summary['task_id']}/r1.json"
    statement = load_task_package(bundle, task_path).task['problem_statement']
    frozen = load_calibration_context(bundle, summary['context_ref']).config
    pool = FeedbackPool(x['output']/'aligned-online-feedback', frozen,
                        count_tokens=lambda text: len(text.split()))
    receipt = pool.record(bundle, task_path, summary,
        dict(validation=True, pre_review={'decision': 'clean'}, post_review={'decision': 'clean'}),
        initial_calibration=True, statement_sha256=hashlib.sha256(statement.encode()).hexdigest())
    assert receipt['status'] == 'eligible' and receipt['band'] == band
    snapshot = pool.snapshot()
    assert snapshot['solver']['success_metric'] == 'non_truncated'
    card = snapshot['cases'][0]
    assert (card['successes'], card['graded_successes'], card['truncated_successes']) == (final, raw, raw-final)
    assert card['success_metric'] == 'non_truncated' and 'budget exits score zero' in snapshot['note']
    if summary['admission'] == 'admitted':
        picked = quality.first_success(bundle, f"tasks/{summary['task_id']}/r1.json", list(range(42,50)))
        assert picked['attempt']['end_reason'] == 'final'
        assert picked['attempt']['seed'] == 42+raw-final
    else:
        public = refinement.public_feedback(bundle, f"tasks/{summary['task_id']}/r1.json", TARGET)
        private, _ = refinement.snapshot(bundle, f"tasks/{summary['task_id']}/r1.json", x['output']/'rl-feedback', TARGET)
        for feedback in [public, private]:
            assert feedback['target']['success_metric'] == 'non_truncated'
            assert feedback['target']['direction'] == ('below_target' if final < 2 else 'above_target')
            assert feedback['calibration']['successes'] == final
            assert sum(a['success'] for a in feedback['attempts']) == final
            assert all(not a['success'] for a in feedback['attempts'] if a['end_reason'] in BUDGET_ENDS)
        assert private['calibration']['resolve_rate'] == final/8


@pytest.mark.parametrize('mutation', ['raw_in_successes', 'downgrade_metric', 'drop_metric', 'drop_diagnostic', 'wrong_raw'])
def test_readback_rejects_semantics_downgrade_or_tampered_counts(round_setup, mutation):
    x = round_setup
    config = json.loads(x['run_path'].read_text());config['admission']['success_metric'] = 'non_truncated'
    x['run_path'].write_bytes(encoded(config))
    result = mixed_round(x, totals={1:8}, ends={(1,42+i):BUDGET_ENDS[i%4] for i in range(6)})
    bundle, path, summary = initial_summary(x, result)
    if mutation == 'raw_in_successes':summary['successes'] = 8
    elif mutation == 'downgrade_metric':summary['success_metric'] = 'graded_patch';summary['successes'] = 8
    elif mutation == 'drop_metric':del summary['success_metric'];summary['successes'] = 8
    elif mutation == 'drop_diagnostic':del summary['graded_successes']
    else:summary['graded_successes'] = 7
    (bundle/path).write_bytes(encoded(summary))
    with pytest.raises(ContractError):check_calibration_summary(bundle,path)


def test_feedback_profiles_cannot_mix_raw_and_non_truncated_rewards():
    from test_solver_feedback import configuration
    old = configuration();new = deepcopy(old);new['admission']['success_metric'] = 'non_truncated'
    assert profile(old) != profile(new)

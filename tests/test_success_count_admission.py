"""Frozen success-count policies across CLI, calibration, refinement and readback."""
import json
from pathlib import Path

import pytest

from taskpilot import runner
from taskpilot.contracts import ContractError
from taskpilot.contracts.dataset import check_calibration_summary
from taskpilot.generation.environments import encoded
from taskpilot.lifecycle import admission_target, admission_decision
from test_generation import author, offline_task_images
from test_refinement import round_setup
from round_inputs import cli_args


@pytest.mark.parametrize('successes', range(9))
def test_only_three_and_four_complete_successes_are_accepted(successes):
    target = admission_target(1, [3, 4])
    assert admission_decision(8, 8, successes, target) == (
        'admitted' if successes in [3, 4] else 'refinement_required')


@pytest.mark.parametrize('successes', [3, 4])
def test_infra_missing_denominator_never_admits(successes):
    assert admission_decision(8, 7, successes, admission_target(1, [3, 4])) == 'incomplete'


def test_legacy_round_policies_remain_unchanged():
    assert admission_target(1) == 'exact_half'
    assert admission_decision(8, 8, 3, admission_target(1)) == 'refinement_required'
    assert admission_decision(8, 8, 4, admission_target(1)) == 'admitted'
    assert admission_decision(8, 8, 1, admission_target(5)) == 'admitted'


@pytest.mark.parametrize('counts', [[], [3, 3], [0, 4], [-1], [True, 4], [3.0], '3 4'])
def test_bad_count_policies_are_rejected(counts):
    with pytest.raises(ContractError, match='success_counts'):
        admission_target(1, counts)


def test_explicit_counts_cannot_exceed_n():
    with pytest.raises(ContractError, match='success_counts'):
        admission_decision(8, 8, 4, admission_target(1, [3, 9]))


def test_cli_freezes_policy_and_legacy_omission(example, tmp_path):
    args = cli_args(example, tmp_path/'new-run') + ['--admission.success_counts', '4', '3']
    root, config = runner.build_config(runner.parser().parse_args(args))
    assert config['admission']['success_counts'] == [3, 4]
    assert not root.exists()
    old_args = cli_args(example, tmp_path/'old') + ['--admission.success_metric', 'graded_patch']
    old = runner.build_config(runner.parser().parse_args(old_args))[1]
    assert 'success_counts' not in old['admission']


@pytest.mark.parametrize('successes', [3, 4])
def test_real_round_admits_and_readback_checks_both_counts(round_setup, successes):
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    config['admission']['success_counts'] = [3, 4]
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: successes}
    result = x['execute']()
    assert result['target_met'] and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8 and len(result['selected']) == 1
    selected = result['selected'][0]
    root = Path(selected['bundle_root'])
    path = f"calibration/{selected['task_id']}/summary.json"
    summary = check_calibration_summary(root, path)
    assert summary['admission'] == 'admitted' and summary['successes'] == successes


@pytest.mark.parametrize('successes,direction', [(2, 'below_target'), (5, 'above_target')])
def test_refinement_feedback_uses_both_counts_then_admits_three(round_setup, successes, direction):
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    config['admission']['success_counts'] = [3, 4]
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: successes, 2: 3}
    result = x['execute']()
    assert result['target_met'] and result['refinement_calls'] == 1
    selected = result['selected'][0]
    path = Path(selected['bundle_root'])/'refinement/feedback.json'
    feedback = json.loads(path.read_text())
    assert feedback['target'] == dict(rule='success_counts', accepted_success_counts=[3, 4], direction=direction)
    summary = check_calibration_summary(Path(selected['bundle_root']), f"calibration/{selected['task_id']}/summary.json")
    assert summary['successes'] == 3 and summary['admission'] == 'admitted'


@pytest.mark.parametrize('successes', [3, 4])
@pytest.mark.parametrize('clean', [True, False])
def test_both_counts_still_require_clean_quality_review(round_setup, monkeypatch, successes, clean):
    from test_quality import configure_round, review_transport, execute_round
    from taskpilot.generation import quality
    x = round_setup
    config = configure_round(x)
    config['admission']['success_counts'] = [3, 4]
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: successes}
    verdicts = None if clean else {('post_review', 1): 'defect'}
    transport, seen = review_transport(x, verdicts=verdicts)
    async def replay(self, folder, task_path, report, *args, **kwargs):
        return dict(status='complete', decision='rejected', gold_failed=False, solver_failed=True,
                    counterexample_tests=[report['counterexample']['test_file'] + '::test_case'])
    monkeypatch.setattr(quality.QualityGate, 'replay', replay)
    result = execute_round(x, transport)
    assert bool(result['admitted']) == clean
    assert result['rollouts_dispatched'] == 8 and result['refinement_calls'] == 0
    assert [entry[0] for entry in seen] == ['pre_review', 'post_review']
    if not clean:
        assert result['results'][0]['error']['kind'] == 'quality_rejection'
        assert result['quality_repair_calls'] == 0

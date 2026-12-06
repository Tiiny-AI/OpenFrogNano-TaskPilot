"""Post-calibration review, repair budgets and admission with the optional review disabled."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from taskpilot.contracts import load_task_package
from taskpilot.contracts.dataset import check_calibration_summary
from taskpilot.generation import quality
from taskpilot.generation.environments import encoded
from test_generation import author, offline_task_images
from test_quality import (configure_round, execute_round, metadata, review_transport,
                          round_setup)


@pytest.fixture
def post_round(round_setup, monkeypatch):
    x = round_setup
    config = configure_round(x)
    config['quality']['refinement_check_enabled'] = False
    config['admission']['success_counts'] = [3, 4]
    config['refinement']['max_revisions'] = 1
    config['quality']['max_repairs'] = 0
    repairs, replays = [], []
    fault = {}

    async def replay(self, folder, task_path, report, source, name, **kwargs):
        revision = load_task_package(folder/'bundle', task_path).task['revision']
        replays.append((revision, name))
        if name == 'repair-regression' and fault.get('regression') == 'incomplete':
            return dict(status='incomplete', decision='incomplete')
        if name == 'repair-regression' and fault.get('regression') == 'failed':
            return dict(status='complete', decision='repairable', gold_failed=True)
        return dict(status='complete', decision='repairable', gold_failed=False,
                    solver_failed=bool(kwargs.get('selected')), supported_test_gap=True, counterexample_tests=[report['counterexample']['test_file']+'::test_case'])

    monkeypatch.setattr(quality.QualityGate, 'replay', replay)

    def run(successes, verdicts=None, *, post_budget=None, rounds=1, pre_budget=0, failure=None):
        config['refinement']['max_revisions'] = rounds
        config['quality']['max_repairs'] = pre_budget
        if post_budget is not None:
            config['quality']['max_post_review_repairs'] = post_budget
        x['run_path'].write_bytes(encoded(config))
        x['controls']['successes'] = successes
        wrapped, seen = review_transport(x, verdicts=verdicts, failure=failure)

        async def transport(author, body, episode):
            context = body['artifact_submission']['context']
            if 'counterexample_file' in context:
                repairs.append(context['counterexample_file'])
                if fault.get('calibration') == 'incomplete':
                    x['controls']['fault'] = 'rollout'
            return await wrapped(author, body, episode)
        result = execute_round(x, transport)
        return result, seen

    return dict(run=run, x=x, repairs=repairs, replays=replays, fault=fault, config=config)


@pytest.mark.parametrize('successes', [2, 3, 4, 5])
def test_only_admissible_calibration_runs_post_review(post_round, successes):
    result, seen = post_round['run']({1: successes})
    admissible = successes in {3, 4}
    assert result['target_met'] is admissible
    assert [s[0] for s in seen] == ['pre_review'] + (['post_review'] if admissible else [])
    assert result['rollouts_dispatched'] == 8
    assert not post_round['repairs']
    if admissible:
        assert result['results'][0]['revisions'][0]['post_review']['decision'] == 'clean'
    else:
        assert result['results'][0]['revisions'][0]['post_review']['decision'] == 'not_applicable'


def test_post_repair_revalidates_reviews_and_recalibrates(post_round):
    result, seen = post_round['run']({1: 4, 2: 3}, {('post_review', 1): 'defect'})
    assert result['target_met'] and result['selected'][0]['revision'] == 2
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 16
    assert [s[0] for s in seen] == ['pre_review', 'post_review', 'pre_review']
    assert post_round['replays'] == [(1, 'post_review'), (2, 'repair-regression')]
    rows = result['results'][0]['revisions']
    assert [r['quality_repairs'] for r in rows] == [0, 0]
    assert [r['post_review_repairs'] for r in rows] == [0, 1]
    assert rows[1]['pre_review']['decision'] == 'clean'
    assert rows[1]['post_review']['decision'] == 'skipped_after_final_repair'
    assert rows[1]['validation'] and rows[1]['repair_regression']['gold_failed'] is False
    root = Path(rows[1]['bundle_root'])
    package = load_task_package(root, rows[1]['task_path'])
    counter = post_round['repairs'][0]
    assert counter in package.grading['hidden_test_files']
    assert any(t.startswith(counter+'::') for t in package.grading['authored_tests'])
    assert json.loads((root/'quality-repair/review.json').read_bytes())['counterexample']['test_file'] == counter
    assert rows[0]['calibration']['task_revision'] == 1 and rows[1]['calibration']['task_revision'] == 2
    calibration = check_calibration_summary(root, f"calibration/{package.task['task_id']}/summary.json")
    assert calibration['N'] == calibration['valid_attempts'] == 8
    assert calibration['successes'] == 3 and calibration['admission'] == 'admitted'


@pytest.mark.parametrize('post_budget', [0, 1, 2])
def test_post_budget_is_chain_wide_across_difficulty_refinement(post_round, post_budget):
    # Only a non-final repair may continue into difficulty refinement. When it
    # consumes the budget, the new calibration is terminal even with C left.
    verdicts = {('post_review', 1): 'defect', ('post_review', 3): 'defect'}
    result, seen = post_round['run']({1: 4, 2: 8, 3: 3, 4: 4}, verdicts,
                                   rounds=2, post_budget=post_budget)
    assert result['quality_repair_calls'] == post_budget
    assert result['target_met'] is (post_budget == 2)
    assert result['refinement_calls'] == (post_budget == 2)
    rows = result['results'][0]['revisions']
    assert [r['post_review_repairs'] for r in rows] == {
        0: [0], 1: [0, 1], 2: [0, 1, 1, 2]}[post_budget]
    expected = ['pre_review', 'post_review']
    if post_budget:
        expected += ['pre_review']
    if post_budget == 2:
        expected += ['pre_review', 'post_review', 'pre_review']
    assert [stage for stage, _, _ in seen] == expected
    if post_budget != 2:
        assert result['results'][0]['error']['phase'] == ('post_review' if post_budget == 0 else 'calibration')


def test_pre_and_post_repair_budgets_are_independent(post_round):
    result, seen = post_round['run']({2: 4, 3: 3},
        {('pre_review', 1): 'defect', ('post_review', 2): 'defect'}, pre_budget=1)
    assert result['target_met'] and result['quality_repair_calls'] == 2
    assert [s[0] for s in seen] == ['pre_review', 'pre_review', 'post_review', 'pre_review']
    rows = result['results'][0]['revisions']
    assert [r['quality_repairs'] for r in rows] == [0, 1, 1]
    assert [r['post_review_repairs'] for r in rows] == [0, 0, 1]
    assert [r['difficulty_round'] for r in rows] == [1, 1, 1]
    assert len(post_round['repairs']) == 2
    prepared = json.loads((post_round['x']['output']/'prepared.json').read_text())
    assert prepared['grader_resource_scopes'][0]['max_revisions'] == 3


@pytest.mark.parametrize('post_budget', [1, 2, 3])
def test_last_repair_admits_without_another_post_review(post_round, post_budget):
    # Every review would reject; no review is requested for the final repair.
    result, seen = post_round['run']({1: 3, 2: 4, 3: 3, 4: 4},
        {('post_review', r): 'defect' for r in range(1, 5)}, post_budget=post_budget, rounds=3)
    assert result['target_met'] and result['selected'][0]['revision'] == post_budget + 1
    assert result['quality_repair_calls'] == post_budget and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8 * (post_budget + 1)
    assert [s[0] for s in seen] == ['pre_review', 'post_review'] * post_budget + ['pre_review']
    last = result['results'][0]['revisions'][-1]
    assert last['post_review']['decision'] == 'skipped_after_final_repair'
    assert last['post_review_repairs'] == post_budget


@pytest.mark.parametrize('successes', [2, 5])
def test_last_repair_discards_outside_admission_without_refining(post_round, successes):
    result, seen = post_round['run']({1: 4, 2: successes},
        {('post_review', 1): 'defect'}, rounds=3)
    assert not result['admitted'] and result['selected'] == []
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 16
    assert [s[0] for s in seen] == ['pre_review', 'post_review', 'pre_review']
    assert result['curriculum_count'] == 0
    assert result['results'][0]['state'] == 'discarded'
    assert result['results'][0]['error']['phase'] == 'calibration'
    assert result['results'][0]['revisions'][-1]['post_review']['decision'] == 'skipped_after_final_repair'


def test_incomplete_last_repair_calibration_never_admits(post_round):
    post_round['fault']['calibration'] = 'incomplete'
    result, seen = post_round['run']({1: 4, 2: 4}, {('post_review', 1): 'defect'}, rounds=3)
    assert not result['admitted'] and result['selected'] == []
    assert result['results'][0]['state'] == 'incomplete'
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert [s[0] for s in seen] == ['pre_review', 'post_review', 'pre_review']


@pytest.mark.parametrize('fault', ['failed', 'incomplete', 'validation'])
def test_failed_post_repair_never_recalibrates_or_admits(post_round, fault):
    if fault == 'validation':
        post_round['x']['controls']['fault'] = 'validation'
    else:
        post_round['fault']['regression'] = fault
    result, seen = post_round['run']({1: 4, 2: 4}, {('post_review', 1): 'defect'})
    assert not result['admitted'] and result['rollouts_dispatched'] == 8
    assert result['quality_repair_calls'] == 1
    assert [s[0] for s in seen] == ['pre_review', 'post_review']
    assert 'calibration' not in result['results'][0]['revisions'][-1]
    if fault != 'validation':
        assert result['results'][0]['error']['phase'] == 'post_review'
    assert result['results'][0]['state'] == ('incomplete' if fault == 'incomplete' else 'discarded')


def test_post_infrastructure_failure_does_not_consume_repair_budget(post_round):
    result, seen = post_round['run']({1: 4}, failure='post_review')
    assert not result['admitted'] and not post_round['repairs']
    assert result['quality_repair_calls'] == 0
    assert result['results'][0]['state'] == 'incomplete'
    assert result['results'][0]['revisions'][0]['post_review_repairs'] == 0


@pytest.fixture
def disabled_post(post_round):
    post_round['config']['quality']['post_review_enabled'] = False
    post_round['config']['admission']['success_counts'] = [2, 3, 4]
    return post_round


@pytest.mark.parametrize('successes', [1, 2, 4, 5])
def test_disabled_post_direct_selection_uses_unchanged_complete_n8_band(disabled_post, monkeypatch, successes):
    def no_post_patch_selection(*args, **kwargs):
        raise AssertionError('Disabled post-review must not load a selected solver patch')
    monkeypatch.setattr(quality, 'first_success', no_post_patch_selection)
    result, seen = disabled_post['run']({1: successes}, post_budget=99)
    admitted = successes in {2, 3, 4}
    assert result['target_met'] is admitted
    assert bool(result['selected']) is admitted
    assert [s[0] for s in seen] == ['pre_review']
    assert result['quality_review_calls'] == 1
    assert result['quality_repair_calls'] == result['refinement_calls'] == 0
    assert result['rollouts_dispatched'] == 8 and result['automatic_retries'] == 0
    row = result['results'][0]['revisions'][0]
    assert row['post_review']['decision'] == 'disabled'
    assert row['post_review_repairs'] == 0
    assert row['pre_review']['decision'] == 'clean'
    root = Path(row['bundle_root'])
    summary = check_calibration_summary(root, f"calibration/{result['results'][0]['task_id']}/summary.json")
    assert summary['N'] == summary['valid_attempts'] == 8
    assert summary['successes'] == successes
    prepared = json.loads((disabled_post['x']['output']/'prepared.json').read_text())
    assert prepared['grader_resource_scopes'][0]['max_revisions'] == 1
    assert not list(disabled_post['x']['output'].glob('candidates/**/quality/post_review/request.json'))


@pytest.mark.parametrize('successes', [1, 5])
def test_disabled_post_outside_band_still_refines_then_selects(disabled_post, successes):
    result, seen = disabled_post['run']({1: successes, 2: 3}, rounds=2)
    assert result['target_met'] and result['selected'][0]['revision'] == 2
    assert result['refinement_calls'] == 1 and result['quality_repair_calls'] == 0
    assert result['rollouts_dispatched'] == 16
    assert [s[0] for s in seen] == ['pre_review', 'pre_review']
    rows = result['results'][0]['revisions']
    assert all(r['post_review']['decision'] == 'disabled' for r in rows)
    assert rows[1]['refinement_check']['decision'] == 'disabled'
    assert rows[1]['difficulty_round'] == 2


def test_disabled_post_omitted_prompt_and_post_transport_failure_do_not_block(disabled_post):
    disabled_post['config']['quality']['prompts'].pop('post_review')
    result, seen = disabled_post['run']({1: 3}, failure='post_review')
    assert result['target_met']
    assert [s[0] for s in seen] == ['pre_review']
    assert result['teacher_admission']['dispatched'] == 5


def test_disabled_post_keeps_pre_review_infrastructure_failure(disabled_post):
    result, seen = disabled_post['run']({1: 3}, failure='pre_review')
    assert not result['target_met'] and not result['selected']
    assert result['rollouts_dispatched'] == 0
    assert result['results'][0]['state'] == 'incomplete'
    assert result['results'][0]['error']['phase'] == 'pre_review'


def test_disabled_post_keeps_pre_review_semantic_rejection(disabled_post):
    result, seen = disabled_post['run']({1: 3}, {('pre_review', 1): 'defect'})
    assert not result['target_met'] and not result['selected']
    assert result['rollouts_dispatched'] == 0
    assert [s[0] for s in seen] == ['pre_review']
    assert result['results'][0]['error']['kind'] == 'quality_rejection'


def test_disabled_post_keeps_incomplete_n_excluded(disabled_post):
    disabled_post['x']['controls']['fault'] = 'rollout'
    result, seen = disabled_post['run']({1: 3})
    assert not result['target_met'] and not result['selected']
    assert result['results'][0]['state'] == 'incomplete'
    assert [s[0] for s in seen] == ['pre_review']
    assert result['results'][0]['revisions'][0]['calibration']['valid_attempts'] < 8
    assert 'post_review' not in result['results'][0]['revisions'][0]


def test_disabled_post_counts_budget_truncated_passing_patch_as_success(disabled_post):
    disabled_post['x']['controls']['end_reasons'] = {(1, 42): 'max_tokens'}
    result, seen = disabled_post['run']({1: 2})
    assert result['target_met'] and result['selected'][0]['revision'] == 1
    row = result['results'][0]['revisions'][0]
    summary = row['calibration']
    assert summary['valid_attempts'] == 8 and summary['successes'] == 2
    assert summary['admission'] == 'admitted'
    assert row['post_review']['decision'] == 'disabled'
    assert [s[0] for s in seen] == ['pre_review']


def test_disabled_post_keeps_pre_repair_validation_and_counterexample_regression(disabled_post):
    result, seen = disabled_post['run']({2: 3}, {('pre_review', 1): 'defect'}, pre_budget=1)
    assert result['target_met'] and result['selected'][0]['revision'] == 2
    assert result['quality_repair_calls'] == 1 and result['refinement_calls'] == 0
    assert [s[0] for s in seen] == ['pre_review','pre_review']
    assert disabled_post['replays'] == [(1, 'pre_review'), (2, 'repair-regression')]
    rows = result['results'][0]['revisions']
    assert rows[-1]['validation'] and rows[-1]['repair_regression']['gold_failed'] is False
    assert rows[-1]['pre_review']['decision'] == 'clean'
    assert rows[-1]['post_review']['decision'] == 'disabled'
    assert rows[-1]['post_review_repairs'] == 0


def test_disabled_post_does_not_bypass_baseline_gold_validation(disabled_post):
    x = disabled_post['x']
    config = disabled_post['config']
    x['run_path'].write_bytes(json.dumps(config).encode())
    transport, seen = review_transport(x)
    async def invalid(folder, task_path):
        record, detail = await x['validator'](folder, task_path)
        record.update(valid=False, error=dict(kind='invalid_task', code='fixture_invalid', message='Gold did not satisfy tests'))
        return record, detail
    result = execute_round(x, transport, validator=invalid)
    assert not result['selected'] and result['rollouts_dispatched'] == 0
    assert result['results'][0]['error']['kind'] == 'invalid_task'

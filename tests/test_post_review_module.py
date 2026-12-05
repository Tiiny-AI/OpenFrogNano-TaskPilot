"""Post-review opt-out keeps validation/pre-review/calibration and bypasses only post episodes."""
import json
from pathlib import Path

import pytest

from taskpilot.contracts.dataset import check_calibration_summary
from taskpilot.generation import quality
from test_generation import author, offline_task_images
from test_quality import execute_round, review_transport, round_setup
from test_post_review_repair import post_round


@pytest.fixture
def disabled_post(post_round):
    post_round['config']['quality']['post_review_enabled'] = False
    post_round['config']['admission']['success_counts'] = [2, 3, 4]
    return post_round


@pytest.mark.parametrize('successes', range(9))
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


@pytest.mark.parametrize('successes', [0, 1, 5, 6, 7, 8])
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
    assert result['teacher_admission']['dispatched'] == 2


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


@pytest.mark.parametrize('reason', ['max_context', 'max_tokens', 'max_turns', 'max_time'])
def test_disabled_post_counts_budget_truncated_passing_patch_as_success(disabled_post, reason):
    disabled_post['x']['controls']['end_reasons'] = {(1, 42): reason}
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
    assert [s[0] for s in seen] == ['pre_review']
    assert disabled_post['replays'] == [(1, 'pre_review'), (2, 'repair-regression')]
    rows = result['results'][0]['revisions']
    assert rows[-1]['validation'] and rows[-1]['repair_regression']['gold_failed'] is False
    assert rows[-1]['pre_review']['decision'] == 'skipped_after_repair'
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


@pytest.mark.parametrize('enabled', [True, None])
def test_enabled_or_legacy_omitted_post_still_runs_post_review(post_round, enabled):
    if enabled is not None:
        post_round['config']['quality']['post_review_enabled'] = enabled
    else:
        post_round['config']['quality'].pop('post_review_enabled', None)
    result, seen = post_round['run']({1: 3})
    assert result['target_met']
    assert [s[0] for s in seen] == ['pre_review', 'post_review']
    assert result['results'][0]['revisions'][0]['post_review']['decision'] == 'clean'

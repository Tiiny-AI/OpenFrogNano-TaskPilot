"""Optional post-review configuration and loading, without executing a round."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from taskpilot import runner
from taskpilot.config import check_run_inputs, load_run_config, normalize_quality
from taskpilot.contracts import ContractError, schema_document, validate_document
from taskpilot.generation.config import generation_from_run
from taskpilot.generation.quality import QualityGate, max_resource_revisions
from test_quality_config import effective, example, quality_settings


@pytest.mark.parametrize('flags,expected', [
    ([], False), (['--quality.post_review_enabled'], True),
    (['--no-quality.post_review_enabled'], False),
    (['--quality.post_review_enabled', '--no-quality.post_review_enabled'], False),
    (['--no-quality.post_review_enabled', '--quality.post_review_enabled'], True),
])
def test_cli_post_switch_defaults_false_and_last_flag_wins(example, tmp_path, flags, expected):
    config = effective(example, tmp_path, flags)
    settings = config['quality']
    assert settings['post_review_enabled'] is expected
    assert ('post_review' in settings['prompts']) is expected
    assert settings['enabled'] is True
    assert settings['refinement_check_enabled'] is False
    assert settings['max_repairs'] == settings['max_post_review_repairs'] == 1
    assert 'pre_review' in settings['prompts'] and 'repair' not in settings['prompts']


def test_cli_off_never_resolves_or_hashes_unused_post_prompt(example, tmp_path, monkeypatch):
    missing = tmp_path / 'missing-post.json'
    original = runner.artifact
    def artifact(path):
        assert Path(path) != missing, 'disabled post prompt was hashed'
        return original(path)
    monkeypatch.setattr(runner, 'artifact', artifact)
    with pytest.raises(ValueError, match='requires enabling post_review'):
        effective(example, tmp_path, ['--no-quality.post_review_enabled',
            '--prompts.quality_post_review', str(missing)])
    assert not (tmp_path / 'quality-run').exists()


def test_cli_enabled_still_requires_post_prompt_on_disk(example, tmp_path):
    with pytest.raises(OSError):
        effective(example, tmp_path, ['--quality.post_review_enabled',
            '--prompts.quality_post_review', str(tmp_path/'missing.json')])


@pytest.mark.parametrize('setting', ['omitted', True, False])
def test_post_prompt_requirement_matches_host_and_json_schema(example, tmp_path, setting):
    config = load_run_config(example/'run.toml', ready=True).data
    config['quality'] = quality_settings()
    if setting == 'omitted':
        config['quality'].pop('post_review_enabled', None)
    else:
        config['quality']['post_review_enabled'] = setting
    validate_document('run-config', config)
    validator = Draft202012Validator(schema_document('run-config'))
    validator.validate(config)
    config['quality']['prompts'].pop('post_review')
    if setting is False:
        validate_document('run-config', config)
        validator.validate(config)
        check_run_inputs(config)
    else:
        with pytest.raises(ContractError, match='post_review'):
            validate_document('run-config', config)
        assert not validator.is_valid(config)


@pytest.mark.parametrize('value', [0, 1, 'false', None, [], {}])
def test_post_switch_requires_boolean(example, tmp_path, value):
    config = effective(example, tmp_path)
    config['quality']['post_review_enabled'] = value
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(config)


def test_normalization_preserves_legacy_post_behavior_without_mutation(example):
    config = load_run_config(example/'run.toml', ready=True).data
    config['quality'] = quality_settings()
    before = deepcopy(config)
    normalized = normalize_quality(config)
    assert config == before
    assert 'post_review_enabled' not in config['quality']
    assert normalized['quality']['post_review_enabled'] is True
    assert normalized['quality']['refinement_check_enabled'] is False
    assert normalized['quality']['enabled'] is True
    config['quality']['post_review_enabled'] = False
    assert normalize_quality(config)['quality']['post_review_enabled'] is False


def test_toml_override_can_omit_post_prompt_only_when_disabled(example):
    settings = quality_settings()
    settings['post_review_enabled'] = False
    settings['prompts'].pop('post_review')
    config = load_run_config(example/'run.toml', ready=True,
        overrides=['quality=' + json.dumps(settings)]).data
    assert config['quality']['post_review_enabled'] is False
    assert 'post_review' not in config['quality']['prompts']
    assert config['quality']['max_repairs'] == 1
    settings.pop('post_review_enabled')
    with pytest.raises(ValueError, match='post_review'):
        load_run_config(example/'run.toml', ready=True,
            overrides=['quality=' + json.dumps(settings)])


@pytest.mark.parametrize('stale', ['missing', 'changed'])
def test_disabled_post_reference_is_not_read_or_hash_checked(example, tmp_path, stale):
    config = effective(example, tmp_path, ['--no-quality.post_review_enabled'])
    path = tmp_path/'unused-post.json'
    if stale == 'changed':
        path.write_text('not a prompt or valid JSON')
    config['quality']['prompts']['post_review'] = dict(path=str(path), sha256='a'*64)
    validate_document('run-config', config)
    check_run_inputs(config)
    gate = QualityGate(config, generation_from_run(config), None, None, None)
    assert set(gate.prompts) == {'pre_review'}
    # Re-enabling restores input existence and SHA validation.
    config['quality']['post_review_enabled'] = True
    with pytest.raises((OSError, ContractError)):
        check_run_inputs(config)
    with pytest.raises((OSError, ContractError)):
        QualityGate(config, generation_from_run(config), None, None, None)


@pytest.mark.parametrize('stage', ['pre_review'])
def test_post_off_preserves_other_prompt_requirements(example, tmp_path, stage):
    config = effective(example, tmp_path, ['--no-quality.post_review_enabled'])
    config['quality']['prompts'].pop(stage)
    with pytest.raises(ContractError, match=stage):
        validate_document('run-config', config)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(config)
    with pytest.raises(OSError):
        effective(example, tmp_path, ['--no-quality.post_review_enabled',
            '--prompts.quality_' + stage, str(tmp_path/'missing.json')])


def test_quality_gate_rejects_direct_disabled_post_before_any_work(example, tmp_path, monkeypatch):
    config = effective(example, tmp_path, ['--no-quality.post_review_enabled'])
    gate = QualityGate(config, generation_from_run(config), None, None, None)
    from taskpilot.generation import quality
    def forbidden(*args, **kwargs):
        pytest.fail('disabled post-review accessed task inputs')
    monkeypatch.setattr(quality, 'load_task_package', forbidden)
    with pytest.raises(ContractError, match='post-review is disabled'):
        asyncio.run(gate.review(tmp_path/'absent', 'missing-task.json', 'post_review', 'statement'))
    assert not (tmp_path/'absent').exists()


@pytest.mark.parametrize('setting', ['omitted', True])
def test_quality_gate_legacy_and_enabled_load_post(example, tmp_path, setting):
    config = load_run_config(example/'run.toml', ready=True).data
    config['quality'] = quality_settings()
    if setting is True:
        config['quality']['post_review_enabled'] = True
    gate = QualityGate(config, generation_from_run(config), None, None, None)
    assert set(gate.prompts) == {'pre_review', 'post_review', 'repair'}


@pytest.mark.parametrize('global_enabled', [False, True])
@pytest.mark.parametrize('post_enabled', ['omitted', False, True])
@pytest.mark.parametrize('pre_repairs,post_repairs', [(0, 0), (1, 1), (2, 5)])
def test_resource_scope_keeps_pre_budget_and_excludes_unused_post(global_enabled, post_enabled,
                                                               pre_repairs, post_repairs):
    config = dict(refinement=dict(max_revisions=3), quality=dict(enabled=global_enabled,
        max_repairs=pre_repairs, max_post_review_repairs=post_repairs))
    if post_enabled != 'omitted':
        config['quality']['post_review_enabled'] = post_enabled
    expected = 3 + (pre_repairs + (0 if post_enabled is False else post_repairs)
                    if global_enabled else 0)
    assert max_resource_revisions(config) == expected
    assert max_resource_revisions(dict(refinement=dict(max_revisions=3))) == 3


def test_cli_switch_changes_only_post_config_and_not_budgets(example, tmp_path):
    original = effective(example, tmp_path, ['--refinement.enabled', '--quality.refinement_check_enabled',
        '--quality.post_review_enabled'])
    changed = effective(example, tmp_path, ['--refinement.enabled', '--quality.refinement_check_enabled',
        '--no-quality.post_review_enabled'])
    expected = deepcopy(original)
    expected['quality']['post_review_enabled'] = False
    expected['quality']['prompts'].pop('post_review')
    assert changed == expected
    assert changed['calibration']['N'] == 8
    assert changed['quality']['refinement_check_enabled'] is True
    # Issue-first requires its native quality gate even when post-review is off.
    with pytest.raises(ContractError, match='quality.enabled'):
        effective(example, tmp_path, ['--no-quality.enabled',
            '--no-quality.post_review_enabled', '--quality.refinement_check_enabled'])

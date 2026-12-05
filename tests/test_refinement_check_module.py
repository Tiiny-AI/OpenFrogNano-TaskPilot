"""Detachable refinement-check: inactive by default, strict when opted in."""

from jsonschema import Draft202012Validator
import pytest

from taskpilot.config import check_run_inputs, load_run_config
from taskpilot.contracts import ContractError, schema_document, validate_document
from taskpilot.generation.environments import encoded
from test_generation import author, offline_task_images
from test_quality import configure_round, execute_round, review_transport
from test_quality_config import effective as quality_effective, example, quality_settings
from test_refinement import round_setup


def effective(example, tmp_path, flags=()):
    # This suite tests the check module within explicitly enabled refinement.
    return quality_effective(example, tmp_path, ['--refinement.enabled', *flags])


@pytest.mark.parametrize('flags,expected', [
    ([], False), (['--quality.refinement_check_enabled'], True),
    (['--no-quality.refinement_check_enabled'], False),
    (['--quality.refinement_check_enabled', '--no-quality.refinement_check_enabled'], False),
    (['--no-quality.refinement_check_enabled', '--quality.refinement_check_enabled'], True),
])
def test_cli_module_can_be_installed_or_removed(example, tmp_path, flags, expected):
    config = effective(example, tmp_path, flags)
    assert config['quality']['refinement_check_enabled'] is expected
    assert ('refinement_check' in config['quality']['prompts']) is expected
    assert config['quality']['enabled'] is True


def test_disabled_module_does_not_require_its_prompt_on_disk(example, tmp_path):
    config = effective(example, tmp_path)
    assert config['quality']['refinement_check_enabled'] is False
    assert 'refinement_check' not in config['quality']['prompts']
    config['quality']['prompts']['refinement_check'] = dict(
        path=str(tmp_path/'missing-prompt.json'), sha256='a'*64)
    check_run_inputs(config)
    with pytest.raises(ValueError, match='requires enabling refinement_check'):
        effective(example, tmp_path, [
            '--prompts.quality_refinement_check', str(tmp_path/'missing-prompt.json')])
    with pytest.raises(OSError):
        effective(example, tmp_path, ['--quality.refinement_check_enabled',
            '--prompts.quality_refinement_check', str(tmp_path/'missing-prompt.json')])


@pytest.mark.parametrize('mode', ['issue_first', 'legacy'])
def test_enabled_module_requires_prompt_in_both_protocol_validators(example, tmp_path, mode):
    if mode == 'issue_first':
        config = effective(example, tmp_path)
    else:
        config = load_run_config(example/'run.toml', ready=True).data
        config['quality'] = quality_settings()
    config['quality']['prompts'].pop('refinement_check', None)
    config['quality']['refinement_check_enabled'] = True
    with pytest.raises(ContractError, match='refinement_check'):
        validate_document('run-config', config)
    validator = Draft202012Validator(schema_document('run-config'))
    assert not validator.is_valid(config)
    # Historical global-off behavior remains; issue_first requires native quality.
    config['quality']['enabled'] = False
    if mode == 'issue_first':
        with pytest.raises(ContractError, match='quality.enabled'):
            validate_document('run-config', config)
        assert not validator.is_valid(config)
    else:
        validate_document('run-config', config)
        assert validator.is_valid(config)


@pytest.mark.parametrize('value', [0, 1, 'false', None])
def test_module_config_requires_a_boolean(example, tmp_path, value):
    config = effective(example, tmp_path)
    config['quality']['refinement_check_enabled'] = value
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    assert not Draft202012Validator(schema_document('run-config')).is_valid(config)


@pytest.mark.parametrize('setting,verdict', [
    ('absent', 'defect'), (False, 'defect'),
    (True, 'clean'), (True, 'defect'), (True, 'failure'),
])
def test_round_skips_disabled_stage_and_keeps_enabled_gate(round_setup, setting, verdict):
    x = round_setup
    config = configure_round(x)
    config['refinement']['max_revisions'] = 2
    if setting == 'absent':
        config['quality'].pop('refinement_check_enabled')
        config['quality']['prompts'].pop('refinement_check')
    else:
        config['quality']['refinement_check_enabled'] = setting
        if setting is False:
            # Even a stale reference to a missing optional prompt is inactive.
            config['quality']['prompts']['refinement_check'] = dict(
                path=str(x['output'].parent/'missing-check.json'), sha256='a'*64)
    x['run_path'].write_bytes(encoded(config))
    x['controls']['successes'] = {1: 0, 2: 4}
    transport, seen = review_transport(x,
        verdicts={('refinement_check', 2): verdict} if verdict != 'failure' else {},
        failure='refinement_check' if verdict == 'failure' else None)
    result = execute_round(x, transport)
    stages = [stage for stage, _, _ in seen]
    assert result['refinement_calls'] == 1
    assert result['results'][0]['revisions'][1]['validation']
    enabled = setting is True
    if not enabled:
        assert result['target_met']
        assert stages == ['pre_review', 'pre_review', 'post_review']
        check = result['results'][0]['revisions'][1]['refinement_check']
        assert check == dict(decision='disabled')
        assert not list(x['output'].glob('candidates/*/revisions/*/quality/refinement_check'))
        assert result['teacher_admission']['dispatched'] == 5
    elif verdict == 'clean':
        assert result['target_met']
        assert stages == ['pre_review', 'refinement_check', 'pre_review', 'post_review']
        assert result['teacher_admission']['dispatched'] == 6
    else:
        assert not result['admitted']
        assert result['rollouts_dispatched'] == 8
        assert result['results'][0]['error']['phase'] == 'refinement_check'
        assert result['results'][0]['state'] == ('incomplete' if verdict == 'failure' else 'discarded')
